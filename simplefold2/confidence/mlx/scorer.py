#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""SimpleFold2-Confidence with its trunk and head in MLX (see ``ConfidenceScorer``)."""

import gc
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten

from simplefold2.confidence.head import distance_bin_index
from simplefold2.confidence.scorer import (
    CONFIDENCE_WEIGHTS_NAME,
    DEFAULT_CONFIDENCE_MODEL,
    ConfidenceScorer,
    resolve_confidence_model,
)
from simplefold2.model.build import instantiate
from simplefold2.model.mlx.build import MLX_TARGETS, build_architecture, load_weights
from simplefold2.model.mlx.processor import MLXProcessor
from simplefold2.model.mlx.sf2 import is_out_of_memory

_GIB = 2**30
# MLX's buffer cache while scoring: the head frees buffers of many sizes, which would otherwise pile up
# in the cache (without the limit, 9 GiB more memory at 2000 tokens, and 14 GiB and 30% more time at 3000)
SCORING_CACHE_LIMIT = 1 * _GIB
# Memory of scoring one structure beyond the weights, in GiB: a constant, per 1k tokens and per
# (1k tokens)^2 (the pair track of the head); measured on an M2 Max, 250 to 3000 tokens
SCORING_MEMORY_GIB = (1.7, 0.5, 1.5)


class MLXConfidenceScorer(ConfidenceScorer):
    """``ConfidenceScorer`` with the trunk and the head in MLX on the GPU, in fp32. ``prepare``,
    the PyTorch steps of the preprocessing, the distance bins of the head and the metrics run in
    PyTorch on the CPU, as in the PyTorch scorer.

    The weights are read from ``model_dir`` by ``load`` (or by the first scoring); ``place``
    frees them outside the confidence phase (with ``offload_plm``).
    """

    backend = "mlx"

    def __init__(self, config: dict, model_dir, matmul_precision: str = "medium"):
        torch.nn.Module.__init__(self)  # not ConfidenceScorer.__init__, which takes PyTorch networks
        self.config = config
        self.model_dir = Path(model_dir)
        self.matmul_precision = matmul_precision
        self.weights_info = None
        self.processor = None
        self._networks = self._build()  # weights not read yet
        self._weights_gib = sum(
            v.nbytes for net in self._networks for _, v in tree_flatten(net.parameters())) / _GIB

    @classmethod
    def from_pretrained(cls, model: str = DEFAULT_CONFIDENCE_MODEL, device="cpu", revision: str | None = None,
                        cache_dir=None, matmul_precision: str = "medium") -> "MLXConfidenceScorer":
        """The confidence model (arguments as for ``ConfidenceScorer.from_pretrained``; the PyTorch
        steps run on the CPU). The names and shapes of its weights are checked here; ``load``
        reads them."""
        model_dir, config = resolve_confidence_model(model, revision=revision, cache_dir=cache_dir)
        scorer = cls(config, model_dir, matmul_precision=matmul_precision)
        meta = model_dir / "export_metadata.json"
        scorer.weights_info = json.loads(meta.read_text()) if meta.exists() else None
        return scorer

    def _build(self):
        """The trunk and the head with the weights of the model directory, not read yet."""
        arch = load_weights(build_architecture(self.config), self.model_dir, evaluate=False)
        head = instantiate(self.config["confidence"]["head"], MLX_TARGETS)
        return arch, load_weights(head, self.model_dir, files=[CONFIDENCE_WEIGHTS_NAME], evaluate=False)

    def load(self):
        """The MLX trunk and head, with their weights read."""
        if self._networks is None:
            self._networks = self._build()
        mx.eval([net.parameters() for net in self._networks])
        return self._networks

    @property
    def arch(self):
        return self.load()[0]

    @property
    def head(self):
        return self.load()[1]

    def place(self, phase: str):
        """With ``offload_plm``: free the weights before the other phases (they are read again for
        the next scoring, as moving them saves nothing on unified memory)."""
        if phase != "confidence" and self._networks is not None:
            self._networks = None
            gc.collect()
            mx.clear_cache()

    def weights_gib(self) -> float:
        """Memory of the weights (known before they are read)."""
        return self._weights_gib

    def estimate_memory_gib(self, n_tokens: int) -> float:
        """Peak memory of scoring one structure: the weights, and the memory beyond them (see
        ``SCORING_MEMORY_GIB``; the PLM features are not included)."""
        k = n_tokens / 1000
        constant, linear, quadratic = SCORING_MEMORY_GIB
        return self._weights_gib + constant + linear * k + quadratic * k * k

    def attach(self, model):
        """Use the language models of the structure model ``model`` (an ``MLXSF2Model``; see
        ``ConfidenceScorer.attach``)."""
        super().attach(model)
        self.processor = MLXProcessor(device=model.device, embedder=model.embedder, **self.config["processor"])

    def set_atom_attention(self, impl: str):
        """Only for the PyTorch backend: the MLX atom trunks always use the windowed kernel."""
        if impl not in ("flex", "sdpa"):
            raise ValueError(impl)

    def confidence_logits(self, ctx: dict, feats: dict, cached_plm: dict, x: torch.Tensor) -> dict:
        """As ``ConfidenceScorer.confidence_logits``, with the trunk and the head in MLX. Only the
        latents of the trunk are evaluated (not its atom decoder). Returns PyTorch tensors on the
        CPU that share the memory of the MLX outputs."""
        arch, head = self.load()
        batch = self.processor.preprocess_inference(feats, cached_plm=cached_plm)
        cache_limit = mx.set_cache_limit(SCORING_CACHE_LIMIT)
        try:
            out = arch(mx.array((x / self.processor.scale)[None].numpy()), mx.ones((1,)), batch)
            bins = distance_bin_index(x[None], ctx["token_to_rep_atom"], torch.from_numpy(np.array(head.distance_bins)))
            head_feats = {
                "atom_to_token_map": mx.array(ctx["a2t"].numpy().astype(np.int32)),
                "atom_to_tokatom_idx": mx.array(ctx["atom_to_tokatom_idx"].numpy().astype(np.int32)),
                **{k: batch[k] for k in ("residue_index", "entity_id", "asym_id", "sym_id")},
            }
            conf = head(out["latent"], out["flow_latent"], mx.array(bins.numpy().astype(np.int32)), head_feats)
            mx.eval(conf)
        except RuntimeError as e:
            if is_out_of_memory(e):
                raise MemoryError(f"out of memory ({e})") from None
            raise
        finally:
            del batch
            mx.set_cache_limit(cache_limit)
            mx.clear_cache()
        return {k: torch.from_numpy(np.asarray(v)) for k, v in conf.items()}
