#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""SimpleFold2 in MLX: the protein language models, the denoiser and the sampler. PyTorch only
runs the featurization.
"""

import gc
import json
import os
import re

import mlx.core as mx
import numpy as np
import torch
from mlx.utils import tree_flatten

from simplefold2.model.build import load_config
from simplefold2.model.mlx.build import build_architecture, load_weights
from simplefold2.model.mlx.plm import build_embedder
from simplefold2.model.mlx.plm.e1 import load_e1
from simplefold2.model.mlx.plm.esmc import load_esmc
from simplefold2.model.mlx.processor import MLXProcessor
from simplefold2.model.mlx.sampler import build_sampler
from simplefold2.model.plm.esmc import ESMCEmbedder
from simplefold2.model.plm.fused import FusedEmbedder
from simplefold2.model.sf2 import CONFIG_NAME, WEIGHTS_INDEX_NAME, resolve_model_dir, weight_shards

_GIB = 2**30


def is_out_of_memory(error: Exception) -> bool:
    return bool(re.search(r"malloc|out of memory|Insufficient Memory|maximum allowed buffer size", str(error)))


class MLXSF2Model:
    """SimpleFold2 structure predictor in MLX (see ``SF2Model`` for the interface used by
    ``Predictor``).

    The PLMs and the denoiser run in fp32 on the GPU; ``device`` is the PyTorch device of the
    features and of the noise generator (the CPU). With ``offload_plm`` the PLMs and the denoiser
    are held one at a time: each is freed and reloaded around its phase, as moving them between
    devices saves nothing on unified memory. ``weights_dtype=mx.bfloat16`` stores the denoiser's
    weight matrices in bf16 (half the memory); the computations stay in fp32.
    """

    backend = "mlx"

    def __init__(self, config: dict, model_dir, embedder, device="cpu", matmul_precision: str = "medium",
                 offload_plm: bool = False, plm_sources: dict | None = None, weights_dtype=mx.float32):
        self.config = config
        self.model_dir = model_dir
        self.embedder = embedder.eval()
        self.device = torch.device(device)
        self.matmul_precision = matmul_precision
        self.offload_plm = offload_plm
        self.plm_sources = plm_sources or {}
        self.weights_dtype = weights_dtype
        self.bf16_weights = weights_dtype == mx.bfloat16
        self.weights_info = None
        self.gpu_name = mx.device_info().get("device_name")
        self._arch = None
        self._plm_gib = sum(
            v.nbytes for sub in self._plm_subs() if sub.model is not None
            for _, v in tree_flatten(sub.model.parameters())
        ) / _GIB
        self.processor = MLXProcessor(device=self.device, embedder=self.embedder, **config["processor"])
        self.set_sampler(**config["sampler"])

    @classmethod
    def from_pretrained(cls, model: str, device="cpu", revision: str | None = None, cache_dir=None,
                        esmc: str | None = None, e1: str | None = None, matmul_precision: str = "medium",
                        offload_plm: bool = False, weights_dtype=mx.float32) -> "MLXSF2Model":
        """Load a SimpleFold2 model and its protein language models in MLX (arguments as for
        ``SF2Model.from_pretrained``)."""
        model_dir = resolve_model_dir(model, revision=revision, cache_dir=cache_dir)
        config = load_config(model_dir / CONFIG_NAME)
        if "confidence" in config:
            raise ValueError(f"{model} is the confidence model, not a structure model; load it with "
                             "simplefold2.confidence.mlx.scorer.MLXConfidenceScorer (--confidence-model)")
        weight_shards(model_dir)  # fail early on a directory without weights
        plm = config["plm"]
        plm_sources = {"esmc": esmc, "e1": e1, "cache_dir": cache_dir}
        embedder = build_embedder(
            plm["protein_lm"],
            esmc_source=esmc,
            e1_source=e1,
            cache_dir=cache_dir,
            esmc_max_full_seq_len=plm["esmc_max_full_seq_len"],
            esmc_max_total_seq_len=plm["esmc_max_total_seq_len"],
        )
        sf2 = cls(config, model_dir, embedder, device=device, matmul_precision=matmul_precision,
                  offload_plm=offload_plm, plm_sources=plm_sources, weights_dtype=weights_dtype)
        if not offload_plm:
            sf2.load_arch()
        meta = model_dir / "export_metadata.json"
        sf2.weights_info = json.loads(meta.read_text()) if meta.exists() else None
        return sf2

    @property
    def arch(self):
        return self.load_arch()

    def load_arch(self):
        """The MLX denoiser, loaded from the model directory on first use."""
        if self._arch is None:
            # bf16 applies to the weight matrices only: norms, biases, frequency tables and the PLM
            # layer mix stay fp32
            self._arch = load_weights(build_architecture(self.config), self.model_dir, self.weights_dtype)
        return self._arch

    def set_sampler(self, **kwargs):
        if float(kwargs.get("sigma_data", 16.0)) != float(self.processor.scale):
            raise ValueError("sampler.sigma_data must equal processor.scale")
        self.sampler = build_sampler(**kwargs)
        return self.sampler

    def set_atom_attention(self, impl: str):
        """Only for the PyTorch backend: the MLX atom trunks always use the windowed kernel."""
        if impl not in ("flex", "sdpa"):
            raise ValueError(impl)

    def _plm_subs(self):
        return list(self.embedder.embedders) if isinstance(self.embedder, FusedEmbedder) else [self.embedder]

    def place(self, phase: str):
        """With ``offload_plm``: hold the module of the phase only. Before the PLM phase ("plm")
        free the denoiser and reload the PLMs; before sampling ("trunk") free the PLMs (the
        denoiser is reloaded when it is next used); before scoring with a confidence model
        ("confidence") free both."""
        if phase != "trunk":
            self._arch = None
            self.sampler.model_fn = None  # the sampler is bound to the denoiser in sample()
        if phase != "plm":
            for sub in self._plm_subs():
                sub.model = None
        gc.collect()
        mx.clear_cache()
        if phase == "plm":
            src = self.plm_sources
            for sub in self._plm_subs():
                if sub.model is None:
                    load = load_esmc if isinstance(sub, ESMCEmbedder) else load_e1
                    key = "esmc" if isinstance(sub, ESMCEmbedder) else "e1"
                    sub.model = load(src.get(key), cache_dir=src.get("cache_dir"))

    def sample(self, feats: dict, generator: torch.Generator | None = None, cached_plm: dict | None = None):
        """Sample one structure for a featurized input (see ``SF2Model.sample``).

        The initial and churn noise are drawn from ``generator`` (a CPU ``torch.Generator``;
        None: the global torch RNG) in the order of the PyTorch sampler, so a seed gives the same
        noise as a PyTorch run on the CPU. Returns the coordinates (N_atoms, 3) in Angstrom.
        """
        arch = self.load_arch()
        self.sampler.setup(arch)
        batch = self.processor.preprocess_inference(feats, cached_plm=cached_plm)

        def noise_fn(shape):
            return mx.array(torch.randn(tuple(shape), generator=generator, dtype=torch.float32).numpy())

        try:
            out = self.sampler.sample(noise_fn(batch["coords"].shape), batch, noise_fn)
            out = self.processor.postprocess(out, batch)
            coords = np.array(out["denoised_coords"][0])
        except RuntimeError as e:
            if is_out_of_memory(e):
                raise MemoryError(
                    f"out of memory ({e}); try --offload-plm, fewer or shorter chains, or a Mac with more memory"
                ) from None
            raise
        finally:
            del batch
            mx.clear_cache()
        return torch.from_numpy(coords)

    def peak_memory_gib(self) -> float:
        return mx.get_peak_memory() / _GIB

    def memory_gib(self) -> float:
        """Memory the GPU of this Mac can use: Metal's recommended working set, else the memory size
        MLX reports, else the physical memory (MLX on the CPU reports neither)."""
        info = mx.device_info()
        size = info.get("max_recommended_working_set_size") or info.get("memory_size")
        if not size:
            size = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        return size / _GIB

    def _denoiser_gib(self) -> float:
        """Memory of the denoiser's weights, from the checkpoint (the matrices in ``weights_dtype``)."""
        index = self.model_dir / WEIGHTS_INDEX_NAME
        if index.exists():
            size = json.loads(index.read_text()).get("metadata", {}).get("total_size", 0)
        else:
            size = sum((self.model_dir / f).stat().st_size for f in weight_shards(self.model_dir))
        return size / _GIB / (1 if self.weights_dtype == mx.float32 else 2)

    def weights_gib(self) -> float:
        """Memory of the weights of the PLMs and the denoiser."""
        return self._plm_gib + self._denoiser_gib()

    def estimate_memory_gib(self, n_tokens: int, offload_plm: bool = False) -> float:
        """Peak MLX memory of one query: the weights, plus the PLM features and activations, measured
        at 0.7 + 1.9 GiB per 1000 tokens with SimpleFold2-3B on an M2 Max (250 to 2000 tokens)."""
        act = 0.7 + 1.9 * n_tokens / 1000
        if offload_plm:
            return max(self._plm_gib, self._denoiser_gib()) + act
        return self.weights_gib() + act
