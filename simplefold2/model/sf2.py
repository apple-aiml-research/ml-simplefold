#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""SimpleFold2 inference model: architecture (EMA weights) + frozen PLMs + processor + sampler."""

import contextlib
import json
import logging
from pathlib import Path

import torch
from torch import nn

from simplefold2.model.build import build_architecture, load_config
from simplefold2.model.plm import build_embedder
from simplefold2.model.sampler import build_sampler
from simplefold2.processor import ProteinEmbeddingProcessor

log = logging.getLogger(__name__)

CONFIG_NAME = "config.yaml"
WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
WEIGHTS_NAME = "model.safetensors"


def resolve_model_dir(model: str, revision: str | None = None, cache_dir=None) -> Path:
    """A local model directory, a released model name (e.g. ``simplefold2_3b``;
    downloaded and checksummed on first use), or a Hugging Face repo id."""
    from simplefold2.model.registry import MODELS, download_model

    path = Path(model).expanduser()
    # A released name wins over a same-named folder without a config, such as the package
    # folder simplefold2/ in a clone of the repository.
    if path.is_dir() and (model not in MODELS or (path / CONFIG_NAME).exists()):
        return path
    if model in MODELS:
        return download_model(model, cache_dir=cache_dir)
    if model.startswith((".", "/", "~")) or "/" not in model:
        raise FileNotFoundError(
            f"Model {model!r} is not a directory, a released model ({', '.join(sorted(MODELS))}) "
            "or a Hugging Face repo id"
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=model,
            revision=revision,
            allow_patterns=["*.safetensors", "*.json", "*.yaml", "*.md"],
            cache_dir=cache_dir,
        )
    )


def weight_shards(model_dir: Path) -> list[str]:
    """File names of a (possibly sharded) safetensors checkpoint."""
    index = model_dir / WEIGHTS_INDEX_NAME
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    if (model_dir / WEIGHTS_NAME).exists():
        return [WEIGHTS_NAME]
    raise FileNotFoundError(f"No {WEIGHTS_NAME} or {WEIGHTS_INDEX_NAME} in {model_dir}")


def load_weights(model_dir: Path, device="cpu") -> dict:
    """Load a (possibly sharded) safetensors state dict."""
    from safetensors.torch import load_file

    state_dict = {}
    for shard in weight_shards(model_dir):
        state_dict.update(load_file(str(model_dir / shard), device=str(device)))
    return state_dict


@contextlib.contextmanager
def float32_matmul_precision(precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class SF2Model(nn.Module):
    """SimpleFold2 structure predictor.

    The denoiser runs in fp32 (fp32 autocast, ``float32_matmul_precision="medium"``) and the
    PLMs under bf16 autocast, which is the numerical setting of all reported results.
    """

    backend = "torch"

    def __init__(self, config: dict, arch: nn.Module, embedder: nn.Module, device="cpu",
                 matmul_precision: str = "medium", offload_plm: bool = False):
        super().__init__()
        self.config = config
        self.arch = arch.eval()
        self.embedder = embedder.eval()
        self.device = torch.device(device)
        self.matmul_precision = matmul_precision
        self.offload_plm = offload_plm
        self.weights_info = None
        self.processor = ProteinEmbeddingProcessor(
            device=self.device, embedder=self.embedder, **config["processor"]
        )
        self.set_sampler(**config["sampler"])

    def set_sampler(self, **kwargs):
        if float(kwargs.get("sigma_data", 16.0)) != float(self.processor.scale):
            raise ValueError("sampler.sigma_data must equal processor.scale")
        self.sampler = build_sampler(**kwargs)
        self.sampler.setup(self.arch)
        return self.sampler

    def set_atom_attention(self, impl: str):
        """Local attention kernel of the atom trunks: "flex" (default) or "sdpa" (no C compiler
        needed, much more GPU memory)."""
        if impl not in ("flex", "sdpa"):
            raise ValueError(impl)
        for trunk in (self.arch.atom_encoder, self.arch.atom_decoder):
            trunk.local_attn_impl = impl

    @classmethod
    def from_pretrained(
        cls,
        model: str,
        device="cuda",
        revision: str | None = None,
        cache_dir=None,
        esmc: str | None = None,
        e1: str | None = None,
        matmul_precision: str = "medium",
        offload_plm: bool = False,
    ) -> "SF2Model":
        """Load a SimpleFold2 model and its protein language models.

        Args:
            model: a released model name (e.g. ``simplefold2_3b``, downloaded
                and checksummed on first use), a local directory with ``config.yaml`` and
                safetensors weights, or a Hugging Face repo id with the same files (not
                checksummed).
            esmc / e1: local path or repo id of the PLM weights (default: the pinned public
                repos, downloaded on first use).
            offload_plm: keep the PLMs and the denoiser on the CPU and move each to the GPU
                only for its phase (lower peak GPU memory; see ``predict``).
        """
        model_dir = resolve_model_dir(model, revision=revision, cache_dir=cache_dir)
        config = load_config(model_dir / CONFIG_NAME)
        if "confidence" in config:
            raise ValueError(f"{model} is the confidence model, not a structure model; load it with "
                             "simplefold2.confidence.scorer.ConfidenceScorer (--confidence-model)")
        with torch.device("meta"):
            arch = build_architecture(config)
        state_dict = load_weights(model_dir)
        arch.load_state_dict(state_dict, strict=True, assign=True)
        leftover = [n for n, t in list(arch.named_parameters()) + list(arch.named_buffers()) if t.is_meta]
        if leftover:
            raise RuntimeError(f"Tensors not initialised from the checkpoint: {leftover[:5]}")
        placement = "cpu" if offload_plm else device
        arch = arch.to(placement).eval()
        for p in arch.parameters():
            p.requires_grad = False

        plm = config["plm"]
        embedder = build_embedder(
            plm["protein_lm"],
            esmc_source=esmc,
            e1_source=e1,
            device=placement,
            cache_dir=cache_dir,
            esmc_max_full_seq_len=plm["esmc_max_full_seq_len"],
            esmc_max_total_seq_len=plm["esmc_max_total_seq_len"],
        )
        sf2 = cls(config, arch, embedder, device=device, matmul_precision=matmul_precision,
                  offload_plm=offload_plm)
        meta = model_dir / "export_metadata.json"
        sf2.weights_info = json.loads(meta.read_text()) if meta.exists() else None
        return sf2

    def predict(
        self,
        inputs,
        out_dir,
        num_samples: int | None = None,
        seeds: list[int] | None = None,
        msa_mode: str = "auto",
        force: bool = False,
        overwrite: bool = False,
        smiles_to_ccd: bool = True,
        confidence_model=None,
        write_pae: bool = False,
    ) -> dict:
        """Predict structures for a query file (JSON/FASTA), a directory of them, or a list of
        ``Query`` objects; writes mmCIF files under ``out_dir`` and returns their paths.

        One structure per seed. Seeds: ``seeds`` > the query's own ``seeds`` > 42, 43, ...
        (``num_samples``, default 5). ``msa_mode``: "auto" (given MSAs, else single sequence),
        "provided" (require MSAs), "single" (ignore MSAs) or "server" (ColabFold MMseqs2 server
        for chains without an MSA; sends sequences to a third-party service).
        ``smiles_to_ccd``: replace SMILES ligands that are in the CCD by their CCD entry.
        ``confidence_model``: a ``ConfidenceScorer`` that scores every structure (``write_pae``
        also writes the expected pAE and pDE).
        """
        from simplefold2.predict import Predictor

        predictor = Predictor(self, offload_plm=self.offload_plm, confidence_model=confidence_model,
                              write_pae=write_pae)
        return predictor.run(inputs, out_dir, num_samples=num_samples, seeds=seeds, msa_mode=msa_mode,
                             force=force, overwrite=overwrite, smiles_to_ccd=smiles_to_ccd)

    @torch.no_grad()
    def sample(
        self,
        feats: dict,
        generator: torch.Generator | None = None,
        cached_plm: dict | None = None,
    ) -> torch.Tensor:
        """Sample one structure for a featurized input.

        ``feats`` holds unbatched tensors from the data pipeline (it is modified in place).
        ``generator`` drives the initial and churn noise (None: global RNG). ``cached_plm`` maps
        a fused sub-model index to a precomputed raw feature tensor. Returns the coordinates of
        all atoms, (N_atoms, 3), in Angstrom.
        """
        with float32_matmul_precision(self.matmul_precision), torch.autocast(
            device_type="cuda", dtype=torch.float32
        ):
            batch = self.processor.preprocess_inference(feats, cached_plm=cached_plm)
            coords = batch["coords"]
            if generator is None:
                noise = torch.randn_like(coords)
            else:
                noise = torch.randn(coords.shape, generator=generator, device=coords.device, dtype=coords.dtype)
            out = self.sampler.sample(noise.to(self.device), batch, generator=generator)
            out = self.processor.postprocess(out, batch)
        return out["denoised_coords"][0]
