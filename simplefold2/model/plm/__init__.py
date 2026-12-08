#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Frozen protein language model embedders: ESMC-6B (full-sequence mode) and E1-600m
(with MSA context), and the fused embedder that runs both.

The embedders return the raw per-layer hidden states ``(1, T, N_layers, D)`` scattered onto
the structure's tokens (zeros for non-protein tokens); the architecture owns the learned
layer mix (``esm_combine``).
"""

from simplefold2.model.plm.base import (
    DEFAULT_MAX_FULL_SEQ_LEN,
    DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    LanguageModelEmbedderBase,
)
from simplefold2.model.plm.dims import PLM_DIMS, parse_protein_lm
from simplefold2.model.plm.e1 import E1_600M_REPO, E1_600M_REVISION, E1MSAEmbedder, load_e1
from simplefold2.model.plm.esmc import (
    ESMC6B_REPO,
    ESMC6B_REVISION,
    ESMCEmbedder,
    load_esmc,
    plan_esmc_full_seq_rows,
)
from simplefold2.model.plm.fused import FusedEmbedder


def build_embedder(
    protein_lm: str,
    esmc_source: str | None = None,
    e1_source: str | None = None,
    device="cpu",
    cache_dir=None,
    esmc_max_full_seq_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    esmc_max_total_seq_len: int = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
) -> LanguageModelEmbedderBase:
    """Build the embedder for a PLM specifier such as ``"fuse:E1-600m_msa/esmc_6b_fullseq"``.

    ``esmc_source`` / ``e1_source``: a local path or a Hugging Face repo id (default: the
    pinned public repos). The weights are never bundled with SimpleFold2.
    """
    subs = []
    for name in parse_protein_lm(protein_lm):
        if name.startswith("esmc_6b"):
            sub = ESMCEmbedder(
                load_esmc(esmc_source, device=device, cache_dir=cache_dir),
                full_seq_mode=name.endswith("_fullseq"),
            )
        elif name == "E1-600m_msa":
            sub = E1MSAEmbedder(load_e1(e1_source, device=device, cache_dir=cache_dir))
        else:
            raise ValueError(f"No embedder for {name!r}")
        subs.append(sub)
    embedder = FusedEmbedder(subs) if protein_lm.startswith("fuse:") else subs[0]
    embedder.set_full_seq_budget(esmc_max_full_seq_len, esmc_max_total_seq_len)
    return embedder


__all__ = [
    "E1_600M_REPO",
    "E1_600M_REVISION",
    "ESMC6B_REPO",
    "ESMC6B_REVISION",
    "PLM_DIMS",
    "E1MSAEmbedder",
    "ESMCEmbedder",
    "FusedEmbedder",
    "LanguageModelEmbedderBase",
    "build_embedder",
    "load_e1",
    "load_esmc",
    "parse_protein_lm",
    "plan_esmc_full_seq_rows",
]
