#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""The frozen protein language models in MLX: the embedders of ``simplefold2.model.plm`` (same
tokenization, rows and placement on the tokens) with the ESMC-6B and E1-600m networks in MLX."""

from simplefold2.model.plm.base import DEFAULT_MAX_FULL_SEQ_LEN, DEFAULT_MAX_TOTAL_FULL_SEQ_LEN
from simplefold2.model.plm.dims import parse_protein_lm
from simplefold2.model.plm.fused import FusedEmbedder


def build_embedder(
    protein_lm: str,
    esmc_source: str | None = None,
    e1_source: str | None = None,
    cache_dir=None,
    esmc_max_full_seq_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    esmc_max_total_seq_len: int = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
):
    """The embedder for a PLM specifier (see ``simplefold2.model.plm.build_embedder``)."""
    from simplefold2.model.mlx.plm.e1 import MLXE1MSAEmbedder, load_e1
    from simplefold2.model.mlx.plm.esmc import MLXESMCEmbedder, load_esmc

    subs = []
    for name in parse_protein_lm(protein_lm):
        if name.startswith("esmc_6b"):
            sub = MLXESMCEmbedder(load_esmc(esmc_source, cache_dir=cache_dir), full_seq_mode=name.endswith("_fullseq"))
        elif name == "E1-600m_msa":
            sub = MLXE1MSAEmbedder(load_e1(e1_source, cache_dir=cache_dir))
        else:
            raise ValueError(f"No embedder for {name!r}")
        subs.append(sub)
    embedder = FusedEmbedder(subs) if protein_lm.startswith("fuse:") else subs[0]
    embedder.set_full_seq_budget(esmc_max_full_seq_len, esmc_max_total_seq_len)
    return embedder
