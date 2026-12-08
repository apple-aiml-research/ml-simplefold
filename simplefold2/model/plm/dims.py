#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Dimensions of the frozen protein language models used by SimpleFold2.

``esm_s_dim`` is the hidden size and ``esm_num_layers`` the number of hidden states the
embedder exposes (transformer blocks + the final normalised output). The architecture
mixes these layers with a learned softmax weight per model (``esm_combine``).
"""

PLM_DIMS = {
    "E1-600m_msa": {"esm_s_dim": 1280, "esm_num_layers": 31},
    "esmc_6b": {"esm_s_dim": 2560, "esm_num_layers": 81, "n_heads": 40, "n_layers": 80},
    "esmc_6b_fullseq": {"esm_s_dim": 2560, "esm_num_layers": 81, "n_heads": 40, "n_layers": 80},
}

FUSED_PREFIX = "fuse:"


def parse_protein_lm(specifier: str) -> list[str]:
    """Split a PLM specifier into its sub-model names, e.g.
    ``"fuse:E1-600m_msa/esmc_6b_fullseq"`` -> ``["E1-600m_msa", "esmc_6b_fullseq"]``.
    The order matters: it is the order of the concatenated features and of ``esm_combine``."""
    if specifier.startswith(FUSED_PREFIX):
        names = [s.strip() for s in specifier[len(FUSED_PREFIX) :].split("/")]
    else:
        names = [specifier]
    unknown = [n for n in names if n not in PLM_DIMS]
    if unknown:
        raise ValueError(f"Unknown protein language model(s) {unknown}; known: {sorted(PLM_DIMS)}")
    return names
