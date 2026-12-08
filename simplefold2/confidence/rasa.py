#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Adapted from openfold3/core/metrics/rasa.py of https://github.com/aqlaboratory/openfold-3, licensed
# under Apache License 2.0, Copyright 2026 AlQuraishi Laboratory.

"""AlphaFold3's ``disorder`` term of the ranking score: the fraction of protein residues whose
relative solvent accessibility (RASA), smoothed along the chain, exceeds 0.581.

Per protein chain: per-atom SASA (biotite's Shrake-Rupley, ProtOr radii), summed per residue,
divided by the residue's maximum accessible area (Sander and Rost 1994), clipped to [0, 1] and
smoothed with a 25-residue moving average.
"""

import logging

import numpy as np
import torch

log = logging.getLogger(__name__)

# Maximum accessible surface areas (A^2), Sander and Rost (1994).
SANDER_MAX_ACC = {
    "ALA": 106.0, "ARG": 248.0, "ASN": 157.0, "ASP": 163.0, "CYS": 135.0,
    "GLN": 198.0, "GLU": 194.0, "GLY": 84.0, "HIS": 184.0, "ILE": 169.0,
    "LEU": 164.0, "LYS": 205.0, "MET": 188.0, "PHE": 197.0, "PRO": 136.0,
    "SER": 130.0, "THR": 142.0, "TRP": 227.0, "TYR": 222.0, "VAL": 142.0,
}
DEFAULT_MAX_ACC = 113.0
DISORDER_THRESHOLD = 0.581
WINDOW = 25


def smooth_rasa(res_rasa: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Moving average along the chain with reflected ends; chains shorter than the window are
    returned as they are."""
    if window <= 1 or res_rasa.size < window:
        return res_rasa
    half_w = (window - 1) // 2
    padded = np.pad(res_rasa, (half_w, half_w), mode="reflect")
    return np.convolve(padded, np.ones(window), mode="valid") / window


def chain_rasa(chain, window: int = WINDOW) -> np.ndarray:
    """Smoothed per-residue RASA of one protein chain (biotite AtomArray)."""
    import biotite.structure as struc

    atom_sasa = np.nan_to_num(struc.sasa(chain, vdw_radii="ProtOr"), nan=0.0)
    res_sasa = struc.apply_residue_wise(chain, atom_sasa, np.sum)
    res_names = struc.get_residues(chain)[1]
    max_acc = np.array([SANDER_MAX_ACC.get(str(name), DEFAULT_MAX_ACC) for name in res_names], dtype=np.float64)
    res_rasa = np.clip(res_sasa / np.maximum(max_acc, 1e-8), 0.0, 1.0)
    return smooth_rasa(res_rasa, window)


def compute_disorder(atom_array, coords: torch.Tensor, threshold: float = DISORDER_THRESHOLD) -> torch.Tensor:
    """Fraction of protein residues with smoothed RASA above ``threshold``, per sample.

    Args:
        atom_array: biotite AtomArray of the input (its coordinates are not used).
        coords: (B, N, 3) predicted coordinates in Angstrom.

    Returns:
        (B,) on the device of ``coords``; 0 without protein residues.
    """
    import biotite.structure as struc

    out = torch.zeros(coords.shape[0], dtype=torch.float32, device=coords.device)
    protein_mask = struc.filter_amino_acids(atom_array)
    if not np.any(protein_mask):
        return out
    work = atom_array[protein_mask].copy()
    protein_idx = np.nonzero(protein_mask)[0]
    for s in range(coords.shape[0]):
        xyz = coords[s].detach().float().cpu().numpy()[protein_idx]
        if not np.isfinite(xyz).all():
            log.warning("disorder: non-finite coordinates, sample %d skipped", s)
            continue
        work.coord = xyz
        values = []
        for chain in struc.chain_iter(work):
            if chain.array_length() == 0:
                continue
            try:
                values.append(chain_rasa(chain))
            except Exception as e:  # biotite rejects some unusual residues
                log.warning("disorder: chain skipped (%s)", e)
        if values:
            out[s] = float(np.mean(np.concatenate(values) > threshold))
    return out
