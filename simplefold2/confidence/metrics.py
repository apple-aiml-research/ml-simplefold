#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Adapted from the sample-ranking metrics of https://github.com/aqlaboratory/openfold-3
# (openfold3/core/metrics: chain-pair ipTM, clash, expected error, contact probabilities, gPDE),
# licensed under Apache License 2.0, Copyright 2026 AlQuraishi Laboratory, and the pTM, ipTM and
# chain pTM functions of https://github.com/bytedance/Protenix, licensed under Apache License 2.0,
# Copyright 2024 ByteDance and/or its affiliates.

"""Confidence metrics from the head's outputs: pTM, ipTM, chain pTM, chain-pair ipTM, the steric
clash veto, expected errors, gPDE, AlphaFold3's ranking score, ligand ipTM and interface-weighted
pLDDT/pDE.

pAE-based scores average over tokens with a frame. Frames come from AlphaFold3's polymer backbone
atoms and, for ligand tokens, from the token's atom and its two nearest atoms in the reference
conformer, so the frame set is the same for every sample of an input.
"""

import math

import torch
import torch.nn.functional as F


def get_bin_centers(min_bin: float, max_bin: float, no_bins: int) -> torch.Tensor:
    bin_width = (max_bin - min_bin) / no_bins
    boundaries = torch.linspace(start=min_bin, end=max_bin - bin_width, steps=no_bins)
    return boundaries + 0.5 * bin_width


def frame_index_validity(frame_atom_index: torch.Tensor) -> torch.Tensor:
    """True where atomworks' frame indices form a frame: ligand and atomized tokens get a
    placeholder ``(0, atom, 0)``, whose first and last atoms coincide."""
    return frame_atom_index[..., 0] != frame_atom_index[..., 2]


def build_ref_conformer_frames(
    ref_pos: torch.Tensor,
    ref_space_uid: torch.Tensor,
    frame_atom_index: torch.Tensor,
    atom_to_token_map: torch.Tensor,
    asym_id: torch.Tensor,
    ref_mask: torch.Tensor | None = None,
    angle_threshold: float = 25.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames that do not depend on the prediction.

    Polymer tokens keep atomworks' backbone triples. A ligand or atomized token takes its atom
    and the two nearest atoms of the same reference conformer (``ref_space_uid``); the frame is
    valid if the angle at the token's atom is within ``(angle_threshold, 180 - angle_threshold)``
    degrees and all three atoms are in one chain. A single-atom ligand (an ion) has no frame.

    Args:
        ref_pos: (N, 3) reference-conformer coordinates.
        ref_space_uid: (N,) reference-conformer id of each atom.
        frame_atom_index: (T, 3) atomworks frame atom indices.
        atom_to_token_map: (N,) token of each atom.
        asym_id: (T,) chain of each token.
        ref_mask: (N,) atoms with reference coordinates.

    Returns:
        (frame_atom_index (T, 3), has_frame (T,)).
    """
    ref_pos = ref_pos.float()
    n_atoms = ref_pos.shape[0]
    device = ref_pos.device
    ref_space_uid = ref_space_uid.reshape(-1).long()
    atom_to_token_map = atom_to_token_map.long()

    usable = torch.ones(n_atoms, dtype=torch.bool, device=device) if ref_mask is None else ref_mask.bool()
    # a CCD component without ideal coordinates has NaN reference coordinates
    usable = usable & torch.isfinite(ref_pos).all(dim=-1)

    atom_asym_id = asym_id[atom_to_token_map]
    polymer_ok = frame_index_validity(frame_atom_index)
    out_index = frame_atom_index.clone()
    out_valid = polymer_ok.clone()

    for t in (~polymer_ok).nonzero().flatten().tolist():
        b_idx = int(frame_atom_index[t, 1])
        if not bool(usable[b_idx]):
            out_valid[t] = False
            continue
        cand = usable & (ref_space_uid == ref_space_uid[b_idx])
        cand[b_idx] = False
        if int(cand.sum()) < 2:
            out_valid[t] = False
            continue
        cand_idx = cand.nonzero().flatten()
        d = torch.linalg.norm(ref_pos[cand_idx] - ref_pos[b_idx], dim=-1)
        nearest = cand_idx[torch.topk(d, k=2, largest=False).indices]
        a_idx, c_idx = int(nearest[0]), int(nearest[1])
        if a_idx > c_idx:  # by index, so that near-equidistant neighbours give a stable triple
            a_idx, c_idx = c_idx, a_idx
        out_index[t, 0] = a_idx
        out_index[t, 1] = b_idx
        out_index[t, 2] = c_idx

        u = ref_pos[a_idx] - ref_pos[b_idx]
        v = ref_pos[c_idx] - ref_pos[b_idx]
        cos_angle = torch.dot(u, v) / ((eps + u.pow(2).sum()).sqrt() * (eps + v.pow(2).sum()).sqrt())
        lo = math.cos((180.0 - angle_threshold) * math.pi / 180.0)
        hi = math.cos(angle_threshold * math.pi / 180.0)
        out_valid[t] = bool((cos_angle < hi) and (cos_angle > lo))

    chain_of = atom_asym_id[out_index.clamp(min=0, max=n_atoms - 1)]  # (T, 3)
    out_valid = out_valid & (chain_of[..., 0] == chain_of[..., 1])
    out_valid = out_valid & (chain_of[..., 1] == chain_of[..., 2])
    return out_index, out_valid


def calculate_ptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """pTM from the pAE distribution (B, T, T, bins): the best frame's mean TM term over the
    tokens with a frame. ``token_mask`` restricts the tokens (e.g. to one chain). Returns (B,)."""
    has_frame = has_frame.bool()
    if token_mask is not None:
        token_mask = token_mask.bool()
        pae_prob = pae_prob[..., token_mask, :, :][..., :, token_mask, :]
        has_frame = has_frame[token_mask]

    if has_frame.sum() == 0:
        return torch.zeros(size=pae_prob.shape[:-3], device=pae_prob.device)

    n = has_frame.shape[-1]
    ptm_norm = 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8
    bin_center = get_bin_centers(min_bin, max_bin, no_bins).to(pae_prob.device)
    per_bin_weight = 1 / (1 + (bin_center / ptm_norm) ** 2)

    token_token_ptm = (pae_prob * per_bin_weight).sum(dim=-1)  # (B, n, n)
    hf_f = has_frame.float()
    masked_sum = (token_token_ptm * hf_f[None, :]).sum(dim=-1)
    denom = hf_f.sum().clamp(min=1.0)
    ptm_per_i = masked_sum / denom
    return ptm_per_i[..., has_frame].max(dim=-1).values


def calculate_iptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    token_mask: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Interface pTM: as ``calculate_ptm``, but each frame averages only over tokens of other
    chains. Returns (B,); 0 for a single chain."""
    has_frame = has_frame.bool()
    if token_mask is not None:
        token_mask = token_mask.bool()
        pae_prob = pae_prob[..., token_mask, :, :][..., :, token_mask, :]
        has_frame = has_frame[token_mask]
        asym_id = asym_id[token_mask]

    if has_frame.sum() == 0:
        return torch.zeros(size=pae_prob.shape[:-3], device=pae_prob.device)

    n = has_frame.shape[-1]
    ptm_norm = 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8
    bin_center = get_bin_centers(min_bin, max_bin, no_bins).to(pae_prob.device)
    per_bin_weight = 1 / (1 + (bin_center / ptm_norm) ** 2)

    token_token_ptm = (pae_prob * per_bin_weight).sum(dim=-1)  # (B, n, n)
    is_diff_chain = asym_id[None, :] != asym_id[:, None]
    mask = is_diff_chain & has_frame[None, :]
    iptm = (token_token_ptm * mask).sum(dim=-1) / (eps + mask.sum(dim=-1))
    return iptm[..., has_frame].max(dim=-1).values


def compute_chain_pair_iptm_matrix(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    is_ligand: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict:
    """ipTM of every pair of chains, each pair scored as a two-chain system of its own tokens.

    Returns ``matrix`` (B, C, C), symmetric with a zero diagonal, and ``chain_ids`` (the asym
    ids of the C chains that have a frame). With ``is_ligand``, also ``chain_is_ligand``: a chain
    is a ligand when at least half of its tokens are ligand tokens.
    """
    has_frame = has_frame.bool()
    device = pae_prob.device
    batch_shape = pae_prob.shape[:-3]
    chain_ids = torch.unique(asym_id[has_frame]).tolist()
    n_chains = len(chain_ids)
    if n_chains == 0:
        return {"matrix": torch.zeros(batch_shape + (0, 0), device=device), "chain_ids": []}

    chain_masks = [asym_id == cid for cid in chain_ids]
    matrix = torch.zeros(batch_shape + (n_chains, n_chains), device=device)
    for i in range(n_chains):
        for j in range(i + 1, n_chains):
            value = calculate_iptm(pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins,
                                   token_mask=chain_masks[i] | chain_masks[j], eps=eps)
            matrix[..., i, j] = value
            matrix[..., j, i] = value

    result = {"matrix": matrix, "chain_ids": chain_ids}
    if is_ligand is not None:
        is_ligand = is_ligand.bool()
        result["chain_is_ligand"] = [bool((m & is_ligand).sum() * 2 >= m.sum()) for m in chain_masks]
    return result


def compute_chain_ptm(
    pae_prob: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
) -> dict:
    """pTM of every chain on its own tokens: ``chain_ptm`` (B, C) and ``chain_ids``."""
    has_frame = has_frame.bool()
    batch_shape = pae_prob.shape[:-3]
    chain_ids = torch.unique(asym_id[has_frame]).tolist()
    chain_ptm = torch.zeros(batch_shape + (len(chain_ids),), device=pae_prob.device)
    for idx, cid in enumerate(chain_ids):
        chain_ptm[..., idx] = calculate_ptm(pae_prob, has_frame, min_bin, max_bin, no_bins,
                                            token_mask=(asym_id == cid))
    return {"chain_ptm": chain_ptm, "chain_ids": chain_ids}


def compute_has_clash(
    atom_coords: torch.Tensor,
    atom_asym_id: torch.Tensor,
    atom_is_polymer: torch.Tensor,
    threshold: float = 1.1,
    violation_abs: int = 100,
    violation_frac: float = 0.5,
) -> torch.Tensor:
    """AlphaFold3's steric clash flag: some pair of polymer chains has more than
    ``violation_abs`` atom pairs closer than ``threshold`` Angstrom, or a clashing fraction above
    ``violation_frac`` of the smaller chain. Chains with any non-polymer atom are left out.

    Args:
        atom_coords: (B, N, 3) coordinates in Angstrom.
        atom_asym_id: (N,) chain of each atom.
        atom_is_polymer: (N,) polymer atoms.

    Returns:
        (B,) 1.0 for a clash, else 0.0.
    """
    n_samples, n_atoms = atom_coords.shape[0], atom_coords.shape[1]
    device, dtype = atom_coords.device, atom_coords.dtype
    atom_is_polymer = atom_is_polymer.bool()
    atom_mask = torch.ones(n_atoms, dtype=torch.bool, device=device)
    atom_mask = atom_mask & torch.isfinite(atom_coords).all(dim=-1).all(dim=0)

    has_clash = torch.zeros(n_samples, dtype=dtype, device=device)
    polymer_chains = [
        aid for aid in torch.unique(atom_asym_id).tolist() if bool(((atom_asym_id != aid) | atom_is_polymer).all())
    ]
    chain_masks = [(atom_asym_id == aid) & atom_mask for aid in polymer_chains]
    n_chains = len(chain_masks)
    if n_chains < 2:
        return has_clash

    for s in range(n_samples):
        clashing = False
        for i in range(n_chains):
            n_i = int(chain_masks[i].sum())
            if n_i == 0:
                continue
            for j in range(i + 1, n_chains):
                n_j = int(chain_masks[j].sum())
                if n_j == 0:
                    continue
                dist = torch.cdist(atom_coords[s, chain_masks[i], :], atom_coords[s, chain_masks[j], :])
                num_clashes = int((dist < threshold).sum())
                if num_clashes > violation_abs or (num_clashes / min(n_i, n_j)) > violation_frac:
                    has_clash[s] = 1.0
                    clashing = True
                    break
            if clashing:
                break
    return has_clash


def probs_to_expected_error(probs: torch.Tensor, bin_min: float, bin_max: float, no_bins: int) -> torch.Tensor:
    """Expectation of a binned error distribution over ``no_bins`` equal bins on [bin_min, bin_max]."""
    width = (bin_max - bin_min) / float(no_bins)
    boundaries = torch.linspace(bin_min, bin_max, steps=no_bins + 1, device=probs.device, dtype=probs.dtype)
    bin_centers = boundaries[:-1] + 0.5 * width
    return torch.sum(probs * bin_centers, dim=-1)


def compute_contact_probs(
    distogram_logits: torch.Tensor,
    bin_min: float = 2.0,
    bin_max: float = 22.0,
    no_bins: int = 64,
    contact_threshold: float = 8.0,
) -> torch.Tensor:
    """Probability that two tokens are within ``contact_threshold`` Angstrom: the distogram mass
    of the bins whose upper edge is at most the threshold. (..., T, T)."""
    probs = torch.softmax(distogram_logits, dim=-1)
    bin_ends = torch.linspace(bin_min, bin_max, no_bins + 1, device=distogram_logits.device, dtype=probs.dtype)[1:]
    return probs[..., bin_ends <= contact_threshold].sum(dim=-1)


def compute_gpde(
    pde_logits: torch.Tensor,
    distogram_logits: torch.Tensor,
    pde_bin_min: float = 0.0,
    pde_bin_max: float = 32.0,
    pde_no_bins: int = 64,
    distogram_bin_min: float = 2.0,
    distogram_bin_max: float = 22.0,
    distogram_no_bins: int = 64,
    contact_threshold: float = 8.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Global predicted distance error (AlphaFold3): the expected pairwise distance error,
    weighted by the contact probability.

    Returns:
        (gpde (...), pde (..., T, T), contact_probs (..., T, T)).
    """
    pde = probs_to_expected_error(torch.softmax(pde_logits, dim=-1), pde_bin_min, pde_bin_max, pde_no_bins)
    contact_probs = compute_contact_probs(distogram_logits, distogram_bin_min, distogram_bin_max,
                                          distogram_no_bins, contact_threshold)
    gpde = torch.sum(contact_probs * pde, dim=(-2, -1)) / (torch.sum(contact_probs, dim=(-2, -1)) + eps)
    return gpde, pde, contact_probs


def compute_ranking_score(
    pae_logits: torch.Tensor,
    has_frame: torch.Tensor,
    asym_id: torch.Tensor,
    has_clash: torch.Tensor,
    disorder: torch.Tensor,
    is_ligand: torch.Tensor,
    min_bin: float = 0.0,
    max_bin: float = 32.0,
    no_bins: int = 64,
    ptm_weight: float = 0.2,
    iptm_weight: float = 0.8,
    disorder_weight: float = 0.5,
    has_clash_weight: float = 100.0,
) -> dict:
    """AlphaFold3's ranking score: ``0.8 ipTM + 0.2 pTM + 0.5 disorder - 100 has_clash``, with
    pTM in place of the pTM/ipTM mix when only one chain has a frame.

    Returns ``ptm``, ``iptm``, ``n_chains``, ``chain_ptm``, ``chain_ids``, ``ranking_score``
    (tensors (B,) or (B, C)) and, with several chains, ``chain_pair_iptm`` (B, C, C) and
    ``chain_is_ligand``.
    """
    pae_prob = F.softmax(pae_logits, dim=-1)
    ptm = calculate_ptm(pae_prob, has_frame, min_bin, max_bin, no_bins)
    iptm = calculate_iptm(pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins)
    asym_valid = asym_id[has_frame.bool()]
    n_chains = int(torch.unique(asym_valid).numel()) if asym_valid.numel() > 0 else 0
    result = {"ptm": ptm, "iptm": iptm, "n_chains": n_chains}
    if n_chains >= 1:
        cptm = compute_chain_ptm(pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins)
        result["chain_ptm"] = cptm["chain_ptm"]
        result["chain_ids"] = cptm["chain_ids"]

    if n_chains <= 1:
        score = ptm
    else:
        score = iptm_weight * iptm + ptm_weight * ptm
        cp = compute_chain_pair_iptm_matrix(pae_prob, has_frame, asym_id, min_bin, max_bin, no_bins,
                                            is_ligand=is_ligand)
        result["chain_pair_iptm"] = cp["matrix"]
        result["chain_ids"] = cp["chain_ids"]
        result["chain_is_ligand"] = cp["chain_is_ligand"]

    score = score + disorder_weight * disorder.to(score)
    score = score - has_clash_weight * has_clash.to(score)
    result["ranking_score"] = score
    return result


def compute_ligand_iptm(chain_pair_iptm: torch.Tensor, chain_ids: list, chain_is_ligand: list) -> dict:
    """For every ligand chain, its mean ipTM with the polymer chains (AlphaFold3's ligand
    interface score): ``{asym_id: (B,)}``. Empty without both a ligand and a polymer chain."""
    lig_idxs = [i for i, is_lig in enumerate(chain_is_ligand) if is_lig]
    poly_idxs = [i for i, is_lig in enumerate(chain_is_ligand) if not is_lig]
    if not lig_idxs or not poly_idxs:
        return {}
    rows = chain_pair_iptm[..., lig_idxs, :][..., :, poly_idxs]  # (B, n_lig, n_poly)
    per_ligand = rows.mean(dim=-1)
    return {int(chain_ids[i]): per_ligand[..., k] for k, i in enumerate(lig_idxs)}


def compute_interface_confidence(
    plddt_atom: torch.Tensor,
    pde: torch.Tensor,
    contact_probs: torch.Tensor,
    token_coords: torch.Tensor,
    asym_id: torch.Tensor,
    atom_to_token_map: torch.Tensor,
    is_ligand_token: torch.Tensor,
    contact_threshold: float = 8.0,
    ligand_weight: float = 20.0,
    interface_weight: float = 10.0,
    other_weight: float = 1.0,
) -> dict:
    """Interface-focused summaries: the complex ipLDDT and ipDE defined by Boltz-2.

    ``complex_iplddt``: mean pLDDT with token weights 20 for ligands, 10 for tokens within
    ``contact_threshold`` of another chain and 1 otherwise. ``complex_ipde``: pDE averaged over
    pairs of tokens in different chains, weighted by their contact probability (lower is better;
    NaN without any inter-chain pair).

    Args:
        plddt_atom: (B, N) per-atom pLDDT.
        pde: (B, T, T) expected distance error.
        contact_probs: (B, T, T) contact probabilities from the distogram.
        token_coords: (B, T, 3) representative-atom coordinates.
        asym_id: (T,) chain of each token.
        atom_to_token_map: (N,) token of each atom.
        is_ligand_token: (T,) ligand tokens.

    Returns:
        ``complex_iplddt`` and ``complex_ipde``, (B,).
    """
    n_tokens = asym_id.shape[0]
    device = token_coords.device
    n_samples = token_coords.shape[0]
    valid = torch.ones(n_tokens, dtype=torch.bool, device=device)
    valid = valid & torch.isfinite(token_coords).all(dim=-1).all(dim=0)

    diff_chain = (asym_id[:, None] != asym_id[None, :]) & valid[:, None] & valid[None, :]
    d = torch.cdist(token_coords.float(), token_coords.float())
    near = d < contact_threshold
    is_interface_tok = (near & diff_chain.unsqueeze(0)).any(dim=-1)  # (B, T)

    a2t = atom_to_token_map.long().clamp(min=0, max=n_tokens - 1)
    w_tok = torch.full((n_samples, n_tokens), float(other_weight), device=device)
    w_tok = torch.where(is_interface_tok, torch.full_like(w_tok, float(interface_weight)), w_tok)
    # the ligand weight takes precedence: ligand tokens are almost always at an interface
    w_tok = torch.where(is_ligand_token.bool().unsqueeze(0), torch.full_like(w_tok, float(ligand_weight)), w_tok)
    w_tok = w_tok * valid.unsqueeze(0).float()
    p = plddt_atom.float()
    w_atom = w_tok[:, a2t]
    out = {"complex_iplddt": (p * w_atom).sum(dim=-1) / (w_atom.sum(dim=-1) + 1e-7)}

    e = pde.float()
    w_pair = contact_probs.float() * diff_chain.unsqueeze(0).float()
    has_iface = w_pair.sum(dim=(-1, -2)) > 0
    ipde = (e * w_pair).sum(dim=(-1, -2)) / (w_pair.sum(dim=(-1, -2)) + 1e-7)
    out["complex_ipde"] = torch.where(has_iface, ipde, torch.full_like(ipde, float("nan")))
    return out
