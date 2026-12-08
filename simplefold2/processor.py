#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Model-side preprocessing: token/atom maps, coordinate scaling, PLM features, chirality."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from simplefold2.geometry import center_coords


def aggregate_chirality_to_tokens(
    atom_to_token_map: torch.Tensor,
    n_tokens: int,
    is_ligand_per_token: torch.Tensor,
    chiral_atom_center_idxs: torch.Tensor | None = None,
    chiral_atom_is_r: torch.Tensor | None = None,
    include_non_ligand: bool = False,
) -> torch.Tensor:
    """Aggregate atom-level chirality (R/S) labels to per-token 4-d one-hot features.

    By default, only chiral centers on ligand tokens contribute; protein/DNA/RNA tokens
    are assigned [1, 0, 0, 0] (no_chiral) since their stereochemistry is already
    captured by `restype`.

    Args:
        atom_to_token_map: (N_atoms,) int, the token of each atom.
        n_tokens: number of tokens.
        is_ligand_per_token: (T,) bool, token-level ligand mask (``batch["is_ligand"]``).
        chiral_atom_center_idxs: (C,) long, atom indices of the chiral centres.
        chiral_atom_is_r: (C,) bool, True for R and False for S.
        include_non_ligand: also encode the chirality of protein, DNA and RNA tokens.

    Returns:
        (T, 4) float tensor: [no_chiral, R, S, mixed].
    """
    device = atom_to_token_map.device
    out = torch.zeros(n_tokens, 4, device=device)

    if chiral_atom_center_idxs is None or chiral_atom_is_r is None or chiral_atom_center_idxs.shape[0] == 0:
        out[:, 0] = 1.0
        return out

    center_tokens = atom_to_token_map[chiral_atom_center_idxs].long()
    is_r = chiral_atom_is_r.to(device)

    if not include_non_ligand:
        keep = is_ligand_per_token.to(device=device, dtype=torch.bool)[center_tokens]
        center_tokens = center_tokens[keep]
        is_r = is_r[keep]

    if center_tokens.shape[0] == 0:
        out[:, 0] = 1.0
        return out

    ones = torch.ones(center_tokens.shape[0], device=device)
    counts = torch.zeros(n_tokens, device=device)
    counts.scatter_add_(0, center_tokens, ones)

    r_count = torch.zeros(n_tokens, device=device)
    r_count.scatter_add_(0, center_tokens, is_r.float())
    s_count = counts - r_count

    has_chiral = counts > 0
    all_r = has_chiral & (s_count == 0)
    all_s = has_chiral & (r_count == 0)
    mixed = has_chiral & (r_count > 0) & (s_count > 0)

    out[:, 0] = (~has_chiral).float()
    out[:, 1] = all_r.float()
    out[:, 2] = all_s.float()
    out[:, 3] = mixed.float()
    return out


def batch_to_device(batch, device):
    """Add the batch dimension (of size 1) to every tensor except ``coords``, which has it, and
    move the tensors to ``device``."""
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if k != "coords":
                v = v.unsqueeze(0)
            batch[k] = v.to(device)
    return batch


class ProteinEmbeddingProcessor:
    """Prepare a featurized input for the denoiser and map its output back to Angstrom.

    ``scale`` divides the atom coordinates and ``ref_scale`` the reference-conformer
    coordinates; the PLM embedder's raw layer states are stashed for the architecture. Inputs
    are one structure at a time (batch size 1).
    """

    def __init__(
        self,
        device,
        embedder: nn.Module,
        scale=16.0,
        ref_scale=5.0,
        use_chirality=False,
        chirality_include_non_ligand=False,
    ):
        self.device = device
        self.scale = scale
        self.ref_scale = ref_scale
        self.embedder = embedder
        self.use_chirality = use_chirality
        self.chirality_include_non_ligand = chirality_include_non_ligand

    def _stash_esm_layers(self, batch, cached_plm=None):
        """Populate ``batch["esm_layers"]``: one raw ``(1, T, N, D)`` tensor per PLM."""
        from simplefold2.model.plm.fused import FusedEmbedder

        if isinstance(self.embedder, FusedEmbedder):
            self.embedder.get_dit_embedding_raw(batch, cached=cached_plm)
            return
        batch["esm_layers"] = [self.embedder.get_dit_embedding_raw(batch)]

    def preprocess_inference(self, batch, cached_plm=None):
        n_tokens = batch["residue_index"].shape[0]

        atom_to_token = F.one_hot(
            batch["atom_to_token_map"].long(), num_classes=n_tokens
        )
        batch["atom_to_token"] = atom_to_token

        # Normalize coordinates
        batch["coords"] = batch["coords"].float() / self.scale
        batch["ref_pos"] = batch["ref_pos"].float() / self.ref_scale

        # Raw per-sub-LM PLM layer states; the architecture applies the learned layer-mix.
        self._stash_esm_layers(batch, cached_plm=cached_plm)

        # Aggregate chirality features to token-level before batching
        if self.use_chirality:
            batch["token_chiral_feats"] = aggregate_chirality_to_tokens(
                atom_to_token_map=batch["atom_to_token_map"],
                n_tokens=n_tokens,
                is_ligand_per_token=batch["is_ligand"],
                chiral_atom_center_idxs=batch.get("chiral_atom_center_idxs"),
                chiral_atom_is_r=batch.get("chiral_atom_is_r"),
                include_non_ligand=self.chirality_include_non_ligand,
            )

        batch = batch_to_device(batch, self.device)
        batch["atom_pad_mask"] = torch.ones(
            batch["coords"].shape[:2], dtype=torch.bool, device=batch["coords"].device
        )
        return batch

    def postprocess(self, out_dict, batch):
        y_sampled = out_dict["denoised_coords"]
        atom_mask = torch.ones(
            (y_sampled.shape[0], y_sampled.shape[1]), dtype=torch.bool, device=y_sampled.device
        )
        y_sampled = center_coords(y_sampled, atom_mask)
        out_dict["denoised_coords"] = y_sampled * self.scale
        return out_dict
