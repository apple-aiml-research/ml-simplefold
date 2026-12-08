#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

import torch


def center_coords(atom_coords: torch.Tensor, atom_mask: torch.Tensor) -> torch.Tensor:
    """Subtract the masked centroid. atom_coords (B, N, 3), atom_mask (B, N)."""
    atom_mean = torch.sum(
        atom_coords * atom_mask[:, :, None], dim=1, keepdim=True
    ) / torch.sum(atom_mask[:, :, None], dim=1, keepdim=True)
    return atom_coords - atom_mean
