#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Adapted from the confidence head of https://github.com/bytedance/Protenix (AlphaFold3 Algorithm 31),
# licensed under Apache License 2.0, Copyright 2024 ByteDance and/or its affiliates; the pair update
# from PairReprUpdate of https://github.com/NVIDIA-Digital-Bio/la-proteina, licensed under Apache
# License 2.0, Copyright 2025 NVIDIA; the distance embedding and ``expected_value`` from
# https://github.com/jwohlwend/boltz, licensed under MIT License, Copyright (c) 2024 Jeremy Wohlwend,
# Gabriele Corso, Saro Passaro.

"""Confidence head: pAE, pDE, a distogram and per-atom pLDDT for one predicted structure.

AlphaFold3's confidence head (Algorithm 31) adapted to SimpleFold2, which has no pair
representation: the head builds its own pair track (rank 64) from the trunk latents and the
predicted inter-token distances, and refines it alongside the token track with pair-biased
attention, triangle multiplicative updates and pair transitions.
"""

import torch
from torch import nn


class TriangleMultiplicativeUpdate(nn.Module):
    """Triangle multiplicative update (AlphaFold2 Algorithms 11-12), outgoing or incoming edges."""

    def __init__(self, dim: int, outgoing: bool = True):
        super().__init__()
        self.outgoing = outgoing
        self.norm_in = nn.LayerNorm(dim)
        self.proj_a = nn.Linear(dim, dim, bias=False)
        self.proj_b = nn.Linear(dim, dim, bias=False)
        self.gate_a = nn.Linear(dim, dim, bias=False)
        self.gate_b = nn.Linear(dim, dim, bias=False)
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, dim, bias=False)
        self.gate_out = nn.Linear(dim, dim, bias=False)

    def forward(self, z):
        """z: (B, T, T, C)."""
        z_in = self.norm_in(z)
        a = torch.sigmoid(self.gate_a(z_in)) * self.proj_a(z_in)
        b = torch.sigmoid(self.gate_b(z_in)) * self.proj_b(z_in)
        if self.outgoing:
            out = torch.einsum("bikc,bjkc->bijc", a, b)  # z_ij <- sum_k a_ik * b_jk
        else:
            out = torch.einsum("bkic,bkjc->bijc", a, b)  # z_ij <- sum_k a_ki * b_kj
        out = self.proj_out(self.norm_out(out))
        return torch.sigmoid(self.gate_out(z_in)) * out


def distance_bin_index(x, token_to_rep_atom, distance_bins):
    """Bin of the distance between the representative atoms of every token pair, (B, T, T)."""
    rep_coords = torch.bmm(token_to_rep_atom.float(), x)  # (B, T, 3)
    dist = torch.cdist(rep_coords, rep_coords)  # (B, T, T)
    return (dist.unsqueeze(-1) > distance_bins).sum(dim=-1)


def expected_value(logits, end=1.0):
    """Expectation of a distribution over equal-width bins on [0, end] (bin centres)."""
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = torch.arange(start=0.5 * bin_width, end=end, step=bin_width, device=logits.device)
    probs = nn.functional.softmax(logits, dim=-1)
    return torch.sum(probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape), dim=-1)


class ConfidenceHead(nn.Module):
    """Confidence head on a frozen SimpleFold2 trunk.

    Inputs are the encoding-trunk latent and the flow-trunk latent of the trunk run at t = 1 on
    the predicted structure, and the predicted coordinates (Angstrom). Per block: the pair track
    gives per-head attention biases for a transformer block on the token track, the token track
    updates the pair track (outer sum), then two triangle multiplicative updates (outgoing,
    incoming) and a pair transition. Outputs: pAE and pDE logits (T, T, bins), distogram logits
    (T, T, bins) and per-atom pLDDT logits from position-indexed weights (AlphaFold3).
    """

    def __init__(
        self,
        block,
        hidden_size: int = 2048,
        pair_rank: int = 64,
        depth: int = 4,
        num_heads: int = 32,
        pair_transition_n: int = 2,
        num_plddt_bins: int = 50,
        num_pae_bins: int = 64,
        num_pde_bins: int = 64,
        num_distogram_bins: int = 64,
        distance_bin_start: float = 3.25,
        distance_bin_end: float = 52.0,
        distance_bin_step: float = 1.25,
        max_atoms_per_token: int = 24,
        clamp_s_trunk: float = 512.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.pair_rank = pair_rank
        self.max_atoms_per_token = max_atoms_per_token
        self.clamp_s_trunk = float(clamp_s_trunk)

        self.s_trunk_ln = nn.LayerNorm(hidden_size)
        self.flow_latent_ln = nn.LayerNorm(hidden_size)
        self.s_combine_proj = nn.Linear(2 * hidden_size, hidden_size, bias=False)

        # pair track: outer sum of two projections plus the binned distances of the
        # representative atoms
        self.pair_sum_a = nn.Linear(hidden_size, pair_rank, bias=False)
        self.pair_sum_b = nn.Linear(hidden_size, pair_rank, bias=False)
        self.register_buffer("distance_bins", torch.arange(distance_bin_start, distance_bin_end, distance_bin_step))
        self.distance_proj = nn.Linear(len(self.distance_bins) + 1, pair_rank, bias=False)

        self.blocks = nn.ModuleList([block() for _ in range(depth)])
        self.pair_to_bias_lns = nn.ModuleList([nn.LayerNorm(pair_rank) for _ in range(depth)])
        self.pair_to_bias_projs = nn.ModuleList([nn.Linear(pair_rank, num_heads, bias=False) for _ in range(depth)])
        self.pair_update_lns = nn.ModuleList([nn.LayerNorm(hidden_size) for _ in range(depth)])
        self.pair_update_projs = nn.ModuleList(
            [nn.Linear(hidden_size, 2 * pair_rank, bias=False) for _ in range(depth)]
        )
        self.pair_transitions = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(pair_rank),
                    nn.Linear(pair_rank, pair_transition_n * pair_rank),
                    nn.ReLU(),
                    nn.Linear(pair_transition_n * pair_rank, pair_rank),
                )
                for _ in range(depth)
            ]
        )
        self.tri_mul_out = nn.ModuleList([TriangleMultiplicativeUpdate(pair_rank, outgoing=True) for _ in range(depth)])
        self.tri_mul_in = nn.ModuleList([TriangleMultiplicativeUpdate(pair_rank, outgoing=False) for _ in range(depth)])

        self.pae_ln = nn.LayerNorm(pair_rank)
        self.pae_head = nn.Linear(pair_rank, num_pae_bins)
        self.pde_ln = nn.LayerNorm(pair_rank)
        self.pde_head = nn.Linear(pair_rank, num_pde_bins)
        self.distogram_ln = nn.LayerNorm(pair_rank)
        self.distogram_head = nn.Linear(pair_rank, num_distogram_bins)
        self.plddt_ln = nn.LayerNorm(hidden_size)
        self.plddt_weight = nn.Parameter(torch.zeros(max_atoms_per_token, hidden_size, num_plddt_bins))

    def _distance_embedding(self, x, token_to_rep_atom):
        """Binned distances between the representative atoms, (B, T, T, pair_rank)."""
        bin_idx = distance_bin_index(x, token_to_rep_atom, self.distance_bins)
        onehot = nn.functional.one_hot(bin_idx, num_classes=len(self.distance_bins) + 1).float()
        return self.distance_proj(onehot)

    def forward(self, s_trunk, flow_latent, x, feats):
        """Confidence logits for one structure.

        Args:
            s_trunk: encoding-trunk latent (B, T, hidden_size).
            flow_latent: flow-trunk latent at t = 1 on the prediction (B, T, hidden_size).
            x: predicted coordinates, centred, in Angstrom (B, N, 3).
            feats: ``token_to_rep_atom`` (B, T, N) one-hot, ``atom_to_token_map`` (N,),
                ``atom_to_tokatom_idx`` (N,): the position of each atom within its token, and
                ``residue_index``, ``entity_id``, ``asym_id``, ``sym_id`` (B, T).

        Returns:
            ``pae_logits``, ``pde_logits``, ``distogram_logits`` (B, T, T, bins),
            ``plddt_logits`` (B, N, bins) and ``plddt`` (B, N) in [0, 1].
        """
        s = torch.clamp(s_trunk, min=-self.clamp_s_trunk, max=self.clamp_s_trunk)
        s = self.s_trunk_ln(s)
        s = self.s_combine_proj(torch.cat([s, self.flow_latent_ln(flow_latent)], dim=-1))

        z = self.pair_sum_a(s).unsqueeze(2) + self.pair_sum_b(s).unsqueeze(1)  # (B, T, T, pair_rank)
        z = z + self._distance_embedding(x, feats["token_to_rep_atom"])

        pos = torch.cat(
            [feats[k].unsqueeze(-1).float() for k in ("residue_index", "entity_id", "asym_id", "sym_id")], dim=-1
        )  # (B, T, 4)
        for i, blk in enumerate(self.blocks):
            attn_bias = self.pair_to_bias_projs[i](self.pair_to_bias_lns[i](z))  # (B, T, T, H)
            s = blk(latents=s, pos=pos, attention_mask=attn_bias.permute(0, 3, 1, 2))
            p1, p2 = self.pair_update_projs[i](self.pair_update_lns[i](s)).chunk(2, dim=-1)
            z = z + p1.unsqueeze(2) + p2.unsqueeze(1)
            z = z + self.tri_mul_out[i](z)
            z = z + self.tri_mul_in[i](z)
            z = z + self.pair_transitions[i](z)

        pae_logits = self.pae_head(self.pae_ln(z))
        pde_logits = self.pde_head(self.pde_ln(z + z.transpose(1, 2)))
        distogram_logits = self.distogram_head(self.distogram_ln(z))
        distogram_logits = distogram_logits + distogram_logits.transpose(1, 2)

        a = s[:, feats["atom_to_token_map"]]  # (B, N, hidden_size)
        tokatom_idx = feats["atom_to_tokatom_idx"].clamp(max=self.max_atoms_per_token - 1)
        plddt_logits = torch.einsum("...nc,ncb->...nb", self.plddt_ln(a), self.plddt_weight[tokatom_idx])
        return {
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "plddt_logits": plddt_logits,
            "plddt": expected_value(plddt_logits),
        }
