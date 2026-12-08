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

"""MLX counterparts of ``simplefold2.confidence.head``."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np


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

    def __call__(self, z):
        """z: (B, T, T, C). The sum over k is a matrix product per channel (channels first). a,
        b and their product are evaluated one at a time, which halves the peak memory."""
        z_in = self.norm_in(z)
        a = mx.sigmoid(self.gate_a(z_in)) * self.proj_a(z_in)
        a = mx.contiguous(a.transpose(0, 3, 1, 2) if self.outgoing else a.transpose(0, 3, 2, 1))
        mx.eval(a)
        b = mx.sigmoid(self.gate_b(z_in)) * self.proj_b(z_in)
        b = mx.contiguous(b.transpose(0, 3, 2, 1) if self.outgoing else b.transpose(0, 3, 1, 2))
        mx.eval(b)
        out = a @ b  # outgoing: z_ij <- sum_k a_ik * b_jk; incoming: z_ij <- sum_k a_ki * b_kj
        del a, b
        mx.eval(out)
        out = self.proj_out(self.norm_out(out.transpose(0, 2, 3, 1)))
        return mx.sigmoid(self.gate_out(z_in)) * out


def expected_value(logits, end=1.0):
    """Expectation of a distribution over equal-width bins on [0, end] (bin centres)."""
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = mx.array(np.arange(0.5 * bin_width, end, bin_width), dtype=mx.float32)
    return mx.sum(mx.softmax(logits, axis=-1) * bounds, axis=-1)


class ConfidenceHead(nn.Module):
    """Confidence head on a frozen SimpleFold2 trunk (see the PyTorch ``ConfidenceHead``).

    The distance bins of the token pairs are an input: they are computed in PyTorch (see
    ``__call__``). The blocks and the pair outputs are evaluated one at a time, which bounds the
    lazy graph and the memory of the pair track.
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

        self.pair_sum_a = nn.Linear(hidden_size, pair_rank, bias=False)
        self.pair_sum_b = nn.Linear(hidden_size, pair_rank, bias=False)
        self.distance_bins = mx.array(
            np.arange(distance_bin_start, distance_bin_end, distance_bin_step, dtype=np.float32)
        )
        self.distance_proj = nn.Linear(self.distance_bins.size + 1, pair_rank, bias=False)

        # lists, like the PyTorch nn.ModuleList and nn.Sequential: parameters pair_transitions.N.{0,1,3}.*
        self.blocks = [block() for _ in range(depth)]
        self.pair_to_bias_lns = [nn.LayerNorm(pair_rank) for _ in range(depth)]
        self.pair_to_bias_projs = [nn.Linear(pair_rank, num_heads, bias=False) for _ in range(depth)]
        self.pair_update_lns = [nn.LayerNorm(hidden_size) for _ in range(depth)]
        self.pair_update_projs = [nn.Linear(hidden_size, 2 * pair_rank, bias=False) for _ in range(depth)]
        self.pair_transitions = [
            [
                nn.LayerNorm(pair_rank),
                nn.Linear(pair_rank, pair_transition_n * pair_rank),
                nn.ReLU(),
                nn.Linear(pair_transition_n * pair_rank, pair_rank),
            ]
            for _ in range(depth)
        ]
        self.tri_mul_out = [TriangleMultiplicativeUpdate(pair_rank, outgoing=True) for _ in range(depth)]
        self.tri_mul_in = [TriangleMultiplicativeUpdate(pair_rank, outgoing=False) for _ in range(depth)]

        self.pae_ln = nn.LayerNorm(pair_rank)
        self.pae_head = nn.Linear(pair_rank, num_pae_bins)
        self.pde_ln = nn.LayerNorm(pair_rank)
        self.pde_head = nn.Linear(pair_rank, num_pde_bins)
        self.distogram_ln = nn.LayerNorm(pair_rank)
        self.distogram_head = nn.Linear(pair_rank, num_distogram_bins)
        self.plddt_ln = nn.LayerNorm(hidden_size)
        self.plddt_weight = mx.zeros((max_atoms_per_token, hidden_size, num_plddt_bins))

    def _pair_transition(self, i, z):
        for layer in self.pair_transitions[i]:
            z = layer(z)
        return z

    def __call__(self, s_trunk, flow_latent, distance_bin_idx, feats):
        """Confidence logits for one structure (see the PyTorch ``ConfidenceHead.forward``).

        Args:
            s_trunk: encoding-trunk latent (B, T, hidden_size).
            flow_latent: flow-trunk latent at t = 1 on the prediction (B, T, hidden_size).
            distance_bin_idx: (B, T, T) bins of the distances between the representative atoms
                of the tokens, from ``simplefold2.confidence.head.distance_bin_index``. PyTorch
                computes the distances through a matrix product, so a distance at a bin edge
                falls into the bin of the PyTorch head only when computed there.
            feats: ``atom_to_token_map`` (N,), ``atom_to_tokatom_idx`` (N,): the position of
                each atom within its token, and ``residue_index``, ``entity_id``, ``asym_id``,
                ``sym_id`` (B, T).

        Returns:
            ``pae_logits``, ``pde_logits``, ``distogram_logits`` (B, T, T, bins),
            ``plddt_logits`` (B, N, bins) and ``plddt`` (B, N) in [0, 1].
        """
        s = mx.clip(s_trunk, -self.clamp_s_trunk, self.clamp_s_trunk)
        s = self.s_trunk_ln(s)
        s = self.s_combine_proj(mx.concatenate([s, self.flow_latent_ln(flow_latent)], axis=-1))

        z = self.pair_sum_a(s)[:, :, None] + self.pair_sum_b(s)[:, None]  # (B, T, T, pair_rank)
        # rows of the projection: the product with the one-hot bins of the PyTorch head
        z = z + mx.take(self.distance_proj.weight.T, distance_bin_idx, axis=0)

        pos = mx.stack(
            [feats[k].astype(mx.float32) for k in ("residue_index", "entity_id", "asym_id", "sym_id")], axis=-1
        )  # (B, T, 4)
        for i, blk in enumerate(self.blocks):
            attn_bias = self.pair_to_bias_projs[i](self.pair_to_bias_lns[i](z))  # (B, T, T, H)
            s = blk(s, pos=pos, attention_mask=attn_bias.transpose(0, 3, 1, 2))
            p1, p2 = mx.split(self.pair_update_projs[i](self.pair_update_lns[i](s)), 2, axis=-1)
            z = z + p1[:, :, None] + p2[:, None]
            mx.eval(s, z)
            z = z + self.tri_mul_out[i](z)
            mx.eval(z)
            z = z + self.tri_mul_in[i](z)
            mx.eval(z)
            z = z + self._pair_transition(i, z)
            mx.eval(z)

        pae_logits = self.pae_head(self.pae_ln(z))
        mx.eval(pae_logits)
        pde_logits = self.pde_head(self.pde_ln(z + z.transpose(0, 2, 1, 3)))
        mx.eval(pde_logits)
        distogram_logits = self.distogram_head(self.distogram_ln(z))
        distogram_logits = distogram_logits + distogram_logits.transpose(0, 2, 1, 3)
        del z

        a = self.plddt_ln(mx.take(s, feats["atom_to_token_map"], axis=1))  # (B, N, hidden_size)
        tokatom_idx = mx.minimum(feats["atom_to_tokatom_idx"], self.max_atoms_per_token - 1)
        # the logits of every atom for all positions, then those of its own position (the PyTorch
        # head gathers a (hidden_size, bins) weight matrix per atom instead)
        n_pos, _, n_bins = self.plddt_weight.shape
        logits = a @ self.plddt_weight.transpose(1, 0, 2).reshape(self.hidden_size, n_pos * n_bins)
        logits = logits.reshape(*a.shape[:2], n_pos, n_bins)
        plddt_logits = mx.take_along_axis(logits, tokatom_idx[None, :, None, None], axis=2)[:, :, 0]
        return {
            "pae_logits": pae_logits,
            "pde_logits": pde_logits,
            "distogram_logits": distogram_logits,
            "plddt_logits": plddt_logits,
            "plddt": expected_value(plddt_logits),
        }
