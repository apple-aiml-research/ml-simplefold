#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterpart of ``simplefold2.model.flow_transformer``."""

import mlx.core as mx
import mlx.nn as nn

from simplefold2.model.mlx.layers import LinearProjector
from simplefold2.model.plm.dims import PLM_DIMS, parse_protein_lm

# Epsilon of torch.nn.functional.rms_norm for fp32 inputs (torch.finfo(torch.float32).eps).
_FP32_EPS = 1.1920928955078125e-07


class BioMoleculeFlowTransformer(nn.Module):
    """SimpleFold2 denoiser (see the PyTorch ``BioMoleculeFlowTransformer``; same arguments and
    parameter names).

    The features come from ``simplefold2.model.mlx.processor``. Atom-token maps are applied as
    gathers instead of products with the dense one-hot ``atom_to_token``: token to atom is
    exact, and the pooling of atoms to tokens sums each token's atoms in a fixed order
    (``_pool_idx`` / ``_pool_w``), so results are deterministic. Inputs are one structure at a
    time (batch size 1).
    """

    def __init__(
        self,
        encoding_trunk,
        flow_trunk,
        atom_encoder,
        atom_decoder,
        time_embedder,
        index_embedder,
        coord_embedder,
        velocity_module,
        hidden_size=1152,
        num_heads=16,
        atom_num_heads=4,
        output_channels=3,
        atom_hidden_size_enc=256,
        atom_hidden_size_dec=256,
        protein_lm="fuse:E1-600m_msa/esmc_6b_fullseq",
        bond_dim=-1,
        use_length_condition=False,
        use_self_conditioning=False,
        self_cond_level="token",
        self_cond_mode="concat",
        self_cond_feature="coord_rep",
        self_cond_rollout_steps=1,
        use_chirality=False,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.bond_dim = bond_dim
        self.use_bond = bond_dim > 0
        self.use_length_condition = use_length_condition
        self.atom_hidden_size_enc = atom_hidden_size_enc
        self.atom_hidden_size_dec = atom_hidden_size_dec
        self.use_chirality = use_chirality
        self.use_self_conditioning = use_self_conditioning

        self.coord_embedder = coord_embedder
        coord_embed_channels = coord_embedder.embed_dim
        self.index_embedder = index_embedder
        index_embed_channels = index_embedder.embed_dim
        self.time_embedder = time_embedder

        if self.use_length_condition:
            self.length_embedder = LinearProjector(in_features=1, hidden_size=hidden_size, bias=False)

        self.encoding_trunk = encoding_trunk
        self.flow_trunk = flow_trunk
        self.atom_encoder = atom_encoder
        self.atom_decoder = atom_decoder

        atom_feat_dim = 425 + coord_embed_channels * 2 + index_embed_channels
        self.atom_input_proj = LinearProjector(in_features=atom_feat_dim, hidden_size=hidden_size)

        self.protein_lm_is_fused = protein_lm.startswith("fuse:")
        sub_names = parse_protein_lm(protein_lm)
        self._esm_sub_dims = tuple(PLM_DIMS[n]["esm_s_dim"] for n in sub_names)
        # a list, like the PyTorch nn.ParameterList: parameters esm_combine.0, esm_combine.1, ...
        self.esm_combine = [mx.zeros((PLM_DIMS[n]["esm_num_layers"],)) for n in sub_names]

        residue_feat_dim = 37 + sum(self._esm_sub_dims)
        if self.use_bond:
            residue_feat_dim += bond_dim
        if self.use_chirality:
            residue_feat_dim += 4
        self.residue_input_proj = LinearProjector(residue_feat_dim, hidden_size)

        if self.use_self_conditioning:
            if (self_cond_level, self_cond_mode, self_cond_feature) != ("token", "concat", "coord_rep"):
                raise ValueError(
                    "Only token-level concat self-conditioning on the representative atom is "
                    f"supported, got level={self_cond_level!r} mode={self_cond_mode!r} "
                    f"feature={self_cond_feature!r}"
                )
            self.sc_concat_proj = nn.Linear(hidden_size + coord_embed_channels, hidden_size)

        self.flow_latent_project = LinearProjector(in_features=hidden_size * 2, hidden_size=hidden_size)
        self.atom_encoder_down_proj = LinearProjector(in_features=hidden_size, hidden_size=atom_hidden_size_enc)
        self.atom_encoder_up_proj = LinearProjector(in_features=atom_hidden_size_enc, hidden_size=hidden_size)
        self.atom_decoder_down_proj = LinearProjector(in_features=hidden_size, hidden_size=atom_hidden_size_dec)
        self.atom_encoder_c_proj = LinearProjector(
            in_features=hidden_size, hidden_size=atom_hidden_size_enc, bias=False
        )
        self.atom_decoder_c_proj = LinearProjector(
            in_features=hidden_size, hidden_size=atom_hidden_size_dec, bias=False
        )

        self.velocity_module = velocity_module

    def _encoder_forward(self, feats, c_emb, residue_pe_pos):
        """Build residue features, run the encoding trunk, and return (encoding_latent, res_feat)."""
        res_feat = mx.concatenate(
            [
                feats["is_protein"][..., None].astype(mx.float32),  # [B, M, 1]
                feats["is_rna"][..., None].astype(mx.float32),  # [B, M, 1]
                feats["is_dna"][..., None].astype(mx.float32),  # [B, M, 1]
                feats["is_ligand"][..., None].astype(mx.float32),  # [B, M, 1]
                feats["is_atomized"][..., None].astype(mx.float32),  # [B, M, 1]
                feats["restype"].astype(mx.float32),  # [B, M, 32]
            ],
            axis=-1,
        )  # [B, M, 37]

        residue_input = [res_feat, feats["esm_s"]]
        if self.use_bond:
            residue_input.append(feats["token_bonds_laplacian"])
        if self.use_chirality:
            residue_input.append(feats["token_chiral_feats"])

        encoding_latent = self.residue_input_proj(mx.concatenate(residue_input, axis=-1))
        encoding_latent = self.encoding_trunk(encoding_latent, c=c_emb, pos=residue_pe_pos)
        return encoding_latent, res_feat

    def _apply_self_cond(self, latent, sc_coords):
        """Concat the Fourier-embedded self-cond coords onto ``latent`` (B, *, hidden) and
        reproject (zeros when there is no estimate yet)."""
        if sc_coords is not None:
            sc_emb = self.coord_embedder(sc_coords)
        else:
            sc_emb = mx.zeros((*latent.shape[:-1], self.coord_embedder.embed_dim), dtype=latent.dtype)
        return self.sc_concat_proj(mx.concatenate([latent, sc_emb], axis=-1))

    @staticmethod
    def _pool_tokens(atom_latent, feats):
        """Mean over the atoms of every token: (B, N, D) -> (B, M, D)."""
        idx, w = feats["_pool_idx"], feats["_pool_w"]  # (M, A): atom indices, 1 / (count + 1e-6)
        B, D = atom_latent.shape[0], atom_latent.shape[-1]
        atoms = mx.take(atom_latent, idx.reshape(-1), axis=1).reshape(B, *idx.shape, D)
        return mx.sum(atoms * w[None, :, :, None], axis=2)

    def _atom_flow_encoder_forward(self, noised_pos, feats, res_feat, c_emb, atom_pe_pos, self_cond_pos=None):
        """Run the atom encoder and return (atom_flow_latent, flow_latent)."""
        B, N = noised_pos.shape[:2]
        atom_to_token_idx = feats["atom_to_token_map"]  # [B, N]
        atom_feat_from_res = mx.take(res_feat, atom_to_token_idx[0], axis=1)  # [B, N, 37]
        atom_index_from_res = self.index_embedder(atom_to_token_idx[..., None].astype(mx.float32))
        ref_pos_emb = self.coord_embedder(feats["ref_pos"])
        noised_pos_emb = self.coord_embedder(noised_pos)  # (B, N, PD1)
        atom_input = mx.concatenate(
            [
                ref_pos_emb,  # (B, N, PD1)
                noised_pos_emb,  # (B, N, PD1)
                atom_feat_from_res,  # (B, N, 37)
                atom_index_from_res,  # (B, N, PD2)
                feats["ref_charge"][..., None].astype(mx.float32),  # (B, N, 1)
                feats["ref_mask"][..., None].astype(mx.float32),  # (B, N, 1)
                feats["resolved_atom_mask"][..., None].astype(mx.float32),  # (B, N, 1)
                feats["is_atomized_atom_level"][..., None].astype(mx.float32),  # (B, N, 1)
                feats["ref_element"].astype(mx.float32),  # (B, N, 128)
                feats["ref_atom_name_chars"].reshape(B, N, 4 * 64).astype(mx.float32),  # (B, N, 256)
            ],
            axis=-1,
        )  # (B, N, PD1*2+PD2+425)
        atom_input = self.atom_input_proj(atom_input)  # (B, N, D)

        atom_flow_latent = self.atom_encoder_down_proj(atom_input)
        atom_c_emb_enc = self.atom_encoder_c_proj(c_emb)
        atom_flow_latent = self.atom_encoder(atom_flow_latent, c=atom_c_emb_enc, pos=atom_pe_pos)
        atom_flow_latent = self.atom_encoder_up_proj(atom_flow_latent)

        # group atom-level latents to token-level latents
        flow_latent = self._pool_tokens(atom_flow_latent, feats)

        if self.use_self_conditioning:
            sc_token = None
            if self_cond_pos is not None:
                rep = mx.clip(feats["token_rep_atom_idxs"][0], 0, N - 1)
                sc_token = mx.take(self_cond_pos, rep, axis=1)  # (B, M, 3)
            flow_latent = self._apply_self_cond(flow_latent, sc_token)

        return atom_flow_latent, flow_latent

    def _residue_flow_forward(self, flow_latent, encoding_latent, c_emb, residue_pe_pos):
        """Run the residue flow trunk and return the flow latent."""
        flow_latent = mx.concatenate([flow_latent, encoding_latent], axis=-1)
        flow_latent = self.flow_latent_project(flow_latent)
        return self.flow_trunk(flow_latent, c=c_emb, pos=residue_pe_pos)

    def _atom_flow_decoder_forward(self, flow_latent, atom_flow_latent, feats, c_emb, atom_pe_pos):
        """Ungroup token latents, run atom decoder, and return velocity output."""
        atom_output = mx.take(flow_latent, feats["atom_to_token_map"][0], axis=1)

        # add long-skip connection
        atom_flow_latent = atom_output + atom_flow_latent
        atom_flow_latent = self.atom_decoder_down_proj(atom_flow_latent)

        atom_c_emb_dec = self.atom_decoder_c_proj(c_emb)
        atom_flow_latent = self.atom_decoder(atom_flow_latent, c=atom_c_emb_dec, pos=atom_pe_pos)

        return self.velocity_module(atom_flow_latent, c=c_emb)

    def _combine_esm_layers(self, feats):
        """Mix the raw per-layer states of each PLM (``feats["esm_layers"]``) with
        ``softmax(esm_combine[i])``, RMS-normalise each mix in fp32 when several PLMs are fused,
        and concatenate them into ``feats["esm_s"]``. Does nothing once the raw states have been
        consumed (later sampler steps)."""
        layers = feats.pop("esm_layers", None)
        if layers is None:
            return feats

        embeddings = []
        for i, raw in enumerate(layers):
            weights = mx.softmax(self.esm_combine[i], axis=0).astype(raw.dtype)  # (N_i,)
            emb = mx.einsum("btnc,n->btc", raw, weights)  # (1, T, D_i)
            if self.protein_lm_is_fused:
                emb = mx.fast.rms_norm(emb.astype(mx.float32), None, _FP32_EPS).astype(emb.dtype)
            embeddings.append(emb)
        feats["esm_s"] = mx.concatenate(embeddings, axis=-1)
        return feats

    def __call__(self, noised_pos, t, feats, latent=None, self_cond_pos=None):
        """Velocity for the noised coordinates ``noised_pos`` (1, N, 3) at flow time ``t`` (1,).

        ``latent`` is the encoding-trunk output returned by an earlier call on the same
        ``feats``; it is reused instead of running the encoding trunk again. ``self_cond_pos``
        (1, N, 3) is the previous clean-structure estimate (None on the first step). Also
        returns the encoding-trunk latent and the flow-trunk output (``flow_latent``, read by
        the confidence model).
        """
        self._combine_esm_layers(feats)

        residue_pe_pos = mx.stack(
            [feats[k].astype(mx.float32) for k in ("residue_index", "entity_id", "asym_id", "sym_id")],
            axis=-1,
        )  # (B, M, 4)

        c_emb = self.time_embedder(t)  # (B, D)
        if self.use_length_condition:
            length = feats["max_num_tokens"].astype(mx.float32)[..., None]
            c_emb = c_emb + self.length_embedder(mx.log(length))

        if latent is None:
            latent, res_feat = self._encoder_forward(feats, c_emb, residue_pe_pos)
            feats["_res_feat"] = res_feat  # for the calls that reuse the latent
        else:
            res_feat = feats["_res_feat"]

        # positional encodings for atom tokens
        atom_pe_pos = mx.concatenate(
            [feats["ref_space_uid"][..., None].astype(mx.float32), feats["ref_pos"]], axis=-1
        )  # (B, N, 4)

        atom_flow_latent, flow_latent = self._atom_flow_encoder_forward(
            noised_pos, feats, res_feat, c_emb, atom_pe_pos, self_cond_pos=self_cond_pos
        )
        flow_latent = self._residue_flow_forward(flow_latent, latent, c_emb, residue_pe_pos)
        output = self._atom_flow_decoder_forward(flow_latent, atom_flow_latent, feats, c_emb, atom_pe_pos)

        return {
            "predict_velocity": output,
            "latent": latent,
            "flow_latent": flow_latent,
        }
