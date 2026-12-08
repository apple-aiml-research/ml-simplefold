#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

import torch
import torch.nn.functional as F
from torch import nn

from simplefold2.model.layers import LinearProjector
from simplefold2.model.plm.dims import PLM_DIMS, parse_protein_lm


class BioMoleculeFlowTransformer(nn.Module):
    """SimpleFold2 denoiser: predicts the flow-matching velocity of all heavy atoms.

    Pipeline per call: residue features (+ PLM embeddings, bond Laplacian, ligand chirality)
    -> encoding trunk (run once per structure and cached by the sampler) -> atom encoder
    on the noised coordinates -> token pooling (+ self-conditioning on the previous clean
    estimate) -> flow trunk -> atom decoder -> velocity.

    Inputs are one structure at a time (batch size 1). ``num_heads``, ``atom_num_heads``,
    ``output_channels`` and ``self_cond_rollout_steps`` are configuration entries that do not
    affect inference.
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
        # Self-conditioning on the previous clean-structure estimate: the representative atom
        # of every token is Fourier-embedded, concatenated onto the token latent before the flow
        # trunk and re-projected (zeros when there is no estimate).
        use_self_conditioning=False,
        self_cond_level="token",
        self_cond_mode="concat",
        self_cond_feature="coord_rep",
        self_cond_rollout_steps=1,
        use_chirality=False,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.output_channels = output_channels
        self.num_heads = num_heads
        self.atom_num_heads = atom_num_heads
        self.bond_dim = bond_dim
        self.use_bond = bond_dim > 0
        self.use_length_condition = use_length_condition
        self.atom_hidden_size_enc = atom_hidden_size_enc
        self.atom_hidden_size_dec = atom_hidden_size_dec
        self.use_chirality = use_chirality
        self.use_self_conditioning = use_self_conditioning
        self.self_cond_level = self_cond_level
        self.self_cond_mode = self_cond_mode
        self.self_cond_feature = self_cond_feature
        self.self_cond_rollout_steps = int(self_cond_rollout_steps)

        # initialize positional embedders
        self.coord_embedder = coord_embedder
        coord_embed_channels = coord_embedder.embed_dim
        self.index_embedder = index_embedder
        index_embed_channels = index_embedder.embed_dim
        self.time_embedder = time_embedder

        if self.use_length_condition:
            self.length_embedder = LinearProjector(
                in_features=1,
                hidden_size=hidden_size,
                bias=False,
            )

        # initialize encoding trunk
        self.encoding_trunk = encoding_trunk

        # initialize residue flow-matching trunk
        self.flow_trunk = flow_trunk

        # initialize atom encoder and decoder
        self.atom_encoder = atom_encoder
        self.atom_decoder = atom_decoder

        # initialize atom input feature projection
        atom_feat_dim = 425  # dimension of all concat atom features
        atom_feat_dim += coord_embed_channels * 2 + index_embed_channels
        self.atom_input_proj = LinearProjector(
            in_features=atom_feat_dim,
            hidden_size=hidden_size,
        )

        # Learned softmax mix over the layers of each PLM (``esm_combine``), in the order of the
        # PLM specifier; applied to the raw per-layer states at the top of forward.
        self.protein_lm = protein_lm
        self.protein_lm_is_fused = protein_lm.startswith("fuse:")
        _sub_names = parse_protein_lm(protein_lm)
        self._esm_sub_num_layers = [PLM_DIMS[n]["esm_num_layers"] for n in _sub_names]
        self._esm_sub_dims = [PLM_DIMS[n]["esm_s_dim"] for n in _sub_names]
        self.esm_combine = nn.ParameterList(
            [
                nn.Parameter(torch.randn(n_layers) * 0.02)
                for n_layers in self._esm_sub_num_layers
            ]
        )

        # initialize residue input feature projection
        residue_feat_dim = 37  # dimension of all concat residue features
        residue_feat_dim += sum(self._esm_sub_dims)
        if self.use_bond:
            residue_feat_dim += bond_dim
        if self.use_chirality:
            residue_feat_dim += 4  # R/S one-hot: [no_chiral, R, S, mixed]
        self.residue_input_proj = LinearProjector(residue_feat_dim, hidden_size)

        if self.use_self_conditioning:
            if (self_cond_level, self_cond_mode, self_cond_feature) != (
                "token",
                "concat",
                "coord_rep",
            ):
                raise ValueError(
                    "Only token-level concat self-conditioning on the representative atom is "
                    f"supported, got level={self_cond_level!r} mode={self_cond_mode!r} "
                    f"feature={self_cond_feature!r}"
                )
            self.sc_concat_proj = nn.Linear(
                hidden_size + coord_embed_channels, hidden_size
            )

        # initialize internal projections that align dimensions
        self.flow_latent_project = LinearProjector(
            in_features=hidden_size * 2,
            hidden_size=hidden_size,
        )

        self.atom_encoder_down_proj = LinearProjector(
            in_features=hidden_size, hidden_size=self.atom_hidden_size_enc
        )
        self.atom_encoder_up_proj = LinearProjector(
            in_features=self.atom_hidden_size_enc,
            hidden_size=hidden_size,
        )
        self.atom_decoder_down_proj = LinearProjector(
            in_features=hidden_size, hidden_size=self.atom_hidden_size_dec
        )

        self.atom_encoder_c_proj = LinearProjector(
            in_features=hidden_size,
            hidden_size=self.atom_hidden_size_enc,
            bias=False,
        )
        self.atom_decoder_c_proj = LinearProjector(
            in_features=hidden_size,
            hidden_size=self.atom_hidden_size_dec,
            bias=False,
        )

        self.velocity_module = velocity_module

    def _encoder_forward(self, feats, c_emb, residue_pe_pos):
        """Build residue features, run the encoding trunk, and return (encoding_latent, res_feat)."""
        res_feat = torch.cat(
            [
                feats["is_protein"].unsqueeze(-1).float(),  # [B, M, 1]
                feats["is_rna"].unsqueeze(-1).float(),  # [B, M, 1]
                feats["is_dna"].unsqueeze(-1).float(),  # [B, M, 1]
                feats["is_ligand"].unsqueeze(-1).float(),  # [B, M, 1]
                feats["is_atomized"].unsqueeze(-1).float(),  # [B, M, 1]
                feats["restype"].float(),  # [B, M, 32]
            ],
            dim=-1,
        )  # [B, M, 37]

        residue_input = [res_feat, feats["esm_s"]]

        if self.use_bond:
            residue_input.append(feats["token_bonds_laplacian"])

        if self.use_chirality:
            residue_input.append(feats["token_chiral_feats"])

        encoding_latent = self.residue_input_proj(torch.cat(residue_input, dim=-1))

        encoding_latent = self.encoding_trunk(
            latents=encoding_latent,
            c=c_emb,
            pos=residue_pe_pos,
        )
        return encoding_latent, res_feat

    def _apply_self_cond(self, latent, sc_coords):
        """Concat the Fourier-embedded self-cond coords onto ``latent`` (B, *, hidden) and
        reproject. Always applied (zeros when there is no estimate yet), so the latent's learned
        transform is the same whether or not an estimate is present."""
        if sc_coords is not None:
            sc_emb = self.coord_embedder(pos=sc_coords)
        else:
            sc_emb = latent.new_zeros(
                *latent.shape[:-1], self.coord_embedder.embed_dim
            )
        return self.sc_concat_proj(torch.cat([latent, sc_emb], dim=-1))

    def _gather_token(self, self_cond_pos, idx_BT):
        """Gather one atom coord per token: self_cond_pos (B,N,3), idx (B,T) -> (B,T,3)."""
        B, N = self_cond_pos.shape[:2]
        idx = idx_BT.long().clamp(0, N - 1)
        return torch.gather(self_cond_pos, 1, idx.unsqueeze(-1).expand(-1, -1, 3))

    def _atom_flow_encoder_forward(
        self, noised_pos, feats, res_feat, c_emb, atom_pe_pos, self_cond_pos=None
    ):
        """Run the atom encoder and return (atom_flow_latent, atom_to_token, flow_latent)."""
        B, N = noised_pos.shape[:2]
        M = res_feat.shape[1]
        atom_to_token = feats["atom_to_token"].float()  # [B, N, M]
        atom_to_token_idx = feats["atom_to_token_map"]
        atom_feat_from_res = torch.bmm(atom_to_token, res_feat)  # [B, N, 37]
        atom_index_from_res = self.index_embedder(
            pos=atom_to_token_idx.unsqueeze(-1).float()
        )
        ref_pos_emb = self.coord_embedder(pos=feats["ref_pos"])
        noised_pos_emb = self.coord_embedder(pos=noised_pos)  # (B, N, PD1)
        atom_input = torch.cat(
            [
                ref_pos_emb,  # (B, N, PD1)
                noised_pos_emb,  # (B, N, PD1)
                atom_feat_from_res,  # (B, N, 37)
                atom_index_from_res,  # (B, N, PD2)
                feats["ref_charge"].unsqueeze(-1),  # (B, N, 1)
                feats["ref_mask"].unsqueeze(-1),  # (B, N, 1)
                feats["resolved_atom_mask"].unsqueeze(-1),  # (B, N, 1)
                feats["is_atomized_atom_level"].unsqueeze(-1),  # (B, N, 1)
                feats["ref_element"],  # (B, N, 128)
                feats["ref_atom_name_chars"].reshape(B, N, 4 * 64),  # (B, N, 256)
            ],
            dim=-1,
        )  # (B, N, PD1*2+PD2+425)
        atom_input = self.atom_input_proj(atom_input)  # (B, N, D)

        atom_flow_latent = self.atom_encoder_down_proj(atom_input)
        atom_c_emb_enc = self.atom_encoder_c_proj(c_emb)

        atom_flow_latent = self.atom_encoder(
            latents=atom_flow_latent,
            c=atom_c_emb_enc,
            pos=atom_pe_pos,
        )
        atom_flow_latent = self.atom_encoder_up_proj(atom_flow_latent)

        # group atom-level latents to token-level latents
        atom_to_token_mean = atom_to_token / (
            atom_to_token.sum(dim=1, keepdim=True) + 1e-6
        )
        flow_latent = torch.bmm(atom_to_token_mean.transpose(1, 2), atom_flow_latent)
        assert flow_latent.shape[1] == M

        if self.use_self_conditioning:
            if self_cond_pos is None:
                sc_token = None
            else:
                sc_token = self._gather_token(
                    self_cond_pos, feats["token_rep_atom_idxs"]
                )
            flow_latent = self._apply_self_cond(flow_latent, sc_token)

        return atom_flow_latent, atom_to_token, flow_latent

    def _residue_flow_forward(self, flow_latent, encoding_latent, c_emb, residue_pe_pos):
        """Run the residue flow trunk and return the flow latent."""
        flow_latent = torch.cat([flow_latent, encoding_latent], dim=-1)
        flow_latent = self.flow_latent_project(flow_latent)

        return self.flow_trunk(
            latents=flow_latent,
            c=c_emb,
            pos=residue_pe_pos,
        )

    def _atom_flow_decoder_forward(
        self, flow_latent, atom_flow_latent, atom_to_token, c_emb, atom_pe_pos
    ):
        """Ungroup token latents, run atom decoder, and return velocity output."""
        # ungroup token-level latents to atom-level latents
        atom_output = torch.bmm(atom_to_token, flow_latent)
        assert atom_output.shape[1] == atom_flow_latent.shape[1]

        # add long-skip connection
        atom_flow_latent = atom_output + atom_flow_latent
        atom_flow_latent = self.atom_decoder_down_proj(atom_flow_latent)

        # atom decoding DiT
        atom_c_emb_dec = self.atom_decoder_c_proj(c_emb)
        atom_flow_latent = self.atom_decoder(
            latents=atom_flow_latent,
            c=atom_c_emb_dec,
            pos=atom_pe_pos,
        )

        # final velocity output module
        return self.velocity_module(atom_flow_latent, c=c_emb)

    def _combine_esm_layers(self, feats):
        """Mix the raw per-layer states of each PLM (``feats["esm_layers"]``, one
        ``(1, T, N_i, D_i)`` tensor per PLM) with ``softmax(esm_combine[i])``, RMS-normalise each
        PLM's mix in fp32 when several PLMs are fused, and concatenate them into
        ``feats["esm_s"]`` of shape ``(1, T, sum D_i)``. Does nothing once the raw states have
        been consumed (later sampler steps).
        """
        layers = feats.pop("esm_layers", None)
        if layers is None:
            return feats

        embeddings = []
        for i, raw in enumerate(layers):
            weights = self.esm_combine[i].softmax(0).to(raw.dtype)  # (N_i,)
            emb = torch.einsum("btnc,n->btc", raw, weights)  # (1, T, D_i)
            if self.protein_lm_is_fused:
                emb = F.rms_norm(emb.float(), (emb.shape[-1],)).to(emb.dtype)
            embeddings.append(emb)
        feats["esm_s"] = torch.cat(embeddings, dim=-1)
        return feats

    def forward(self, noised_pos, t, feats, latent=None, self_cond_pos=None):
        """Velocity for the noised coordinates ``noised_pos`` (1, N, 3) at flow time ``t`` (1,).

        ``latent`` is the encoding-trunk output returned by an earlier call on the same
        ``feats``; it is reused instead of running the encoding trunk again. ``self_cond_pos``
        (1, N, 3) is the previous clean-structure estimate (None on the first step). Also
        returns the encoding-trunk latent and the flow-trunk output (``flow_latent``, read by
        the confidence model).
        """
        self._combine_esm_layers(feats)

        residue_pe_pos = torch.cat(
            [
                feats["residue_index"].unsqueeze(-1).float(),  # (B, M, 1)
                feats["entity_id"].unsqueeze(-1).float(),  # (B, M, 1)
                feats["asym_id"].unsqueeze(-1).float(),  # (B, M, 1)
                feats["sym_id"].unsqueeze(-1).float(),  # (B, M, 1)
            ],
            dim=-1,
        )  # (B, M, 4)

        c_emb = self.time_embedder(t)  # (B, D)
        if self.use_length_condition:
            length = feats["max_num_tokens"].float().unsqueeze(-1)
            c_emb = c_emb + self.length_embedder(torch.log(length))

        if latent is None:
            latent, res_feat = self._encoder_forward(feats, c_emb, residue_pe_pos)
            feats["_res_feat"] = res_feat  # for the calls that reuse the latent
        else:
            res_feat = feats["_res_feat"]

        # positional encodings for atom tokens
        atom_pe_pos = torch.cat(
            [
                feats["ref_space_uid"].unsqueeze(-1).float(),  # (B, N, 1)
                feats["ref_pos"],  # (B, N, 3)
            ],
            dim=-1,
        )  # (B, N, 4)

        atom_flow_latent, atom_to_token, flow_latent = self._atom_flow_encoder_forward(
            noised_pos, feats, res_feat, c_emb, atom_pe_pos, self_cond_pos=self_cond_pos
        )

        flow_latent = self._residue_flow_forward(
            flow_latent, latent, c_emb, residue_pe_pos
        )

        output = self._atom_flow_decoder_forward(
            flow_latent, atom_flow_latent, atom_to_token, c_emb, atom_pe_pos
        )

        return {
            "predict_velocity": output,
            "latent": latent,
            "flow_latent": flow_latent,
        }
