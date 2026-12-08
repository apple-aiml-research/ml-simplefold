#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""Model-side preprocessing for the MLX denoiser: the PyTorch steps of
``ProteinEmbeddingProcessor`` (coordinate scaling, PLM features, chirality), then conversion of
the features to MLX arrays."""

import mlx.core as mx
import numpy as np

from simplefold2.model.mlx.sampler import center_coords
from simplefold2.processor import ProteinEmbeddingProcessor, aggregate_chirality_to_tokens

# Features read by the MLX denoiser, by the dtype they are converted to: one-hot and charge
# features become float32, indices int32, and flags stay boolean.
_FLOAT_FEATURES = (
    "coords",
    "ref_pos",
    "token_bonds_laplacian",
    "token_chiral_feats",
    "restype",
    "ref_element",
    "ref_atom_name_chars",
    "ref_charge",
)
_INDEX_FEATURES = (
    "atom_to_token_map",
    "token_rep_atom_idxs",
    "residue_index",
    "entity_id",
    "asym_id",
    "sym_id",
    "ref_space_uid",
    "max_num_tokens",
)
_FLAG_FEATURES = (
    "is_protein",
    "is_rna",
    "is_dna",
    "is_ligand",
    "is_atomized",
    "is_atomized_atom_level",
    "ref_mask",
    "resolved_atom_mask",
)


def batch_to_mlx(batch: dict) -> dict:
    """MLX arrays of the features the denoiser reads, with a batch dimension of 1 (``coords``
    and the PLM states already have it)."""
    out = {}
    for keys, dtype in ((_FLOAT_FEATURES, np.float32), (_INDEX_FEATURES, np.int32), (_FLAG_FEATURES, np.bool_)):
        for k in keys:
            if k in batch:
                v = batch[k] if k == "coords" else batch[k].unsqueeze(0)
                out[k] = mx.array(v.detach().cpu().numpy().astype(dtype, copy=False))
    if "esm_layers" in batch:
        out["esm_layers"] = [mx.array(t.detach().float().cpu().numpy()) for t in batch["esm_layers"]]
    return out


def pooling_tables(atom_to_token_map, n_tokens: int) -> dict:
    """The atoms of every token, padded to the largest token: ``_pool_idx`` (T, A) atom indices
    and ``_pool_w`` (T, A) weights ``1 / (count + 1e-6)`` (0 on the padding), the weights of the
    PyTorch mean over each token's atoms."""
    a2t = np.asarray(atom_to_token_map, dtype=np.int64)
    counts = np.bincount(a2t, minlength=n_tokens)
    order = np.argsort(a2t, kind="stable")
    tokens = a2t[order]
    slot = np.arange(len(a2t)) - (np.cumsum(counts) - counts)[tokens]
    idx = np.zeros((n_tokens, max(int(counts.max(initial=0)), 1)), dtype=np.int32)
    w = np.zeros(idx.shape, dtype=np.float32)
    idx[tokens, slot] = order
    w[tokens, slot] = (np.float32(1.0) / (counts.astype(np.float32) + np.float32(1e-6)))[tokens]
    return {"_pool_idx": mx.array(idx), "_pool_w": mx.array(w)}


class MLXProcessor(ProteinEmbeddingProcessor):
    """``ProteinEmbeddingProcessor`` for the MLX denoiser. The PLMs and the chirality features
    run in PyTorch; the dense one-hot ``atom_to_token`` is not built."""

    def preprocess_inference(self, batch, cached_plm=None):
        n_tokens = batch["residue_index"].shape[0]

        batch["coords"] = batch["coords"].float() / self.scale
        batch["ref_pos"] = batch["ref_pos"].float() / self.ref_scale

        self._stash_esm_layers(batch, cached_plm=cached_plm)

        if self.use_chirality:
            batch["token_chiral_feats"] = aggregate_chirality_to_tokens(
                atom_to_token_map=batch["atom_to_token_map"],
                n_tokens=n_tokens,
                is_ligand_per_token=batch["is_ligand"],
                chiral_atom_center_idxs=batch.get("chiral_atom_center_idxs"),
                chiral_atom_is_r=batch.get("chiral_atom_is_r"),
                include_non_ligand=self.chirality_include_non_ligand,
            )

        out = batch_to_mlx(batch)
        out["atom_pad_mask"] = mx.ones(out["coords"].shape[:2], dtype=mx.bool_)
        out.update(pooling_tables(batch["atom_to_token_map"], n_tokens))
        return out

    def postprocess(self, out_dict, batch):
        y_sampled = out_dict["denoised_coords"]
        y_sampled = center_coords(y_sampled, mx.ones(y_sampled.shape[:2], dtype=mx.bool_))
        out_dict["denoised_coords"] = y_sampled * self.scale
        return out_dict
