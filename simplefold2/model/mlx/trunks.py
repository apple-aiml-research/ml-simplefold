#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""MLX counterpart of ``simplefold2.model.trunks``."""

import mlx.nn as nn

from simplefold2.model.mlx.layers import create_local_attn_bias


class HomogenTrunk(nn.Module):
    """Stack of identical blocks, optionally with block-local attention (atom trunks).

    ``local_attn_impl``: "flex" (the released models) attends over gathered key windows, with
    memory linear in the number of atoms; "sdpa" uses the additive (N, N) bias. Both give the
    attention pattern of ``HomogenTrunk.create_local_attn_bias``.
    """

    def __init__(
        self,
        block,
        depth,
        hidden_size,
        mask_n_queries=None,
        mask_n_keys=None,
        local_attn_impl="sdpa",
    ):
        super().__init__()
        self.depth = depth
        self.mask_n_queries = mask_n_queries
        self.mask_n_keys = mask_n_keys
        self.use_local_mask = mask_n_keys is not None or mask_n_queries is not None
        self.local_attn_impl = str(local_attn_impl or "sdpa").lower()
        self.blocks = [block() for _ in range(depth)]

    def rotation(self, pos):
        """Rotary rotation for positions ``pos``, shared by all blocks (they have the same
        positions and rotary embedding)."""
        rope = self.blocks[0].attn.pos_embedder
        return None if rope is None else rope.rotation(pos)

    def __call__(self, latents, c=None, pos=None, **kwargs):
        if pos is not None and kwargs.get("rope") is None:
            kwargs["rope"] = self.rotation(pos)
        if self.use_local_mask:
            n = latents.shape[1]
            n_queries = n if self.mask_n_queries is None else self.mask_n_queries
            n_keys = n if self.mask_n_keys is None else self.mask_n_keys
            if self.local_attn_impl == "flex":
                kwargs["local_window"] = (n_queries, n_keys)
            else:
                kwargs["attention_mask"] = create_local_attn_bias(n, n_queries, n_keys)

        for block in self.blocks:
            latents = block(latents, c=c, **kwargs)
        return latents
