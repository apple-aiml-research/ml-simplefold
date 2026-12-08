#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

import math

import torch
from torch import nn


class HomogenTrunk(nn.Module):
    """Stack of identical blocks, optionally with block-local attention (atom trunks).

    ``mask_n_queries`` / ``mask_n_keys`` enable local attention: each block of
    ``mask_n_queries`` queries attends to a window of ``mask_n_keys`` keys centred on it.
    ``local_attn_impl`` selects the kernel: "flex" (FlexAttention block mask, used by the
    released models) or "sdpa" (an additive (N, N) bias, which needs much more memory).
    ``separate_flex_cache`` makes FlexAttention use its own compiled versions (set by the
    confidence model; see ``layers._flex_attention_separate``).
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
        self.separate_flex_cache = False
        self.blocks = nn.ModuleList([block() for _ in range(depth)])

    @staticmethod
    def create_local_attn_bias(
        n: int,
        n_queries: int,
        n_keys: int,
        inf: float = 1e10,
        device: torch.device = None,
    ) -> torch.Tensor:
        """Create local attention bias based on query window n_queries and kv window n_keys.

        Args:
            n (int): the length of queries
            n_queries (int): window size of queries
            n_keys (int): window size of keys/values
            inf (float, optional): the inf to mask attention. Defaults to 1e10.
            device (torch.device, optional): cuda|cpu|None. Defaults to None.

        Returns:
            torch.Tensor: the diagonal-like global attention bias
        """
        if n_queries is None:
            n_queries = n
        if n_keys is None:
            n_keys = n
        n_trunks = int(math.ceil(n / n_queries))
        padded_n = n_trunks * n_queries
        attn_mask = torch.zeros(padded_n, padded_n, device=device)
        for block_index in range(0, n_trunks):
            i = block_index * n_queries
            j1 = max(0, n_queries * block_index - (n_keys - n_queries) // 2)
            j2 = n_queries * block_index + (n_queries + n_keys) // 2
            attn_mask[i : i + n_queries, j1:j2] = 1.0
        attn_bias = (1 - attn_mask) * -inf
        return attn_bias.to(device=device)[:n, :n]

    def forward(self, latents, **kwargs):
        if self.use_local_mask:
            if self.local_attn_impl == "flex":
                # the attention layer builds a FlexAttention block mask with the same pattern as
                # create_local_attn_bias
                kwargs["flex_local"] = (self.mask_n_queries, self.mask_n_keys, self.separate_flex_cache)
                attn_mask = None
            else:
                attn_mask = self.create_local_attn_bias(
                    n=latents.shape[1],
                    n_queries=self.mask_n_queries,
                    n_keys=self.mask_n_keys,
                    device=latents.device,
                )
        else:
            attn_mask = None

        for block in self.blocks:
            latents = block(latents=latents, attention_mask=attn_mask, **kwargs)
        return latents
