#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

from torch import nn

from simplefold2.model.plm.base import LanguageModelEmbedderBase


class FusedEmbedder(LanguageModelEmbedderBase):
    """Run several embedders and hand their raw per-layer states to the architecture.

    Stashes ``batch["esm_layers"]`` (one ``(1, T, N_i, D_i)`` tensor per sub-model, in
    fused-spec order); the architecture mixes, RMS-norms and concatenates them.
    """

    def __init__(self, embedders: list[LanguageModelEmbedderBase]):
        super().__init__()
        self.embedders = nn.ModuleList(embedders)

    def set_full_seq_budget(self, max_chain_len, max_total_len) -> None:
        super().set_full_seq_budget(max_chain_len, max_total_len)
        for embedder in self.embedders:
            embedder.set_full_seq_budget(max_chain_len, max_total_len)

    def get_dit_embedding_raw(self, batch: dict, cached: dict | None = None):
        """Collect per-sub-model layer states and stash them in ``batch``.

        ``cached`` maps a sub-model index to a precomputed raw tensor: ESMC's, which is computed
        once per input, and with ``--offload-plm`` also E1's, computed for each sample before the
        denoiser is moved to the GPU.
        """
        layers = []
        for i, embedder in enumerate(self.embedders):
            if cached is not None and i in cached:
                emb = cached[i]
            else:
                # Each embedder may write scratch keys, so give it a shallow copy.
                emb = embedder.get_dit_embedding_raw(dict(batch))  # (1, T, N_i, D_i)
            layers.append(emb)

        batch["esm_layers"] = layers
        return layers
