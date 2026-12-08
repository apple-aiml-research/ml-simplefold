#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

import torch.nn as nn

# ESMC was trained with a 2048-token context, so 2046 residues + BOS/EOS is the longest
# in-distribution input (same number ESMFold2 uses).
DEFAULT_MAX_FULL_SEQ_LEN = 2046
# Cap on the padded extent (n_rows * max_row_len) of one ESMC forward.
DEFAULT_MAX_TOTAL_FULL_SEQ_LEN = 4096


class LanguageModelEmbedderBase(nn.Module):
    """Frozen PLM feature extractor.

    ``get_dit_embedding_raw(batch)`` returns the raw per-layer hidden states
    ``(1, T, N, D)`` placed on the structure's tokens. The learned softmax layer-mix lives in
    the architecture, so embedders hold no trainable parameters.
    """

    def __init__(self):
        super().__init__()
        self.model = None
        # Full-sequence mode (ESMC only).
        self.full_seq_mode = False
        self.max_full_seq_len = DEFAULT_MAX_FULL_SEQ_LEN
        self.max_total_full_seq_len = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN

    def set_full_seq_budget(self, max_chain_len, max_total_len) -> None:
        """Set the length budget for full-sequence mode (see ``plan_esmc_full_seq_rows``); only
        ESMC uses it. ``max_total_len <= 0`` or None disables the total cap.
        """
        self.max_full_seq_len = int(max_chain_len)
        total = None if max_total_len is None else int(max_total_len)
        self.max_total_full_seq_len = None if (total is None or total <= 0) else total

    def get_dit_embedding_raw(self, batch: dict):
        raise NotImplementedError
