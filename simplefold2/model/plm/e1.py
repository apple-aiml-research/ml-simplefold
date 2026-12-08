#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""E1-600m embedder (Profluent-E1, ``Profluent-Bio/E1-600m``) with MSA rows as context."""

import contextlib
import logging
import os
import sys
from pathlib import Path

import torch

from simplefold2.model.plm.base import LanguageModelEmbedderBase

log = logging.getLogger(__name__)

E1_600M_REPO = "Profluent-Bio/E1-600m"
# Revision whose weights SimpleFold2 was trained with.
E1_600M_REVISION = "52d959fb87a609d15cf223a485127b29ed5c382a"
# Longest query E1 is run on (tokens of the query sequence alone).
E1_MAX_QUERY_LEN = 8192
# Set to 1 to let E1 download its Triton RMSNorm kernel (kernels-community/triton-layer-norm) from
# the Hugging Face Hub at import.
E1_HUB_KERNEL_ENV = "SIMPLEFOLD2_E1_HUB_KERNEL"


@contextlib.contextmanager
def _hub_kernels_disabled():
    """Make ``kernels.get_kernel`` fail while E1's modeling module is imported, so E1 uses its
    PyTorch RMSNorm instead of downloading and running code from the Hugging Face Hub."""
    try:
        import kernels
    except ImportError:
        yield
        return

    def _deny(*args, **kwargs):
        raise RuntimeError(f"Hub kernels disabled (set {E1_HUB_KERNEL_ENV}=1 to allow)")

    original = kernels.get_kernel
    kernels.get_kernel = _deny
    try:
        yield
    finally:
        kernels.get_kernel = original


def import_e1_modeling():
    """Import ``E1.modeling`` with the Hub RMSNorm kernel off unless explicitly enabled."""
    if "E1.modeling" in sys.modules or os.environ.get(E1_HUB_KERNEL_ENV) == "1":
        import E1.modeling as e1_modeling
    else:
        # E1 logs a warning when the kernel cannot be loaded, which is the intended outcome here.
        e1_log = logging.getLogger("E1.modeling")
        level = e1_log.level
        e1_log.setLevel(logging.ERROR)
        try:
            with _hub_kernels_disabled():
                import E1.modeling as e1_modeling
        finally:
            e1_log.setLevel(level)
    if e1_modeling.layer_norm is not None:
        log.info("E1 uses the Triton RMSNorm kernel from the Hugging Face Hub")
    else:
        log.info(f"E1 uses its PyTorch RMSNorm (set {E1_HUB_KERNEL_ENV}=1 for the Hub Triton kernel)")
    return e1_modeling


class E1MSAEmbedder(LanguageModelEmbedderBase):
    """E1 run on ``msa_context + full_sequence`` per polymer chain.

    Consumes the pre-tokenized ``e1_batch`` / ``e1_chains`` / ``e1_query_mask`` produced by
    ``E1MSATokenize``; tokenizes on the fly from ``full_seqs`` and ``msa_contexts`` when they
    are absent. The hidden states of the query residues are placed on the chain's tokens.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def _get_tokenizer(self):
        if not hasattr(self, "_tokenizer"):
            from simplefold2.data.msa import E1MSATokenize

            self._tokenizer = E1MSATokenize(max_query_seq_len=E1_MAX_QUERY_LEN)
        return self._tokenizer

    def _device_dtype(self):
        param = next(self.model.parameters())
        return param.device, param.dtype

    def _query_states(self, e1_batch, e1_query_mask):
        """Run the frozen E1 encoder on the token batch: per row, the (L_query, N, D) hidden
        states of the query residues."""
        device, _ = self._device_dtype()
        input_kwargs = {k: v.to(device, non_blocking=True) for k, v in e1_batch.items()}

        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=True),
        ):
            outputs = self.model(
                input_ids=input_kwargs["input_ids"],
                within_seq_position_ids=input_kwargs["within_seq_position_ids"],
                global_position_ids=input_kwargs["global_position_ids"],
                sequence_ids=input_kwargs["sequence_ids"],
                past_key_values=None,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=True,
            )

        states = []
        for b in range(len(e1_query_mask)):
            mask = e1_query_mask[b].to(device)
            states.append(
                torch.stack(
                    [
                        outputs.hidden_states[h][b, mask]
                        for h in range(len(outputs.hidden_states))
                    ],
                    dim=-2,
                )
            )
        return states

    def _run_e1_layers(self, batch):
        """Run the frozen E1 encoder and scatter query-residue hidden states onto the tokens.

        Returns ``(emb_BLND, n_tokens, device, dtype)`` with ``emb_BLND`` of shape
        (1, T, N, D), or None in its place when there is nothing to embed.
        """
        device, dtype = self._device_dtype()

        e1_batch = batch.get("e1_batch", {})
        e1_chains = batch.get("e1_chains", [])
        e1_query_mask = batch.get("e1_query_mask", [])

        if not e1_batch or not e1_chains:
            batch = self._get_tokenizer()(batch)
            e1_batch = batch.get("e1_batch", {})
            e1_chains = batch.get("e1_chains", [])
            e1_query_mask = batch.get("e1_query_mask", [])

        n_tokens = batch["residue_index"].size(-1)

        if not e1_batch or not e1_chains:
            return None, n_tokens, device, dtype

        # Query-residue hidden states per chain
        all_embeddings = self._query_states(e1_batch, e1_query_mask)
        h_LND = all_embeddings[-1]

        # Scatter per-chain embeddings onto the tokens
        emb_BLND = torch.zeros(
            (1, n_tokens, h_LND.shape[1], h_LND.size(-1)),
            dtype=h_LND.dtype,
            device=device,
        )

        gather_indices = batch["seq_gather_idxs"]
        scatter_indices = batch["seq_scatter_idxs"]

        for b, cid in enumerate(e1_chains):
            h_LND = all_embeddings[b]
            gather_idx = gather_indices[cid]
            scatter_idx = scatter_indices[cid]

            if len(gather_idx) == 0 or len(scatter_idx) == 0:
                continue
            if (gather_idx.max() >= h_LND.shape[0] or gather_idx.min() < 0
                    or scatter_idx.max() >= emb_BLND.shape[1] or scatter_idx.min() < 0):
                log.warning(f"E1: residue indices of chain {cid} do not match its sequence; skipping the chain")
                continue

            gathered = h_LND[gather_idx, :]
            emb_BLND[0, scatter_idx, :, :] = gathered

        return emb_BLND, n_tokens, device, dtype

    def get_dit_embedding_raw(self, batch):
        """Raw per-layer E1 states (1, T, N, D); zeros when there is nothing to embed."""
        emb_BLND, n_tokens, device, dtype = self._run_e1_layers(batch)
        if emb_BLND is None:
            num_layers = self.model.config.num_hidden_layers + 1
            emb_BLND = torch.zeros(
                1, n_tokens, num_layers, self.model.config.hidden_size,
                device=device, dtype=dtype,
            )
        return emb_BLND


def load_e1(source=None, revision=None, device="cpu", cache_dir=None):
    """Load E1-600m in fp32, frozen.

    ``source`` may be a local model directory or a Hugging Face repo id (default
    ``Profluent-Bio/E1-600m`` at the pinned revision; other repos are used at ``revision``, by
    default their latest).
    """
    E1ForMaskedLM = import_e1_modeling().E1ForMaskedLM

    src = source or E1_600M_REPO
    kwargs = {"torch_dtype": torch.float32}
    if not Path(src).expanduser().exists():
        if src == E1_600M_REPO:
            revision = revision or E1_600M_REVISION
        else:
            log.warning(f"E1 weights from {src}, not {E1_600M_REPO}; features may differ from the published results.")
        if revision is not None:
            kwargs["revision"] = revision
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
    else:
        src = str(Path(src).expanduser())
    model = E1ForMaskedLM.from_pretrained(src, **kwargs)
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model
