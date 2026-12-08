#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

"""ESMC-6B embedder (Chan Zuckerberg Biohub ``biohub/ESMC-6B``, run with the ``esm`` package)."""

import json
import logging
from pathlib import Path

import numpy as np
import torch

from simplefold2.model.plm.base import (
    DEFAULT_MAX_FULL_SEQ_LEN,
    DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    LanguageModelEmbedderBase,
)
from simplefold2.model.plm.dims import PLM_DIMS

log = logging.getLogger(__name__)

ESMC6B_REPO = "biohub/ESMC-6B"
# Revision whose weights SimpleFold2 was trained with. Any change of weights changes the features.
ESMC6B_REVISION = "89c554c46a44d825fbfbe3ce2a6bdc539770bdaa"

# Glycine linker joining the chains of the joined-sequence path.
LINKER_SIZE = 25


def add_linkers(sequence, device="cuda"):
    mask = torch.ones(len(sequence), dtype=torch.bool, device=device)
    for i, char in enumerate(sequence):
        if char == ":":
            mask[i] = False
    sequence = sequence.replace(":", "G")
    return sequence, mask


def plan_esmc_full_seq_rows(
    full_seqs: dict,
    gather_idxs: dict,
    chains: list,
    max_chain_len: int = DEFAULT_MAX_FULL_SEQ_LEN,
    max_total_len: int | None = DEFAULT_MAX_TOTAL_FULL_SEQ_LEN,
    dedup: bool = True,
    extent_ceiling_mult: int = 2,
):
    """Decide what sequence to feed ESMC for each chain, and where each token lands inside it.

    Every protein chain is encoded independently from its full sequence (ESMFold2's Algorithm
    2), as one row of a single padded batch.

    Args:
        full_seqs: chain_id -> full one-letter sequence (from ``ExtractFullSequences``).
        gather_idxs: chain_id -> within-chain residue indices of the chain's tokens,
            element-wise aligned with ``seq_scatter_idxs[chain_id]``. May be unsorted and may
            contain duplicates.
        chains: protein chain ids to encode, in order.
        max_chain_len: residues per row (the allowance, lowered to fit ``max_total_len``).
        max_total_len: cap on ``n_rows * (max_row_len + 2)``; None disables it.
        dedup: give chains with identical sequences a single shared row (a homomer then costs
            one row instead of N, and identical chains get identical features).
        extent_ceiling_mult: if the padded extent still exceeds ``extent_ceiling_mult *
            max_total_len`` (possible only when a row holds more residues than the allowance),
            return an empty plan; the caller then encodes the chains as one joined sequence.

    Returns:
        rows: list of sequence strings, one per batch row.
        placement: chain_id -> (row_index, positions), where ``positions[k]`` is the index inside
            ``rows[row_index]`` of the residue ``gather_idxs[chain_id][k]``.
        Both are empty when there is nothing to encode or the extent is over the ceiling.

    A row is the whole chain when it fits the allowance, else a window of the allowance around
    the requested residues, else (when they span more than the allowance) exactly the requested
    residues. So every requested residue is in the ESMC input, ``rows[b][p[k]] ==
    full_seqs[cid][gather_idxs[cid][k]]`` for every chain and every k, and
    ``n_rows * (max_row_len + 2) <= max_total_len`` unless the requested residues alone exceed it.
    """
    groups = []  # [{seq, members: [cid], union: sorted unique gather idxs}]
    by_key = {}
    for cid in chains:
        seq = full_seqs.get(cid)
        if not isinstance(seq, str) or not seq:
            continue
        g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1)
        if g.size == 0:
            continue
        key = seq if dedup else cid
        grp = by_key.get(key)
        if grp is None:
            grp = {"seq": seq, "members": [cid], "union": np.unique(g)}
            by_key[key] = grp
            groups.append(grp)
        else:
            grp["members"].append(cid)
            grp["union"] = np.union1d(grp["union"], g)

    if not groups:
        return [], {}

    # Per-row length allowance: the per-chain cap, tightened by the total budget.
    allow = int(max_chain_len)
    if max_total_len is not None:
        allow = min(allow, max(1, int(max_total_len) // len(groups) - 2))

    rows = []
    placement = {}
    for b, grp in enumerate(groups):
        seq, union = grp["seq"], grp["union"]
        chain_len = len(seq)
        lo, hi = int(union[0]), int(union[-1])
        span = hi - lo + 1

        if span <= allow:
            # The whole chain, or a window centred on the requested residues (the clamping keeps
            # start <= lo and start + width >= hi + 1).
            width = min(chain_len, max(span, allow))
            start = max(0, min(lo - (width - span) // 2, chain_len - width))
            rows.append(seq[start : start + width])
            for cid in grp["members"]:
                g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1)
                placement[cid] = (b, g - start)
        else:
            # The requested residues span more than the allowance: feed exactly those residues.
            keep = union.tolist()
            rows.append("".join(seq[j] for j in keep))
            rank = {int(j): k for k, j in enumerate(keep)}
            for cid in grp["members"]:
                g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1)
                placement[cid] = (
                    b,
                    np.fromiter(
                        (rank[int(j)] for j in g.tolist()),
                        dtype=np.int64,
                        count=g.size,
                    ),
                )

    # A row longer than `allow` pads every other row to its length.
    if max_total_len is not None and extent_ceiling_mult:
        s_max = max(len(r) for r in rows) + 2
        extent = len(rows) * s_max
        ceiling = int(extent_ceiling_mult) * int(max_total_len)
        if extent > ceiling:
            log.info(
                f"ESMC: {len(rows)} chain rows padded to {s_max} tokens exceed the budget of "
                f"{ceiling} tokens"
            )
            return [], {}

    return rows, placement


class ESMCEmbedder(LanguageModelEmbedderBase):
    """ESMC feature extractor with two input modes.

    * **Full-sequence** (``full_seq_mode=True``): each protein chain's full sequence is encoded
      independently as one row of a padded batch (ESMFold2's Algorithm 2), with identical
      chains sharing a row. Runs under bf16 autocast on CUDA.
    * **Joined sequence**: one forward over ``batch["prot_seq"]``, with the entities joined by
      glycine linkers. Used when the chains do not fit the full-sequence budget.

    Inputs without protein chains get zero features without running ESMC.
    """

    def __init__(self, model, full_seq_mode: bool = True):
        super().__init__()
        self.model = model
        self.full_seq_mode = bool(full_seq_mode)

    def get_dit_embedding_raw(self, batch):
        n_tokens = batch["restype"].shape[0]
        if not torch.as_tensor(batch["is_protein"]).bool().any():
            return self._zero_states(n_tokens)
        if self.full_seq_mode:
            emb = self._get_dit_embedding_raw_full_seq(batch)
            if emb is not None:
                return emb
            log.warning(
                "ESMC: the protein chains do not fit the length budget for encoding each chain on its "
                "own; encoding them as one sequence joined by glycine linkers instead"
            )
        return self._get_dit_embedding_raw_joined(batch)

    def _zero_states(self, n_tokens):
        """Zero states (1, T, N, D), for an input without protein chains."""
        param = next(self.model.parameters())
        n_layers = len(self.model.transformer.blocks) + 1  # + the post-final-norm embedding
        return torch.zeros(
            (1, n_tokens, n_layers, self.model.embed.embedding_dim), dtype=param.dtype, device=param.device
        )

    def _forward_rows(self, rows):
        """Run ESMC on the padded batch of ``rows``: the (N_blocks, B, S, D) block outputs and the
        (B, S, D) final normalised output."""
        device = next(self.model.parameters()).device
        ids = self.model._tokenize(rows)  # (B, S) padded with pad_token_id (private API of esm 3.2.3)

        with (
            torch.no_grad(),
            torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=(device.type == "cuda"),
            ),
        ):
            out = self.model(sequence_tokens=ids)
        return out.hidden_states, out.embeddings

    def _forward_joined(self, sequence):
        """Run ESMC on one sequence through the ``esm`` SDK: (N_blocks, 1, S, D) and (1, S, D)."""
        from esm.sdk.api import ESMProtein, LogitsConfig

        protein = ESMProtein(sequence=sequence)
        prot_enc = self.model.encode(protein)
        logits_output = self.model.logits(
            prot_enc,
            LogitsConfig(
                sequence=True, return_embeddings=True, return_hidden_states=True
            ),
        )
        return logits_output.hidden_states, logits_output.embeddings

    def _get_dit_embedding_raw_joined(self, batch):
        L = batch["restype"].shape[0]

        sequence = batch["prot_seq"].replace(":", ":" * LINKER_SIZE)
        sequence, mask = add_linkers(sequence, "cpu")

        hidden, final = self._forward_joined(sequence)

        # The final normalised embedding is appended as the last layer.
        emb_BTND = torch.cat(
            (
                hidden.permute(1, 2, 0, 3).contiguous(),
                final.unsqueeze(2),
            ),
            dim=-2,
        )  # batch, sequence, layer, channel

        emb_BTND = emb_BTND[:, 1:-1, :, :]

        emb_BTND = emb_BTND[:, mask.to(emb_BTND.device), :, :].detach()
        assert emb_BTND.size(1) == L
        is_prot = batch["is_protein"]
        emb_BTND[:, ~is_prot, :] = 0
        return emb_BTND

    def _full_seq_chains(self, batch, n_tokens):
        """Chains that ESMC should encode, with their validated indices.

        Returns ``(chains, scatter)`` where ``scatter[cid]`` is the int64 token-slot array.
        Nucleic-acid chains are dropped: ``ExtractFullSequences`` puts them in ``full_seqs``
        too, and their one-letter codes are valid amino-acid letters.
        """
        full_seqs = batch.get("full_seqs")
        gather_idxs = batch.get("seq_gather_idxs")
        scatter_idxs = batch.get("seq_scatter_idxs")
        if not full_seqs or not gather_idxs or not scatter_idxs:
            return [], {}

        is_prot = (
            torch.as_tensor(batch["is_protein"]).reshape(-1).bool().cpu().numpy()
        )

        chains, scatter = [], {}
        for cid in full_seqs:
            if cid not in gather_idxs or cid not in scatter_idxs:
                continue
            seq = full_seqs[cid]
            if not isinstance(seq, str) or not seq:
                continue
            g = np.asarray(gather_idxs[cid], dtype=np.int64).reshape(-1)
            s = np.asarray(scatter_idxs[cid], dtype=np.int64).reshape(-1)
            if g.size == 0 or g.size != s.size:
                continue
            if g.min() < 0 or g.max() >= len(seq) or s.min() < 0 or s.max() >= n_tokens:
                log.warning(f"ESMC: residue indices of chain {cid} do not match its sequence; skipping the chain")
                continue
            if not bool(is_prot[s].any()):
                continue  # nucleic-acid (or otherwise non-protein) chain
            chains.append(cid)
            scatter[cid] = s
        return chains, scatter

    def _get_dit_embedding_raw_full_seq(self, batch):
        """Encode each protein chain's full sequence independently and place the per-layer
        states on the chain's tokens. Returns ``(1, T, N, D)``, or None when the chains do not
        fit the budget.

        Chains are independent rows of a single padded forward: ``ESMC.forward`` derives
        ``sequence_id = tokens != pad_token_id``, so real tokens never attend across rows or to
        padding.
        """
        n_tokens = batch["restype"].shape[0]
        chains, scatter = self._full_seq_chains(batch, n_tokens)
        if not chains:
            return None

        rows, placement = plan_esmc_full_seq_rows(
            batch["full_seqs"],
            batch["seq_gather_idxs"],
            chains,
            max_chain_len=self.max_full_seq_len,
            max_total_len=self.max_total_full_seq_len,
            dedup=True,
        )
        if not rows:
            return None

        hidden, final = self._forward_rows(rows)  # (N_blocks, B, S, D), (B, S, D)
        n_layers = hidden.shape[0] + 1  # + the post-final-norm embedding
        emb_BTND = torch.zeros(
            (1, n_tokens, n_layers, hidden.shape[-1]),
            dtype=hidden.dtype,
            device=hidden.device,
        )

        seq_len = hidden.shape[2]
        for cid in chains:
            b, p = placement[cid]
            pos = torch.as_tensor(p, device=hidden.device, dtype=torch.long) + 1
            if pos.numel() == 0:
                continue
            if int(pos.min()) < 1 or int(pos.max()) >= seq_len:
                log.warning(f"ESMC: residue positions of chain {cid} fall outside its row; skipping the chain")
                continue
            s = torch.as_tensor(scatter[cid], device=hidden.device, dtype=torch.long)
            # Index the needed positions before any permute: the raw per-layer states are
            # (N_blocks, B, S, D) and a transposed copy is GBs for a 6B model at S=2048.
            h_LND = hidden[:, b, pos, :].permute(1, 0, 2)  # (n_sel, N_blocks, D)
            e_L1D = final[b, pos, :].unsqueeze(1)  # (n_sel, 1, D)
            emb_BTND[0, s, :, :] = torch.cat((h_LND, e_L1D), dim=1).to(emb_BTND.dtype)

        # Token slots never written (non-protein tokens, skipped chains) stay zero.
        return emb_BTND.detach()


# biohub/ESMC-6B ships TransformerEngine-style fused key names; map them onto the plain
# ``esm.models.esmc.ESMC`` layout (key renames only, the tensors are unchanged).
_ESMC_KEY_REPLACEMENTS = (
    (".attn.layernorm_qkv.layer_norm_weight", ".attn.layernorm_qkv.0.weight"),
    (".attn.layernorm_qkv.layer_norm_bias", ".attn.layernorm_qkv.0.bias"),
    (".attn.layernorm_qkv.weight", ".attn.layernorm_qkv.1.weight"),
    (".ffn.layer_norm_weight", ".ffn.0.weight"),
    (".ffn.layer_norm_bias", ".ffn.0.bias"),
    (".ffn.fc1_weight", ".ffn.1.weight"),
    (".ffn.fc2_weight", ".ffn.3.weight"),
)


def remap_esmc_key(k: str) -> str | None:
    """Map one ``biohub/ESMC-6B`` key to its ``esm.models.esmc.ESMC`` name, or None to drop it."""
    if k.endswith("._extra_state"):  # TransformerEngine fp8 metadata
        return None
    if k.startswith("lm_head."):
        return "sequence_head." + k[len("lm_head.") :]
    if k.startswith("esmc."):
        k = k[len("esmc.") :]
    for old, new in _ESMC_KEY_REPLACEMENTS:
        k = k.replace(old, new)
    return k


def _local_snapshot_revision(local_dir: Path) -> str | None:
    """Commit hash recorded by ``huggingface_hub`` in a ``local_dir`` download, if any (reads
    the download metadata that huggingface_hub keeps under ``.cache``)."""
    meta = local_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        return meta.read_text().splitlines()[0].strip()
    except (OSError, IndexError):
        return None


def esmc_shards(source=None, revision=None, cache_dir=None) -> list[Path]:
    """The safetensors shards of ESMC-6B: in a local directory, or downloaded from a Hugging Face
    repo id (default ``biohub/ESMC-6B`` at the pinned revision; other repos are used at
    ``revision``, by default their latest)."""
    path = Path(source).expanduser() if source else None
    if path is not None and path.is_dir():
        local_dir = path
        found = _local_snapshot_revision(local_dir)
        if found is not None and found != ESMC6B_REVISION:
            log.warning(
                f"ESMC-6B weights in {local_dir} come from revision {found}, not the pinned "
                f"{ESMC6B_REVISION}; features may differ from the published results."
            )
    else:
        if path is not None and source.startswith((".", "/", "~")):
            raise FileNotFoundError(f"ESMC-6B weights not found at {source}")
        from huggingface_hub import snapshot_download

        repo = source or ESMC6B_REPO
        if repo == ESMC6B_REPO:
            revision = revision or ESMC6B_REVISION
        else:
            log.warning(f"ESMC-6B weights from {repo}, not {ESMC6B_REPO}; features may differ from the published results.")
        local_dir = Path(
            snapshot_download(
                repo_id=repo,
                revision=revision,
                allow_patterns=["*.safetensors", "*.json"],
                cache_dir=cache_dir,
            )
        )

    shards = sorted(local_dir.glob("model-*-of-*.safetensors")) or sorted(
        local_dir.glob("*.safetensors")
    )
    if not shards:
        raise FileNotFoundError(f"No safetensors shards found in {local_dir}")
    index = local_dir / "model.safetensors.index.json"
    if index.exists():
        expected = set(json.loads(index.read_text())["weight_map"].values())
        missing = expected - {s.name for s in shards}
        if missing:
            raise FileNotFoundError(f"Incomplete ESMC-6B download in {local_dir}: missing {sorted(missing)}")
    return shards


def load_esmc_state_dict(source=None, revision=None, cache_dir=None) -> dict:
    """ESMC-6B state dict in ``esm`` naming.

    ``source`` may be a ``.pth`` state dict in ``esm`` naming, a local directory with the Hugging
    Face safetensors shards, or a Hugging Face repo id (see ``esmc_shards``).
    """
    path = Path(source).expanduser() if source else None
    if path is not None and path.is_file():
        return torch.load(path, map_location="cpu", mmap=True, weights_only=True)

    from safetensors.torch import load_file

    state_dict = {}
    for shard in esmc_shards(source, revision=revision, cache_dir=cache_dir):
        for k, v in load_file(str(shard)).items():
            nk = remap_esmc_key(k)
            if nk is not None:
                state_dict[nk] = v
    return state_dict


def load_esmc(source=None, revision=None, device="cpu", cache_dir=None, use_flash_attn=None):
    """Build ``esm.models.esmc.ESMC`` (6B) with the pinned weights, in fp32, frozen.

    ``use_flash_attn``: None keeps the ``esm`` default (flash-attn if it is installed).
    """
    from esm.layers.rotary import RotaryEmbedding
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    cfg = PLM_DIMS["esmc_6b"]
    tokenizer = get_esmc_model_tokenizers()
    kwargs = {} if use_flash_attn is None else {"use_flash_attn": bool(use_flash_attn)}
    with torch.device("meta"):
        model = ESMC(
            d_model=cfg["esm_s_dim"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            tokenizer=tokenizer,
            **kwargs,
        )
    state_dict = load_esmc_state_dict(source, revision=revision, cache_dir=cache_dir)
    model.load_state_dict(state_dict, strict=True, assign=True)
    # The rotary inverse frequencies are non-persistent buffers: recompute them (on CPU, in fp32).
    for module in model.modules():
        if isinstance(module, RotaryEmbedding):
            module.reset_parameters()
    model = model.eval().to(device)
    for p in model.parameters():
        p.requires_grad = False
    return model
