#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Ported to MLX from Profluent-E1 (https://github.com/Profluent-AI/E1, commit 219c7c7a:
# E1/modeling.py, E1/model/attention.py and E1/model/ffn.py), Copyright 2025 Profluent Bio Inc.,
# licensed under the Profluent-E1 Clickthrough License Agreement (see ACKNOWLEDGEMENTS). Changes
# for SimpleFold2: the forward pass re-implemented with MLX operations, for inference only
# (E1ForMaskedLM without the masked-LM head, no key-value cache or training code), with the
# within-sequence and block-causal attention masks built as boolean masks for
# mx.fast.scaled_dot_product_attention.

"""E1-600m in MLX: the network of Profluent-E1 (``E1.modeling.E1Model``, with its parameter
names) and the embedder that runs it in place of the PyTorch model."""

import logging
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from simplefold2.model.plm.e1 import E1_600M_REPO, E1_600M_REVISION, E1MSAEmbedder

log = logging.getLogger(__name__)


def _rotate_half(x):
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate([-x2, x1], axis=-1)


def rotary_tables(dim: int, base: float, n_positions: int):
    """cos and sin (n_positions, dim) of E1's rotary embedding, computed as E1 computes them (in
    PyTorch, fp32), so that the tables are the same."""
    inv_freq = base ** -(torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    angles = torch.outer(torch.arange(n_positions, dtype=torch.float32), inv_freq)
    angles = torch.cat((angles, angles), dim=1)
    return mx.array(angles.cos().numpy()), mx.array(angles.sin().numpy())


class Attention(nn.Module):
    """Within-sequence attention, or global attention on every ``global_attention_every_n_layers``-th
    layer; q, k and v are clipped to ``clip_qkv`` before the rotary embedding."""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.hidden_size // self.num_heads
        self.clip_qkv = config.clip_qkv
        every = config.global_attention_every_n_layers
        self.is_global = every > 0 and (layer_idx + 1) % every == 0
        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)

    def __call__(self, x, rotary, mask):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim)
        if self.clip_qkv is not None:
            q, k, v = (mx.clip(t, -self.clip_qkv, self.clip_qkv) for t in (q, k, v))
        cos, sin = rotary  # (B, L, 1, head_dim)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
            scale=self.head_dim**-0.5, mask=mask,
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class NormAttentionNorm(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x, rotary, mask):
        x = x + self.self_attn(self.input_layernorm(x), rotary, mask)
        return self.post_attention_layernorm(x), x


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_act != "silu":
            raise ValueError(f"Unsupported E1 activation {config.hidden_act!r}")
        self.w1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        if config.gated_mlp:
            self.w3 = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)

    def __call__(self, x):
        h = nn.silu(self.w1(x))
        if "w3" in self:
            h = h * self.w3(x)
        return self.w2(h)


class FFN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.mlp = MLP(config)

    def __call__(self, x):
        return self.mlp(x)


class DecoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.norm_attn_norm = NormAttentionNorm(config, layer_idx)
        self.ffn = FFN(config)

    def __call__(self, x, rotary, mask):
        x, residual = self.norm_attn_norm(x, rotary, mask)
        return residual + self.ffn(x)


class E1Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embed_seq_id = nn.Embedding(config.max_num_sequences, config.hidden_size)
        self.layers = [DecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def _rotary(self, position_ids, base):
        """cos and sin at ``position_ids`` (B, L): (B, L, 1, head_dim) each. Padding (-1) takes
        position 0; padded tokens are never attended to."""
        head_dim = self.config.hidden_size // self.config.num_attention_heads
        positions = np.maximum(np.asarray(position_ids), 0)
        cos, sin = rotary_tables(head_dim, base, int(positions.max()) + 1)
        positions = mx.array(positions)
        return mx.take(cos, positions, axis=0)[:, :, None], mx.take(sin, positions, axis=0)[:, :, None]

    def __call__(self, input_ids, within_seq_position_ids, global_position_ids, sequence_ids, gather=None):
        """The hidden states of ``E1Model`` with ``output_hidden_states=True``: the input of every
        layer and the final normalised output (num_hidden_layers + 1 arrays of shape (B, L, D)),
        or with ``gather`` (B, G) only at those positions, (B, G, D).

        Inputs are NumPy or MLX arrays of shape (B, L) laid out as ``E1BatchPreparer`` makes them
        (sequence and position ids -1 on padding).
        """
        sequence_ids = mx.array(np.asarray(sequence_ids))
        x = self.embed_tokens(mx.array(np.asarray(input_ids))) + self.embed_seq_id(mx.maximum(sequence_ids, 0))
        B, L = sequence_ids.shape

        # Within-sequence layers attend inside each sequence, global layers to the same and the
        # earlier sequences of the row; padded tokens only attend to themselves, so that no row is
        # empty (E1 drops them, their states are never used).
        valid = sequence_ids >= 0
        pairs = valid[:, :, None] & valid[:, None, :]
        pad_self = mx.eye(L, dtype=mx.bool_)[None] & ~valid[:, :, None]
        same = sequence_ids[:, :, None] == sequence_ids[:, None, :]
        earlier = sequence_ids[:, :, None] >= sequence_ids[:, None, :]
        within_mask = ((same & pairs) | pad_self)[:, None]
        global_mask = ((earlier & pairs) | pad_self)[:, None]
        within_rotary = self._rotary(within_seq_position_ids, self.config.rope_theta_within_seq)
        global_rotary = self._rotary(global_position_ids, self.config.rope_theta_global)

        if gather is not None:
            gather = mx.broadcast_to(mx.array(np.asarray(gather))[..., None], (B, gather.shape[1], x.shape[-1]))

        def keep(h):
            return h if gather is None else mx.take_along_axis(h, gather, axis=1)

        states = []
        for layer in self.layers:
            states.append(keep(x))
            if layer.norm_attn_norm.self_attn.is_global:
                x = layer(x, global_rotary, global_mask)
            else:
                x = layer(x, within_rotary, within_mask)
        states.append(keep(self.norm(x)))
        return states


class E1(nn.Module):
    """``E1ForMaskedLM`` without the masked-LM head: the parameters are under ``model.``."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = E1Model(config)

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)


class MLXE1MSAEmbedder(E1MSAEmbedder):
    """``E1MSAEmbedder`` with the E1 network in MLX: same tokenization and placement of the query
    residues' states on the tokens, returned as PyTorch tensors on the CPU."""

    def _device_dtype(self):
        return torch.device("cpu"), torch.float32

    def _query_states(self, e1_batch, e1_query_mask):
        positions = [np.flatnonzero(m.numpy()) for m in e1_query_mask]
        gather = np.zeros((len(positions), max(len(p) for p in positions)), dtype=np.int32)
        for b, p in enumerate(positions):
            gather[b, : len(p)] = p
        batch = {k: v.numpy() for k, v in e1_batch.items()}
        states = self.model(
            batch["input_ids"], batch["within_seq_position_ids"], batch["global_position_ids"],
            batch["sequence_ids"], gather=gather,
        )
        states = np.array(mx.stack(states, axis=2))  # (B, G, N, D)
        return [torch.from_numpy(states[b, : len(p)]) for b, p in enumerate(positions)]


def load_e1(source=None, revision=None, cache_dir=None) -> E1:
    """E1-600m in MLX (fp32), from a local model directory or a Hugging Face repo id (default
    ``Profluent-Bio/E1-600m`` at the pinned revision; other repos are used at ``revision``)."""
    from E1.config import E1Config

    src = source or E1_600M_REPO
    if Path(src).expanduser().exists():
        path = Path(src).expanduser()
    else:
        from huggingface_hub import snapshot_download

        if src == E1_600M_REPO:
            revision = revision or E1_600M_REVISION
        else:
            log.warning(f"E1 weights from {src}, not {E1_600M_REPO}; features may differ from the published results.")
        path = Path(snapshot_download(repo_id=src, revision=revision, allow_patterns=["*.safetensors", "*.json"],
                                      cache_dir=cache_dir))
    model = E1(E1Config.from_pretrained(str(path)))
    weights = mx.load(str(path / "model.safetensors"))
    model.load_weights(
        [(k, v.astype(mx.float32)) for k, v in weights.items() if not k.startswith("mlm_head.")], strict=True
    )
    mx.eval(model.parameters())
    return model
