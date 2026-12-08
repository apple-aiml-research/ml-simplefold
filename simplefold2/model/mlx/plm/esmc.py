#
# For licensing see accompanying LICENSE file.
# Copyright (c) 2026 Apple Inc. Licensed under MIT License.
#

# Ported to MLX from the ESMC network of the esm package, version 3.2.3 (EvolutionaryScale;
# https://pypi.org/project/esm/3.2.3/: esm/models/esmc.py and esm/layers/), distributed under the
# Cambrian Open License Agreement (see ACKNOWLEDGEMENTS). The rotary embedding follows
# esm/layers/rotary.py, Copyright 2022 EleutherAI and the HuggingFace Inc. team, licensed under
# Apache License 2.0. Changes for SimpleFold2: the forward pass re-implemented with MLX operations,
# for inference only (the encoder without the sequence head, no training code), with masks for
# mx.fast.scaled_dot_product_attention.

"""ESMC-6B in MLX: the network of ``esm.models.esmc.ESMC`` (esm 3.2.3, with its parameter names)
and the embedder that runs it in place of the PyTorch model."""

import math
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import torch

from simplefold2.model.plm.dims import PLM_DIMS
from simplefold2.model.plm.esmc import ESMCEmbedder, esmc_shards, remap_esmc_key


def _rotate_half(x):
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate([-x2, x1], axis=-1)


def rotary_tables(dim: int, n_positions: int, base: float = 10000.0):
    """cos and sin (n_positions, 1, dim) of ``esm``'s rotary embedding, computed as ``esm``
    computes them (in PyTorch, fp32), so that the tables are the same."""
    inv_freq = 1 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(n_positions, dtype=torch.float32), inv_freq)
    cos, sin = (torch.cat((f, f), dim=-1)[:, None].numpy() for f in (torch.cos(freqs), torch.sin(freqs)))
    return mx.array(cos), mx.array(sin)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # lists, like the PyTorch nn.Sequential: parameters layernorm_qkv.0.*, layernorm_qkv.1.*
        self.layernorm_qkv = [nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 3, bias=False)]
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_ln = nn.LayerNorm(d_model, bias=False)
        self.k_ln = nn.LayerNorm(d_model, bias=False)

    def __call__(self, x, rotary, mask):
        B, L, D = x.shape
        qkv = self.layernorm_qkv[1](self.layernorm_qkv[0](x))
        q, k, v = mx.split(qkv, 3, axis=-1)
        q, k = self.q_ln(q), self.k_ln(k)
        q, k, v = (t.reshape(B, L, self.n_heads, self.d_head) for t in (q, k, v))
        cos, sin = rotary  # (L, 1, d_head)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3), v.transpose(0, 2, 1, 3),
            scale=self.d_head**-0.5, mask=mask,
        )
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(B, L, D))


class SwiGLU(nn.Module):
    def __call__(self, x):
        x1, x2 = mx.split(x, 2, axis=-1)
        return nn.silu(x1) * x2


class UnifiedTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, residue_scaling_factor: float):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        # a list, like the PyTorch nn.Sequential: parameters ffn.0.*, ffn.1.*, ffn.3.*
        self.ffn = [
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ffn_dim * 2, bias=False),
            SwiGLU(),
            nn.Linear(ffn_dim, d_model, bias=False),
        ]
        self.scaling_factor = residue_scaling_factor

    def __call__(self, x, rotary, mask):
        x = x + self.attn(x, rotary, mask) / self.scaling_factor
        h = x
        for layer in self.ffn:
            h = layer(h)
        return x + h / self.scaling_factor


class TransformerStack(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        ffn_dim = int(((8 / 3 * d_model) + 255) // 256 * 256)  # esm's swiglu_correction_fn
        self.blocks = [
            UnifiedTransformerBlock(d_model, n_heads, ffn_dim, math.sqrt(n_layers / 36)) for _ in range(n_layers)
        ]
        self.norm = nn.LayerNorm(d_model, bias=False)


class ESMC(nn.Module):
    """The ESMC encoder, without the sequence head."""

    def __init__(self, d_model: int, n_heads: int, n_layers: int):
        super().__init__()
        self.embed = nn.Embedding(64, d_model)
        self.transformer = TransformerStack(d_model, n_heads, n_layers)

    def __call__(self, tokens, pad_token_id: int):
        """Tokens (B, S), padded with ``pad_token_id``: the (N_blocks, B, S, D) block outputs and the
        (B, S, D) final normalised output, as ``ESMC.forward`` returns them."""
        tokens = mx.array(np.asarray(tokens))
        seq_id = tokens != pad_token_id
        mask = (seq_id[:, :, None] == seq_id[:, None, :])[:, None]  # as esm: padding attends to padding
        d_head = self.transformer.blocks[0].attn.d_head
        rotary = rotary_tables(d_head, tokens.shape[1])
        x = self.embed(tokens)
        hidden = []
        for block in self.transformer.blocks:
            x = block(x, rotary, mask)
            hidden.append(x)
        return mx.stack(hidden), self.transformer.norm(x)


class MLXESMCEmbedder(ESMCEmbedder):
    """``ESMCEmbedder`` with the ESMC network in MLX: same rows, placement and joined-sequence
    fallback, with the states returned as PyTorch tensors on the CPU."""

    def __init__(self, model, full_seq_mode: bool = True):
        super().__init__(model, full_seq_mode=full_seq_mode)
        from esm.tokenization import get_esmc_model_tokenizers

        self.tokenizer = get_esmc_model_tokenizers()

    def _zero_states(self, n_tokens):
        n_layers = len(self.model.transformer.blocks) + 1  # + the post-final-norm embedding
        return torch.zeros((1, n_tokens, n_layers, self.model.embed.weight.shape[1]))

    def _forward_rows(self, rows):
        from esm.utils.encoding import tokenize_sequence
        from esm.utils.misc import stack_variable_length_tensors

        pad = self.tokenizer.pad_token_id
        ids = stack_variable_length_tensors(
            [tokenize_sequence(x, self.tokenizer, add_special_tokens=True) for x in rows], constant_value=pad
        )
        hidden, final = self.model(ids.numpy(), pad)
        return torch.from_numpy(np.array(hidden)), torch.from_numpy(np.array(final))

    def _forward_joined(self, sequence):
        return self._forward_rows([sequence])


def load_esmc(source=None, revision=None, cache_dir=None) -> ESMC:
    """ESMC-6B in MLX (fp32) with the pinned weights; ``source`` as for
    ``simplefold2.model.plm.esmc.load_esmc`` (a ``.pth`` state dict in ``esm`` naming, a local
    directory with the safetensors shards, or a Hugging Face repo id)."""
    cfg = PLM_DIMS["esmc_6b"]
    model = ESMC(d_model=cfg["esm_s_dim"], n_heads=cfg["n_heads"], n_layers=cfg["n_layers"])
    path = Path(source).expanduser() if source else None
    if path is not None and path.is_file():
        state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        weights = {k: mx.array(v.float().numpy()) for k, v in state.items()}
    else:
        weights = {}
        for shard in esmc_shards(source, revision=revision, cache_dir=cache_dir):
            for k, v in mx.load(str(shard)).items():
                nk = remap_esmc_key(k)
                if nk is not None:
                    weights[nk] = v
    model.load_weights([(k, v) for k, v in weights.items() if not k.startswith("sequence_head.")], strict=True)
    mx.eval(model.parameters())
    return model
