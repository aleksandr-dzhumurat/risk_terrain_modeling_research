"""H3 transformer with state-dict compatibility with the Phase 1 reference.

Architecture adapted from the MIT-licensed road_graph_anomalies_detection reference.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import DT_BUCKETS, MAX_SEQ_LEN, PAD


class STEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model, n_dt_buckets):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.dt = nn.Embedding(n_dt_buckets, d_model)
        self.min_of_day = nn.Embedding(1440, d_model)
        self.day_of_week = nn.Embedding(7, d_model)

    def forward(self, tok, dt, mod, dow):
        return self.tok(tok) + self.dt(dt) + self.min_of_day(mod) + self.day_of_week(dow)


class TimeAwareBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_mult=4, dropout=0.1):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)
        self._attn_drop = dropout

    def forward(self, x, is_causal=False, allowed=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(
            batch, length, 3, self.n_heads, self.d_head
        ).permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, attn_mask=allowed,
            dropout_p=self._attn_drop if self.training else 0.0,
        )
        x = x + self.drop(self.proj(attention.transpose(1, 2).reshape(batch, length, width)))
        return x + self.drop(self.ffn(self.ln2(x)))


class TrajectoryBackbone(nn.Module):
    def __init__(self, vocab_size, d_model=768, n_layers=12, n_heads=12, n_dt_buckets=DT_BUCKETS,
                 max_seq_len=MAX_SEQ_LEN, dropout=0.1):
        super().__init__()
        self.embed = STEmbedding(vocab_size, d_model, n_dt_buckets)
        self.pos = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(TimeAwareBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.mtm_head = nn.Linear(d_model, vocab_size)
        self.ar_head = nn.Linear(d_model, vocab_size)
        self.ar_head.weight = self.mtm_head.weight

    def trunk(self, tok, dt, mod, dow, is_causal=False):
        positions = torch.arange(tok.size(1), device=tok.device)
        x = self.embed(tok, dt, mod, dow) + self.pos(positions)
        # With right padding, causal attention cannot see padding at live positions.
        allowed = None if is_causal else (tok != PAD)[:, None, None, :]
        for block in self.blocks:
            x = block(x, is_causal, allowed)
        return self.ln_f(x)


def collate(rows):
    fields = {"tok": "h3_tokens", "dt": "dt_buckets", "mod": "min_of_day", "dow": "day_of_week"}
    if "seg_ids" in rows[0]:
        fields["seg_ids"] = "seg_ids"
    lengths = [len(row["h3_tokens"]) for row in rows]
    if min(lengths) < 2 or max(lengths) > MAX_SEQ_LEN:
        raise ValueError("Unexpected Gold sequence length")
    if any(len(row[field]) != length for row, length in zip(rows, lengths) for field in fields.values()):
        raise ValueError("Gold token and feature lengths disagree")
    batch_length = max(lengths)
    return {key: torch.tensor([row[field] + [0] * (batch_length - length)
                               for row, length in zip(rows, lengths)], dtype=torch.long)
            for key, field in fields.items()}


def lr_schedule(step, warmup, total, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + math.cos(math.pi * progress))
