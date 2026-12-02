"""
Lightweight Transformer Encoder-Decoder
Optimized for small-data NMT (subset training)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple, Dict


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.2):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.2):
        super().__init__()
        assert d_model % n_heads == 0

        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B = q.size(0)

        q = self.q(q).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.k(k).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v(v).view(B, -1, self.n_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)

        attn = self.dropout(F.softmax(scores, dim=-1))
        context = torch.matmul(attn, v)

        context = (
            context.transpose(1, 2)
            .contiguous()
            .view(B, -1, self.n_heads * self.d_k)
        )

        return self.o(context)


class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.dropout(self.attn(x, x, x, mask)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model,
        n_heads,
        d_ff,
        dropout,
        ablate_cross_attention: bool = False,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ff = FeedForward(d_model, d_ff, dropout)
        self.ablate_cross_attention = ablate_cross_attention

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attn(x, x, x, tgt_mask)))
        if self.ablate_cross_attention:
            x = self.norm2(x)
        else:
            x = self.norm2(x + self.dropout(self.cross_attn(x, enc, enc, src_mask)))
        x = self.norm3(x + self.dropout(self.ff(x)))
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_encoder_layers: int = 3,
        n_decoder_layers: int = 3,
        d_ff: int = 1024,
        dropout: float = 0.2,
        pad_idx: int = 0,
        use_positional_encoding: bool = True,
        ablate_cross_attention: bool = False,
    ):
        super().__init__()

        self.pad_idx = pad_idx
        self.d_model = d_model
        self.use_positional_encoding = use_positional_encoding

        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        self.src_pe = PositionalEncoding(d_model, dropout=dropout)
        self.tgt_pe = PositionalEncoding(d_model, dropout=dropout)

        self.encoder = nn.ModuleList(
            [
                EncoderLayer(d_model, n_heads, d_ff, dropout)
                for _ in range(n_encoder_layers)
            ]
        )

        self.decoder = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    n_heads,
                    d_ff,
                    dropout,
                    ablate_cross_attention=ablate_cross_attention,
                )
                for _ in range(n_decoder_layers)
            ]
        )

        self.output = nn.Linear(d_model, tgt_vocab_size)
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def make_pad_mask(self, x):
        return (x != self.pad_idx).unsqueeze(1).unsqueeze(2)

    def make_sub_mask(self, size):
        return torch.tril(torch.ones(size, size)).bool()

    def encode(self, src):
        mask = self.make_pad_mask(src)
        x = self.src_embed(src) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            x = self.src_pe(x)
        else:
            x = self.src_pe.dropout(x)
        for layer in self.encoder:
            x = layer(x, mask)
        return x, mask

    def decode(self, tgt, enc, src_mask):
        tgt_mask = self.make_sub_mask(tgt.size(1)).to(tgt.device)
        x = self.tgt_embed(tgt) * math.sqrt(self.d_model)
        if self.use_positional_encoding:
            x = self.tgt_pe(x)
        else:
            x = self.tgt_pe.dropout(x)
        for layer in self.decoder:
            x = layer(x, enc, src_mask, tgt_mask)
        return x

    def forward(self, src, tgt):
        enc, src_mask = self.encode(src)
        dec = self.decode(tgt, enc, src_mask)
        return self.output(dec)

    def generate(self, src, max_len=80, bos=1, eos=2):
        self.eval()
        enc, src_mask = self.encode(src)

        tgt = torch.full((src.size(0), 1), bos, device=src.device)

        for _ in range(max_len):
            dec = self.decode(tgt, enc, src_mask)
            next_tok = self.output(dec[:, -1]).argmax(-1, keepdim=True)
            tgt = torch.cat([tgt, next_tok], dim=1)

            if tgt.size(1) > 5 and (next_tok == eos).all():
                break

        return tgt
