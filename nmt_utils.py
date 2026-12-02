"""
Inference utilities for the custom Transformer in model.py.

* correct greedy decoding (stops per sentence and discards tokens after EOS --
  model.generate() keeps decoding finished rows and evaluate.py keeps whatever
  follows EOS)
* batched beam search with length normalisation
* checkpoint loading that infers the architecture from the weights, so it also
  works for checkpoints whose saved ``model_config`` does not match the weights
  (train-parent-model.py saves d_model=512/16 heads/9 layers while it trains
  256/4/3)
* translate(): raw English sentences in, detokenised Swahili sentences out
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from hybrid_tokenizer import BOS, EOS, PAD, HybridTokenizer
from model import Transformer


def autocast_dtype(device: torch.device):
    """bfloat16 autocast when the GPU supports it, otherwise None (fp32).

    float16 is deliberately not used: model.py masks attention with -1e9, which
    overflows float16 and raises inside masked_fill.
    """
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return None


# --------------------------------------------------------------------------- #
# checkpoint loading
# --------------------------------------------------------------------------- #
def _state_dict_from(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                return ckpt[key]
    return ckpt


def infer_config(state: Dict[str, torch.Tensor], n_heads: int) -> dict:
    """Recover Transformer kwargs from parameter shapes."""
    def n_layers(prefix):
        ids = {int(m.group(1)) for k in state for m in [re.match(rf"{prefix}\.(\d+)\.", k)] if m}
        return max(ids) + 1 if ids else 0

    src_vocab, d_model = state["src_embed.weight"].shape
    tgt_vocab = state["tgt_embed.weight"].shape[0]
    d_ff = state["encoder.0.ff.net.0.weight"].shape[0]
    return dict(src_vocab_size=src_vocab, tgt_vocab_size=tgt_vocab, d_model=d_model,
                n_heads=n_heads, n_encoder_layers=n_layers("encoder"),
                n_decoder_layers=n_layers("decoder"), d_ff=d_ff, pad_idx=PAD)


def load_model(path: str, device: torch.device, n_heads: Optional[int] = None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = _state_dict_from(ckpt)
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in state.items()}
    if "src_embed.weight" not in state:
        raise ValueError(f"{path} does not look like a model.py Transformer checkpoint; "
                         f"first keys: {list(state)[:8]}")
    saved = ckpt.get("model_config", {}) if isinstance(ckpt, dict) else {}
    heads = n_heads or saved.get("n_heads") or 8
    cfg = infer_config(state, heads)
    d_model = cfg["d_model"]
    if d_model % heads:
        raise ValueError(f"d_model={d_model} not divisible by n_heads={heads}; pass --n-heads")
    for k in ("use_positional_encoding", "ablate_cross_attention"):
        if k in saved:
            cfg[k] = saved[k]
    cfg["dropout"] = 0.0
    model = Transformer(**cfg)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    meta = ckpt if isinstance(ckpt, dict) else {}
    return model, cfg, meta


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #
def _strip(seq: Sequence[int]) -> List[int]:
    out = []
    for t in seq:
        if t == EOS:
            break
        if t not in (PAD, BOS):
            out.append(t)
    return out


@torch.no_grad()
def greedy_decode(model: Transformer, src: torch.Tensor, max_len: int) -> List[List[int]]:
    enc, src_mask = model.encode(src)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(max_len):
        logits = model.output(model.decode(ys, enc, src_mask)[:, -1])
        nxt = logits.argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
        ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return [_strip(r) for r in ys[:, 1:].tolist()]


@torch.no_grad()
def beam_search(model: Transformer, src: torch.Tensor, max_len: int, beam_size: int = 5,
                length_penalty: float = 1.0) -> List[List[int]]:
    """Batched beam search. Score = sum log p / len**length_penalty."""
    B, K = src.size(0), beam_size
    device = src.device
    enc, src_mask = model.encode(src)
    enc = enc.repeat_interleave(K, dim=0)
    src_mask = src_mask.repeat_interleave(K, dim=0)

    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=device)
    scores = torch.full((B, K), float("-inf"), device=device)
    scores[:, 0] = 0.0                       # only one live hypothesis at t=0
    scores = scores.view(-1)
    finished: List[List[tuple]] = [[] for _ in range(B)]
    done = [False] * B

    for step in range(max_len):
        logp = F.log_softmax(model.output(model.decode(seqs, enc, src_mask)[:, -1]).float(), dim=-1)
        V = logp.size(-1)
        cand = (scores.unsqueeze(1) + logp).view(B, K * V)
        top_s, top_i = cand.topk(2 * K, dim=1)
        top_s, top_i = top_s.tolist(), top_i.tolist()

        nb = [[0] * K for _ in range(B)]
        nt = [[PAD] * K for _ in range(B)]
        ns = [[float("-inf")] * K for _ in range(B)]
        rows = None  # lazily copied to CPU only when some hypothesis ends this step
        for b in range(B):
            if done[b]:
                continue
            k = 0
            for s, idx in zip(top_s[b], top_i[b]):
                if s == float("-inf"):
                    break
                beam, tok = divmod(idx, V)
                if tok == EOS:
                    if rows is None:
                        rows = seqs[:, 1:].tolist()
                    hyp = rows[b * K + beam]
                    finished[b].append((s / ((len(hyp) + 1) ** length_penalty), hyp))
                else:
                    nb[b][k], nt[b][k], ns[b][k] = beam, tok, s
                    k += 1
                if k == K:
                    break
            if len(finished[b]) >= K or k == 0:
                done[b] = True
        if all(done):
            break
        base = (torch.arange(B, device=device) * K).unsqueeze(1)
        sel = (base + torch.tensor(nb, device=device)).view(-1)
        seqs = torch.cat([seqs[sel], torch.tensor(nt, device=device).view(-1, 1)], dim=1)
        scores = torch.tensor(ns, device=device).view(-1)

    results = []
    final_scores = scores.view(B, K).tolist()
    for b in range(B):
        pool = list(finished[b])
        if not pool:  # nothing ended with EOS before max_len: fall back to live beams
            for k in range(K):
                if final_scores[b][k] != float("-inf"):
                    hyp = seqs[b * K + k, 1:].tolist()
                    pool.append((final_scores[b][k] / (max(len(hyp), 1) ** length_penalty), hyp))
        best = max(pool, key=lambda x: x[0])[1] if pool else []
        results.append(_strip(best))
    return results


@torch.no_grad()
def translate(model: Transformer, tokenizer: HybridTokenizer, sentences: Sequence[str],
              device: torch.device, batch_size: int = 64, beam_size: int = 1,
              max_src_len: int = 256, max_len_a: float = 1.5, max_len_b: int = 10,
              max_len_cap: int = 300, length_penalty: float = 1.0,
              return_ids: bool = False, progress: bool = False):
    """Translate raw sentences; output is detokenised (marker-free) target text."""
    model.eval()
    encoded = [[BOS] + tokenizer.src.encode(s)[: max_src_len - 2] + [EOS] for s in sentences]
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]), reverse=True)
    out_ids: List[Optional[List[int]]] = [None] * len(encoded)
    batches = range(0, len(order), batch_size)
    if progress:
        from tqdm import tqdm
        batches = tqdm(batches, desc="translate", leave=False)
    amp_dtype = autocast_dtype(device)
    for start in batches:
        idx = order[start:start + batch_size]
        L = max(len(encoded[i]) for i in idx)
        src = torch.full((len(idx), L), PAD, dtype=torch.long)
        for r, i in enumerate(idx):
            src[r, : len(encoded[i])] = torch.tensor(encoded[i])
        src = src.to(device)
        max_len = min(max_len_cap, int(max_len_a * L + max_len_b))
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                            enabled=amp_dtype is not None):
            if beam_size > 1:
                hyps = beam_search(model, src, max_len, beam_size, length_penalty)
            else:
                hyps = greedy_decode(model, src, max_len)
        for i, h in zip(idx, hyps):
            out_ids[i] = h
    texts = [tokenizer.tgt.decode(ids) for ids in out_ids]
    return (texts, out_ids) if return_ids else texts
