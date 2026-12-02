#!/usr/bin/env python
"""
Fine-tuning (SFT), reward-based fine-tuning (RL) and translation for NLLB-200 /
AfriNLLB English->Swahili, with the Swahili target tokenised either by NLLB's
own SentencePiece model ("bpe") or by the morphology-aware extended vocabulary
("morph", see nllb_morph_vocab.py).

Subcommands
-----------
sft        supervised fine-tuning from an off-the-shelf model.
           morph: new embedding rows start at the (norm-matched) mean of the subwords
           they replace; a warm-up phase first trains ONLY the new rows (input and,
           if untied, output embeddings) at a higher LR; during full fine-tuning,
           target positions holding a new morph token get loss weight
           --new-token-weight.  Adoption is logged two ways: the share of generated
           tokens that are new (vs. the references) and, teacher-forced on dev, how
           often the gold new token is the top-1 prediction.
           Model selection: by default only trained checkpoints are eligible
           (--no-select-init), so FT-* is always a fine-tuned model.
rl         reward-based fine-tuning from an SFT checkpoint with one of the methods in
           rl_methods.py (--method mrt | scst | rloo | grpo | drgrpo | dapo | dpo | cpo |
           mbr | raft, with optional key=value overrides) and a reward from rewards.py
           (--reward chrf | bleu | labse | comet | kiwi, or a weighted mix).
           Memory: the shared 256k-row embedding matrix is frozen by default, the
           gradient is computed one source at a time in chunks of --seq-chunk
           sequences, candidate length is capped relative to the reference, and an
           out-of-memory source is skipped instead of crashing the run.
translate  beam-search decoding of text files with any system (HF id or checkpoint dir);
           for "morph" systems also writes <output>.tokstats.json with the share of
           generated tokens that are new morph tokens.

Diagnostics written by sft/rl to done.json: dev chrF++ at step 0 and every evaluation,
the best step, whether the best checkpoint beat the starting model, and (morph) the
new-token shares and teacher-forced adoption statistics.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # before torch is imported

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

BASE_MODELS = {
    "nllb-600M": "facebook/nllb-200-distilled-600M",
    "afrinllb-548M": "AfriNLP/AfriNLLB-12enc-8dec-iterative-548m-ft",   # paper's main pruned model
    "afrinllb-600M-kd": "AfriNLP/AfriNLLB-12enc-12dec-full-ft-kd",      # unpruned, fine-tuned + distilled
}
SRC_LANG, TGT_LANG = "eng_Latn", "swh_Latn"
SYSTEM_FILE = "system.json"


# --------------------------------------------------------------------------- #
# loading / saving
# --------------------------------------------------------------------------- #
def resolve(name: str) -> str:
    return BASE_MODELS.get(name, name)


def load_tokenizer(base: str):
    """Tokenizer of ``base``; AfriNLLB shares NLLB-200's, used as a fallback if a repo lacks one."""
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(base, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    except Exception as e:  # noqa: BLE001
        print(f"[tokenizer] {base}: {type(e).__name__}; using the NLLB-200 tokenizer instead")
        return AutoTokenizer.from_pretrained(BASE_MODELS["nllb-600M"], src_lang=SRC_LANG, tgt_lang=TGT_LANG)


def read_lines(p) -> List[str]:
    lines = Path(p).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _from_pretrained(path: str, dtype):
    from transformers import AutoModelForSeq2SeqLM
    try:  # transformers >= 4.56 renamed torch_dtype -> dtype
        return AutoModelForSeq2SeqLM.from_pretrained(path, dtype=dtype)
    except TypeError:
        return AutoModelForSeq2SeqLM.from_pretrained(path, torch_dtype=dtype)


def load_system(system: str, variant: Optional[str] = None, assets_dir: Optional[str] = None,
                dtype=None, device=None, morph_init: str = "mean-norm"):
    """Return (model, tokenizer, codec, meta).

    ``system`` is a checkpoint dir written by this script, or a base model name / HF id
    (then ``variant`` decides the target codec; "morph" extends the vocabulary).
    """
    import torch
    from nllb_morph_vocab import MorphTargetCodec, NativeTargetCodec, extend_model, load_assets

    dtype = dtype or torch.float32
    path = Path(system)
    if path.is_dir() and (path / SYSTEM_FILE).exists():
        meta = json.loads((path / SYSTEM_FILE).read_text())
        tok = load_tokenizer(meta["base_model"])
        model = _from_pretrained(str(path), dtype)
        codec = MorphTargetCodec.load(path, tok) if meta["variant"] == "morph" else NativeTargetCodec(tok)
    else:
        base = resolve(system)
        meta = {"base_model": base, "variant": variant or "bpe"}
        tok = load_tokenizer(base)
        model = _from_pretrained(base, dtype)
        if meta["variant"] == "morph":
            if not assets_dir:
                raise ValueError("variant 'morph' needs --assets-dir (built by nllb_experiments.py prepare)")
            seg, new = load_assets(assets_dir)
            base_id = extend_model(model, tok, new, init=morph_init)
            from nllb_morph_vocab import assets_mode
            codec = MorphTargetCodec(tok, seg, new, base_id, assets_mode(assets_dir))
            meta["new_pieces"] = len(new)
            meta["morph_mode"] = codec.mode
            meta["morph_init"] = morph_init
        else:
            codec = NativeTargetCodec(tok)
    if device is not None:
        model.to(device)
    return model, tok, codec, meta


def save_system(model, codec, meta: dict, out_dir: Path, extra: Optional[dict] = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir), safe_serialization=True)
    if meta["variant"] == "morph":
        codec.save(out_dir, meta["base_model"])
    weights = list(out_dir.glob("model*.safetensors")) + list(out_dir.glob("pytorch_model*.bin"))
    if not weights or sum(w.stat().st_size for w in weights) < 50_000_000:
        raise OSError(f"saving {out_dir} did not produce model weights (is the disk / Google Drive full?)")
    (out_dir / SYSTEM_FILE).write_text(json.dumps({**meta, **(extra or {})}, indent=2))
    try:
        os.sync()  # flush to the (Drive) filesystem before anything else depends on the files
    except AttributeError:
        pass


def amp_dtype():
    import torch
    return torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else None


# --------------------------------------------------------------------------- #
# morph token-usage statistics
# --------------------------------------------------------------------------- #
def count_new_tokens(codec, rows: Sequence[Sequence[int]]) -> Dict[str, int]:
    """Content tokens and how many of them are new morph tokens (ids >= codec.base_id)."""
    if getattr(codec, "kind", "bpe") != "morph":
        return {"tokens": 0, "new": 0}
    special = codec.special_ids
    tokens = new = 0
    for row in rows:
        for i in row:
            if i in special:
                continue
            tokens += 1
            new += i >= codec.base_id
    return {"tokens": tokens, "new": new}


def share(c: Dict[str, int]) -> Optional[float]:
    return round(c["new"] / c["tokens"], 4) if c.get("tokens") else None


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #
def translate(model, tok, codec, sentences: Sequence[str], beam: int = 5, batch_size: int = 32,
              max_new_tokens: int = 256, max_src_len: int = 256, progress: bool = False,
              stats: Optional[Dict[str, int]] = None) -> List[str]:
    import torch

    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    tok.src_lang = SRC_LANG
    forced = tok.convert_tokens_to_ids(TGT_LANG)
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]), reverse=True)
    out: List[str] = [""] * len(sentences)
    batches = range(0, len(order), batch_size)
    if progress:
        from tqdm import tqdm
        batches = tqdm(batches, desc="translate", leave=False)
    dt = amp_dtype()
    with torch.no_grad():
        for start in batches:
            idx = order[start:start + batch_size]
            enc = tok([sentences[i] for i in idx], return_tensors="pt", padding=True, truncation=True,
                      max_length=max_src_len).to(device)
            with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
                gen = model.generate(**enc, forced_bos_token_id=forced, num_beams=beam, do_sample=False,
                                     max_new_tokens=max_new_tokens)
            rows = gen.tolist()
            if stats is not None:
                c = count_new_tokens(codec, rows)
                stats["tokens"] = stats.get("tokens", 0) + c["tokens"]
                stats["new"] = stats.get("new", 0) + c["new"]
            for i, row in zip(idx, rows):
                out[i] = codec.decode(row)
    if was_training:
        model.train()
    return out


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def encode_pairs(tok, codec, src: Sequence[str], tgt: Sequence[str], max_len: int):
    """Source ids ([eng_Latn] x </s>) and labels ([swh_Latn] y </s>); over-long pairs dropped."""
    tok.src_lang = SRC_LANG
    src_ids = tok(list(src), add_special_tokens=True).input_ids
    tgt_ids = codec.encode_batch(tgt)
    lang, eos = tok.convert_tokens_to_ids(TGT_LANG), tok.eos_token_id
    pairs, dropped = [], 0
    for s, t, raw in zip(src_ids, tgt_ids, tgt):
        if not t or len(s) > max_len or len(t) + 2 > max_len:
            dropped += 1
            continue
        pairs.append((s, [lang] + t + [eos], raw))  # raw reference kept for RL rewards
    return pairs, dropped


def codec_fingerprint(codec, train_dir: Path, n: int = 2000) -> str:
    """Identifies the exact target tokenisation: hash of the ids it gives a fixed probe of training
    sentences (for morph: depends on the Morfessor model and the added pieces, which differ between
    runs folders because each `prepare` trains its own Morfessor model)."""
    import hashlib
    probe = read_lines(train_dir / "train.sw")[:n]
    h = hashlib.md5(json.dumps(codec.encode_batch(probe)).encode())
    h.update(str(getattr(codec, "base_id", "")).encode())
    h.update(str(len(getattr(codec, "new_pieces", []))).encode())
    return h.hexdigest()[:10]


def cached_pairs(train_dir: Path, tok, codec, meta: dict, max_len: int, max_pairs: Optional[int], seed: int,
                 vocab_size: Optional[int] = None):
    import torch
    key = f"{Path(meta['base_model']).name}_{meta['variant']}_{max_len}_{codec_fingerprint(codec, train_dir)}"
    cache = train_dir / "_cache" / f"{key}.pt"
    if cache.exists():
        pairs = torch.load(cache)
    else:
        t0 = time.time()
        pairs, dropped = encode_pairs(tok, codec, read_lines(train_dir / "train.en"),
                                      read_lines(train_dir / "train.sw"), max_len)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(pairs, cache)
        print(f"[data] encoded {len(pairs):,} pairs ({dropped:,} over {max_len} tokens dropped) "
              f"in {time.time() - t0:.0f}s -> {cache}")
    if vocab_size is not None:  # an id outside the embedding matrix = a cache built for another vocabulary
        top = max(max(t) for _, t, _ in pairs)
        if top >= vocab_size:
            raise ValueError(f"cached target ids reach {top} but the model has {vocab_size} rows: delete "
                             f"{cache} (it was built for a different morph vocabulary)")
    if max_pairs and len(pairs) > max_pairs:
        pairs = random.Random(1000 + seed).sample(pairs, max_pairs)
    return pairs


def make_batches(pairs, batch_size: int, seed: int, epoch: int):
    rng = random.Random(seed * 1000 + epoch)
    idx = list(range(len(pairs)))
    rng.shuffle(idx)
    pool = batch_size * 50
    batches = []
    for p in range(0, len(idx), pool):
        chunk = sorted(idx[p:p + pool], key=lambda i: len(pairs[i][1]))
        batches += [chunk[b:b + batch_size] for b in range(0, len(chunk), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(pairs, idx, pad_id: int, device):
    import torch
    src = [pairs[i][0] for i in idx]
    lab = [pairs[i][1] for i in idx]
    S, T = max(map(len, src)), max(map(len, lab))
    input_ids = torch.full((len(idx), S), pad_id, dtype=torch.long)
    attn = torch.zeros((len(idx), S), dtype=torch.long)
    labels = torch.full((len(idx), T), -100, dtype=torch.long)
    for r, (s, t) in enumerate(zip(src, lab)):
        input_ids[r, :len(s)] = torch.tensor(s)
        attn[r, :len(s)] = 1
        labels[r, :len(t)] = torch.tensor(t)
    return input_ids.to(device), attn.to(device), labels.to(device)


def decoder_inputs(labels, model, pad_id):
    """Shift labels right with NLLB's decoder start token (</s>)."""
    start = model.config.decoder_start_token_id
    dec = labels.new_full(labels.shape, pad_id)
    dec[:, 1:] = labels[:, :-1].clone()
    dec[:, 0] = start
    dec.masked_fill_(dec == -100, pad_id)
    return dec


def dev_eval(model, tok, codec, src, ref, batch_size=64):
    """Greedy dev chrF++ and (morph) share of generated tokens that are new morph tokens."""
    from sacrebleu.metrics import CHRF
    st: Dict[str, int] = {}
    hyps = translate(model, tok, codec, src, beam=1, batch_size=batch_size, max_new_tokens=200, stats=st)
    return CHRF(word_order=2).corpus_score(hyps, [ref]).score, hyps, share(st)


def make_optimizer(params, lr: float, kind: str, fused: bool):
    import torch
    if kind == "adamw8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=0.0)
        except ImportError:
            print("[optim] bitsandbytes not installed; falling back to AdamW")
    if kind == "adafactor":
        from transformers.optimization import Adafactor
        return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False)
    return torch.optim.AdamW(params, lr=lr, weight_decay=0.0, fused=fused)


# --------------------------------------------------------------------------- #
# SFT
# --------------------------------------------------------------------------- #
def _forward_loss(model, input_ids, attn, labels, pad, dt, device, smoothing: float = 0.0,
                  new_id: Optional[int] = None, new_weight: float = 1.0):
    """Token-level cross-entropy; positions whose gold token is a new morph token
    (id >= new_id) are weighted by ``new_weight`` (normalised by the token count)."""
    import torch
    import torch.nn.functional as F
    with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
        logits = model(input_ids=input_ids, attention_mask=attn,
                       decoder_input_ids=decoder_inputs(labels, model, pad), use_cache=False).logits
    lab = labels.reshape(-1)
    tok_loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), lab, ignore_index=-100,
                               label_smoothing=smoothing, reduction="none")
    valid = (lab != -100).float()
    w = valid
    if new_id is not None and new_weight != 1.0:
        w = valid * torch.where(lab >= new_id, torch.full_like(valid, new_weight), torch.ones_like(valid))
    return (tok_loss * w).sum() / valid.sum().clamp(min=1.0)


def output_embedding_tied(model) -> bool:
    out = model.get_output_embeddings()
    return out is None or out.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()


def morph_teacher_forced(model, codec, dev_pairs, pad, device, batch_size: int = 16) -> Optional[dict]:
    """How well the model predicts new morph tokens when the reference prefix is given.

    tf_new_acc  : share of gold new-token positions where the new token is the top-1 prediction
    tf_new_prob : mean probability given to the gold new token at those positions
    Generation can only start using the new tokens once these are well above 0.
    """
    import torch
    if getattr(codec, "kind", "bpe") != "morph" or not dev_pairs:
        return None
    was_training = model.training
    model.eval()
    hits = tot = 0
    prob = 0.0
    dt = amp_dtype()
    with torch.no_grad():
        for s in range(0, len(dev_pairs), batch_size):
            input_ids, attn, labels = collate(dev_pairs, list(range(s, min(s + batch_size, len(dev_pairs)))),
                                              pad, device)
            mask = labels >= codec.base_id
            if not bool(mask.any()):
                continue
            with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
                logits = model(input_ids=input_ids, attention_mask=attn,
                               decoder_input_ids=decoder_inputs(labels, model, pad), use_cache=False).logits
            lp = torch.log_softmax(logits[mask].float(), dim=-1)
            gold = labels[mask]
            hits += int((lp.argmax(-1) == gold).sum().item())
            prob += float(lp.gather(1, gold[:, None]).exp().sum().item())
            tot += int(mask.sum().item())
            del logits, lp
    if was_training:
        model.train()
    if not tot:
        return None
    return {"tf_new_acc": round(hits / tot, 4), "tf_new_prob": round(prob / tot, 4), "tf_new_positions": tot}


def build_aux_pools(tok, codec, train_dir: Path, tasks: Sequence[str], n: int, seed: int, max_len: int) -> dict:
    """Training examples for the CoGrad auxiliary tasks, in the same (src_ids, label_ids, text) format:
    rev = Swahili -> English, dae = noised Swahili -> clean Swahili (targets tokenised by `codec`)."""
    from cograd import noise_swahili
    en, sw = read_lines(train_dir / "train.en"), read_lines(train_dir / "train.sw")
    rng = random.Random(seed + 4242)
    idx = rng.sample(range(len(en)), min(n, len(en)))
    eos = tok.eos_token_id
    pools = {}

    def src_ids(texts, lang):
        tok.src_lang = lang
        try:
            return tok(list(texts), add_special_tokens=True).input_ids
        finally:
            tok.src_lang = SRC_LANG

    def keep(s_, t_):
        return t_ and len(s_) <= max_len and len(t_) + 2 <= max_len

    if "rev" in tasks:
        src = src_ids([sw[i] for i in idx], TGT_LANG)
        tgt = tok([en[i] for i in idx], add_special_tokens=False).input_ids
        lang = tok.convert_tokens_to_ids(SRC_LANG)
        pools["rev"] = [(s_, [lang] + t_ + [eos], en[i]) for s_, t_, i in zip(src, tgt, idx) if keep(s_, t_)]
    if "dae" in tasks:
        src = src_ids([noise_swahili(sw[i], rng) for i in idx], TGT_LANG)
        tgt = codec.encode_batch([sw[i] for i in idx])
        lang = tok.convert_tokens_to_ids(TGT_LANG)
        pools["dae"] = [(s_, [lang] + t_ + [eos], sw[i]) for s_, t_, i in zip(src, tgt, idx) if keep(s_, t_)]
    return pools


def run_sft(a):
    import torch
    from transformers import get_linear_schedule_with_warmup

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, tok, codec, meta = load_system(a.base, a.variant, a.assets_dir, device=device, morph_init=a.morph_init)
    model.config.use_cache = False
    if a.grad_checkpointing:
        model.gradient_checkpointing_enable()
    pad = tok.pad_token_id
    pairs = cached_pairs(Path(a.train_dir), tok, codec, meta, a.max_len, a.max_train_pairs, a.seed,
                         vocab_size=model.get_input_embeddings().num_embeddings)
    dev_src = read_lines(Path(a.train_dir) / "dev.en")[: a.dev_size]
    dev_ref = read_lines(Path(a.train_dir) / "dev.sw")[: a.dev_size]
    is_morph = meta["variant"] == "morph"
    ref_share = share(count_new_tokens(codec, codec.encode_batch(dev_ref))) if is_morph else None
    tf_pairs = encode_pairs(tok, codec, dev_src[:200], dev_ref[:200], a.max_len)[0] if is_morph else []
    new_id = codec.base_id if is_morph else None
    new_w = a.new_token_weight if is_morph else 1.0
    tied = output_embedding_tied(model)
    dt = amp_dtype()
    fused = device.type == "cuda"
    t0 = time.time()

    def loss_of(idx, pool=None):
        return _forward_loss(model, *collate(pool if pool is not None else pairs, idx, pad, device), pad, dt, device,
                             a.label_smoothing, new_id, new_w)

    # ---------------- CoGrad multi-task setup (cograd.py) ----------------
    tasks = ["mt"]
    if a.cograd_tasks:
        from cograd import cograd_combine, parse_tasks, parse_weights
        tasks = parse_tasks(a.cograd_tasks)
    cg_w = parse_weights(a.cograd_weights, len(tasks)) if len(tasks) > 1 else [1.0]
    if any(w <= 0 for w in cg_w):
        raise ValueError("--cograd-weights must be > 0")
    aux = build_aux_pools(tok, codec, Path(a.train_dir), tasks, a.aux_pairs, a.seed, a.max_len) if len(tasks) > 1 else {}
    aux_order = {k: list(range(len(v))) for k, v in aux.items()}
    aux_cur = {k: len(v) for k, v in aux.items()}
    aux_rng = random.Random(a.seed + 77)
    if aux:
        print(f"[sft] CoGrad multi-task: tasks {tasks} weights {cg_w} gamma {a.cograd_gamma} "
              f"(lambda: {a.cograd_norm}); aux examples " + ", ".join(f"{k}={len(v):,}" for k, v in aux.items()))

    def next_aux(task):
        if aux_cur[task] + a.batch_size > len(aux_order[task]):
            aux_rng.shuffle(aux_order[task])
            aux_cur[task] = 0
        ids = aux_order[task][aux_cur[task]:aux_cur[task] + a.batch_size]
        aux_cur[task] += a.batch_size
        return ids

    init_score, _, sh = dev_eval(model, tok, codec, dev_src, dev_ref)
    tf = morph_teacher_forced(model, codec, tf_pairs, pad, device)
    history = [{"phase": "init", "step": 0, "dev_chrf++": round(init_score, 2), "new_token_share": sh, **(tf or {})}]
    print(f"[sft] {meta['base_model']} variant={meta['variant']} seed={a.seed} pairs={len(pairs):,} lr={a.lr} | "
          f"dev chrF++ before fine-tuning {init_score:.2f}"
          + (f" | new-token share {sh} (references: {ref_share}) | teacher-forced {tf} | init={a.morph_init} "
             f"tied-output={tied} new-token loss weight={new_w}" if is_morph else ""))
    # model selection: by default only trained checkpoints are eligible, so 'FT-*' is always a
    # fine-tuned model (the untouched model is already the off-the-shelf system)
    best, best_step, best_phase = (init_score, 0, "init") if a.select_init else (-1e9, 0, None)
    best_rec = history[0] if a.select_init else {}
    if a.select_init:
        save_system(model, codec, meta, out / "best", {"stage": "sft", "seed": a.seed, "step": 0})

    # ---------------- phase 1 (morph only): train the new embedding rows ----------------
    if is_morph and a.morph_warmup_updates > 0:
        emb = model.get_input_embeddings().weight
        head = None if tied else model.get_output_embeddings().weight
        for p in model.parameters():
            p.requires_grad_(False)
        train_rows = [emb] + ([head] if head is not None else [])
        hooks = []
        for w in train_rows:
            w.requires_grad_(True)
            mask = torch.zeros(w.size(0), 1, device=w.device, dtype=w.dtype)
            mask[codec.base_id:] = 1.0
            hooks.append(w.register_hook(lambda g, m=mask: g * m))   # only new rows receive gradient
        w_opt = torch.optim.AdamW(train_rows, lr=a.morph_warmup_lr, weight_decay=0.0)
        model.train()
        w_batches = make_batches(pairs, a.batch_size, a.seed + 7919, 0)
        upd, run = 0, 0.0
        for b, idx in enumerate(w_batches * (1 + a.morph_warmup_updates * a.grad_accum // max(len(w_batches), 1))):
            loss = loss_of(idx) / a.grad_accum
            loss.backward()
            run += loss.item()
            if (b + 1) % a.grad_accum:
                continue
            torch.nn.utils.clip_grad_norm_(train_rows, 1.0)
            w_opt.step()
            w_opt.zero_grad(set_to_none=True)
            upd += 1
            if upd >= a.morph_warmup_updates:
                break
        for h in hooks:
            h.remove()
        del w_opt
        for p in model.parameters():
            p.requires_grad_(True)
        score, hyps, sh = dev_eval(model, tok, codec, dev_src, dev_ref)
        tf = morph_teacher_forced(model, codec, tf_pairs, pad, device)
        history.append({"phase": "morph-warmup", "step": upd, "train_loss": round(run / max(upd, 1), 4),
                        "dev_chrf++": round(score, 2), "new_token_share": sh, **(tf or {})})
        print(f"[sft] morph warm-up {upd} updates (new rows only, lr {a.morph_warmup_lr}): dev chrF++ {score:.2f} "
              f"| new-token share {sh} (references: {ref_share}) | teacher-forced {tf}")
        if score > best:
            best, best_step, best_phase, best_rec = score, 0, "morph-warmup", history[-1]
            save_system(model, codec, meta, out / "best", {"stage": "sft", "seed": a.seed, "step": 0,
                                                           "phase": "morph-warmup"})
        torch.cuda.empty_cache()

    # ---------------- phase 2: full fine-tuning ----------------
    steps_per_epoch = math.ceil(math.ceil(len(pairs) / a.batch_size) / a.grad_accum)
    total = steps_per_epoch * a.epochs
    if a.max_updates:
        total = min(total, a.max_updates)
    min_updates = int(a.min_updates_frac * total)
    optim = make_optimizer([p for p in model.parameters() if p.requires_grad], a.lr, a.optim, fused)
    sched = get_linear_schedule_with_warmup(optim, min(a.warmup, total // 5 + 1), total)
    bad, step, run_loss, stop, last_eval = 0, 0, 0.0, False, -1
    emb_ptrs = {model.get_input_embeddings().weight.data_ptr()}
    if model.get_output_embeddings() is not None:
        emb_ptrs.add(model.get_output_embeddings().weight.data_ptr())
    body = [p for p in model.parameters() if p.requires_grad and p.data_ptr() not in emb_ptrs]
    emb_params = [p for p in model.parameters() if p.requires_grad and p.data_ptr() in emb_ptrs]
    task_loss = {t: 0.0 for t in tasks[1:]}
    cos_log = {}
    model.train()
    for epoch in range(a.epochs):
        batches = make_batches(pairs, a.batch_size, a.seed, epoch)
        for b, idx in enumerate(batches):
            loss = loss_of(idx) / a.grad_accum
            loss.backward()
            run_loss += loss.item()
            if (b + 1) % a.grad_accum and b + 1 != len(batches):
                continue
            if len(tasks) > 1:  # CoGrad: one gradient per task on the transformer body, then Eq. 10-11
                will_eval = (step + 1) % a.eval_every == 0 or step + 1 == total
                G = [[p.grad.detach().to(torch.bfloat16) if p.grad is not None else None for p in body]]
                for p in body:
                    p.grad = None
                for p in emb_params:  # embeddings: plain weighted sum of task gradients
                    if p.grad is not None:
                        p.grad.mul_(cg_w[0])
                for ti, task in enumerate(tasks[1:], 1):
                    for _ in range(a.grad_accum):
                        l_aux = loss_of(next_aux(task), aux[task]) / a.grad_accum
                        (cg_w[ti] * l_aux).backward()
                        task_loss[task] += l_aux.item()
                    G.append([(p.grad.detach() / cg_w[ti]).to(torch.bfloat16) if p.grad is not None else None
                              for p in body])
                    for p in body:
                        p.grad = None
                if will_eval:  # gradient cosine between mt and each auxiliary task (cf. Fig. 1b)
                    for ti, task in enumerate(tasks[1:], 1):
                        dot = n0 = n1 = 0.0
                        for g0, g1 in zip(G[0], G[ti]):
                            if g0 is not None and g1 is not None:
                                g0f, g1f = g0.float(), g1.float()
                                dot += float((g0f * g1f).sum())
                                n0 += float((g0f * g0f).sum())
                                n1 += float((g1f * g1f).sum())
                        cos_log[f"cos_mt_{task}"] = round(dot / max(math.sqrt(n0 * n1), 1e-30), 4)
                for k, p in enumerate(body):
                    gs = [G[t][k] for t in range(len(tasks))]
                    if all(x is None for x in gs):
                        continue
                    gs = [(x if x is not None else torch.zeros_like(p, dtype=torch.bfloat16)).float() for x in gs]
                    p.grad = cograd_combine(gs, cg_w, a.cograd_gamma, a.cograd_norm).to(p.dtype)
                del G
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % a.eval_every == 0 or step == total:
                score, hyps, sh = dev_eval(model, tok, codec, dev_src, dev_ref)
                tf = morph_teacher_forced(model, codec, tf_pairs, pad, device)
                last_eval = step
                rec = {"phase": "sft", "step": step, "epoch": epoch + 1, "lr": optim.param_groups[0]["lr"],
                       "train_loss": round(run_loss / a.eval_every, 4), "dev_chrf++": round(score, 2),
                       "new_token_share": sh, **(tf or {}), "minutes": round((time.time() - t0) / 60, 1),
                       **{f"loss_{k}": round(v / a.eval_every, 4) for k, v in task_loss.items()}, **cos_log}
                task_loss = {t: 0.0 for t in tasks[1:]}
                history.append(rec)
                run_loss = 0.0
                improved = score > best
                print(f"[sft] step {step}/{total} loss {rec['train_loss']:.3f} "
                      + "".join(f"{k} {v} " for k, v in rec.items() if k.startswith(("loss_", "cos_")))
                      + f"dev chrF++ {score:.2f} "
                      f"(start {init_score:.2f})" + (f" new-tok {sh} tf-acc {tf['tf_new_acc'] if tf else '-'}"
                                                     if is_morph else "")
                      + (" * best" if improved else "") + f" | {hyps[0][:90]!r}")
                if improved:
                    best, bad, best_step, best_phase, best_rec = score, 0, step, "sft", rec
                    save_system(model, codec, meta, out / "best", {"stage": "sft", "seed": a.seed, "step": step})
                else:
                    bad += 1
                    if bad >= a.patience and step >= min_updates:
                        print(f"[sft] early stop at {step}/{total}: no improvement in {bad} evaluations")
                        stop = True
                        break
            if step >= total:
                stop = True
                break
        if stop:
            break
    final = history[-1]["dev_chrf++"] if last_eval == step else round(dev_eval(model, tok, codec, dev_src, dev_ref)[0], 2)
    if a.save_last:
        save_system(model, codec, meta, out / "last", {"stage": "sft-last", "seed": a.seed, "step": step})
    summary = {"best_dev_chrf++": round(best, 2), "init_dev_chrf++": round(init_score, 2),
               "final_dev_chrf++": final, "best_step": best_step, "best_phase": best_phase,
               "best_is_init": best_phase == "init", "beat_init": best > init_score,
               "updates_done": step, "updates_planned": total,
               "ref_new_token_share": ref_share, "best_new_token_share": best_rec.get("new_token_share"),
               "best_tf_new_acc": best_rec.get("tf_new_acc"), "best_tf_new_prob": best_rec.get("tf_new_prob"),
               "tied_output": tied, "cograd": {"tasks": tasks, "weights": cg_w, "gamma": a.cograd_gamma,
                                               "norm": a.cograd_norm} if len(tasks) > 1 else None,
               "history": history, "args": vars(a)}
    (out / "done.json").write_text(json.dumps(summary, indent=2))
    msg = (f"[sft] done: best dev chrF++ {best:.2f} at {best_phase} step {best_step} "
           f"(start {init_score:.2f}, final {final:.2f})")
    if not summary["beat_init"]:
        msg += "  NOTE: the selected fine-tuned checkpoint is below the starting model on dev"
    if is_morph:
        msg += f" | new-token share at best {summary['best_new_token_share']} (references {ref_share})"
        if ref_share and (summary["best_new_token_share"] or 0) < 0.2 * ref_share:
            msg += "  WARNING: the new morph tokens are barely generated; the morph vocabulary is not being tested"
    print(msg)


# --------------------------------------------------------------------------- #
# RL: reward-based fine-tuning (method library in rl_methods.py)
# --------------------------------------------------------------------------- #
def _truncate(row: List[int], eos: int, pad: int) -> List[int]:
    """Generated row -> [lang, y..., </s>] (drop the decoder start token and padding)."""
    body = row[1:]
    if eos in body[1:]:
        body = body[: body.index(eos, 1) + 1]
    else:
        while body and body[-1] == pad:
            body.pop()
    return body


def _pad_rows(rows: Sequence[Sequence[int]], device):
    import torch
    T = max(map(len, rows))
    t = torch.full((len(rows), T), -100, dtype=torch.long)
    for r, body in enumerate(rows):
        t[r, :len(body)] = torch.tensor(list(body))
    return t.to(device)


def seq_token_logp(model, src_row, rows, pad, dt, device):
    """Per-token log p(y_t | y_<t, x) for candidate rows sharing one source.

    Returns (logp [n, T], mask [n, T]); the first position (the forced language
    token) is excluded from the mask because it is not chosen by the model.
    """
    import torch
    import torch.nn.functional as F
    cand = _pad_rows(rows, device)
    tgt = cand.clone()
    tgt[:, 0] = -100
    n = cand.size(0)
    src = src_row.unsqueeze(0).expand(n, -1)
    with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
        logits = model(input_ids=src, attention_mask=torch.ones_like(src),
                       decoder_input_ids=decoder_inputs(cand, model, pad), use_cache=False).logits
    lp = -F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                          reduction="none").view(n, -1)
    return lp, (tgt != -100)


def run_rl(a):
    import torch
    import torch.nn.functional as F
    from rewards import RewardFn
    from rl_methods import (PG_METHODS, advantages, mbr_select, method_label, needs_reference_model,
                            parse_method, preference_pair, token_weights)

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from rl_methods import is_ga
    if is_ga(a.method):
        raise SystemExit(f"{a.method} is a genetic-algorithm method: run it with ga_optimize.py")
    M = parse_method(a.method)
    name, P = M["name"], M["params"]
    reward = RewardFn(P["reward"] or a.reward, device="cuda" if device.type == "cuda" else "cpu",
                      rt_model=resolve(a.rt_model))
    mono_frac = float(P.get("mono") or 0.0)
    if mono_frac > 0 and name not in PG_METHODS + ("mrt",):
        raise ValueError(f"monolingual sources (mono={mono_frac}) need a policy-gradient method or mrt, not {name}")
    if mono_frac > 0 and not reward.reference_free_part:
        raise ValueError("mono > 0 needs a reference-free reward term (rt, labse or kiwi)")
    if mono_frac > 0 and not a.mono_src:
        raise ValueError("mono > 0 needs --mono-src (one English sentence per line)")
    lr = float(P["lr"] or a.lr)
    model, tok, codec, meta = load_system(a.init, device=device)
    ref_model = None
    if needs_reference_model(P, name):
        ref_model = load_system(a.init, dtype=torch.bfloat16 if amp_dtype() else torch.float32, device=device)[0]
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
    pad, eos = tok.pad_token_id, tok.eos_token_id
    forced = tok.convert_tokens_to_ids(TGT_LANG)
    tok.src_lang = SRC_LANG
    pairs = cached_pairs(Path(a.train_dir), tok, codec, meta, a.max_len, None, a.seed,
                         vocab_size=model.get_input_embeddings().num_embeddings)
    rng = random.Random(a.seed)
    pairs = rng.sample(pairs, min(a.rl_pairs, len(pairs)))
    # parallel entries: (src_ids, label_ids, ref, None); monolingual: (src_ids, None, None, src_text)
    pairs = [(s_, t_, r_, None) for s_, t_, r_ in pairs]
    mono = []
    if mono_frac > 0:
        lines = [x for x in dict.fromkeys(read_lines(Path(a.mono_src))) if 4 <= len(x.split()) <= 60]
        lines = random.Random(a.seed + 99).sample(lines, min(a.mono_pairs, len(lines)))
        ids = tok(lines, add_special_tokens=True, truncation=True, max_length=a.max_len).input_ids
        mono = [(i, None, None, x) for i, x in zip(ids, lines)]
        print(f"[rl] monolingual sources: {len(mono):,} from {a.mono_src} ({mono_frac:.0%} of each batch)")
    dev_src = read_lines(Path(a.train_dir) / "dev.en")[: a.dev_size]
    dev_ref = read_lines(Path(a.train_dir) / "dev.sw")[: a.dev_size]
    if a.freeze_embeddings:  # shared input/output embeddings: 256k x 1024 rows, ~1/3 of all parameters
        model.get_input_embeddings().weight.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    optim = make_optimizer(params, lr, a.optim, device.type == "cuda")
    dt = amp_dtype()
    n_train = sum(p.numel() for p in params)
    K = int(P["k"])
    use_greedy = bool(P["greedy"])
    if name == "scst" and not use_greedy:
        raise ValueError("scst needs greedy=1")

    init_score, _, sh = dev_eval(model, tok, codec, dev_src, dev_ref)
    history = [{"update": 0, "dev_chrf++": round(init_score, 2), "new_token_share": sh}]
    best, best_update = (init_score, 0) if a.select_init else (-1e9, None)
    print(f"[rl] {method_label(a.method)} ({name}) init {a.init} | reward={reward.spec} K={K}"
          f"{'+greedy' if use_greedy else ''} params={ {k: v for k, v in P.items() if v is not None} } lr={lr} "
          f"trainable={n_train / 1e6:.0f}M ref-model={'yes' if ref_model is not None else 'no'} "
          f"| dev chrF++ at start {init_score:.2f}")
    model.eval()  # dropout off for sampling and for the gradient (on-policy)
    bad, upd, t0, oom_skips = 0, 0, time.time(), 0
    stats = {"reward": 0.0, "reward_sd": 0.0, "loss": 0.0, "kl": 0.0, "kl_n": 0, "n": 0, "skipped": 0}
    order = list(range(len(pairs)))
    cursor = len(order)
    m_order = list(range(len(mono)))
    m_cursor = len(m_order)
    n_mono = int(round(mono_frac * a.batch_sources)) if mono else 0
    if mono and n_mono == 0:
        n_mono = 1
    n_par = a.batch_sources - n_mono
    seq_chunk = max(1, a.seq_chunk)

    def mle_loss(src_row, label_row):
        lab = torch.tensor([label_row], device=device)
        with torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
            lg = model(input_ids=src_row[None], attention_mask=torch.ones_like(src_row[None]),
                       decoder_input_ids=decoder_inputs(lab, model, pad), use_cache=False).logits
        return F.cross_entropy(lg.float().view(-1, lg.size(-1)), lab.view(-1), ignore_index=-100)

    def source_update(src_row, rows, rews, label_row, greedy_row, greedy_rew, scale, cap):
        """Accumulate the gradient of one source's loss; returns (loss value, kl value or None, used?)."""
        lv, klv = 0.0, None
        if name in PG_METHODS:
            A = advantages(name, rews, P, greedy_rew)
            if A is None:
                return 0.0, None, False
            lens = [max(len(r) - 1, 1) for r in rows]
            wts = token_weights(P["agg"], lens, cap)
            kl_sum, kl_tok = 0.0, 0
            for c in range(0, len(rows), seq_chunk):
                sl = slice(c, c + seq_chunk)
                lp, mask = seq_token_logp(model, src_row, rows[sl], pad, dt, device)
                adv = torch.tensor(A[sl], device=device, dtype=lp.dtype)[:, None]
                obj = -adv * lp
                if P["kl"] > 0:
                    with torch.no_grad():
                        rlp, _ = seq_token_logp(ref_model, src_row, rows[sl], pad, dt, device)
                    d = (rlp - lp).clamp(-20, 20)
                    kl = torch.exp(d) - d - 1.0          # k3 estimator, >= 0
                    obj = obj + P["kl"] * kl
                    kl_sum += float((kl * mask).sum().item())
                    kl_tok += int(mask.sum().item())
                w = torch.tensor(wts[sl], device=device, dtype=lp.dtype)[:, None]
                loss = (obj * mask * w).sum()
                (loss * scale).backward()
                lv += loss.item()
                del lp, obj, loss
            klv = kl_sum / kl_tok if kl_tok else None
        elif name == "mrt":
            cand = rows + ([greedy_row] if greedy_row is not None else [])
            r_all = list(rews) + ([greedy_rew] if greedy_row is not None else [])
            seen, dup = set(), []
            for r in cand:
                dup.append(tuple(r) in seen)
                seen.add(tuple(r))
            lp, mask = seq_token_logp(model, src_row, cand, pad, dt, device)
            score = P["alpha"] * (lp * mask).sum(1) / mask.sum(1).clamp(min=1)
            score = score.masked_fill(torch.tensor(dup, device=device), float("-inf"))
            Q = torch.softmax(score, dim=0)
            loss = (Q * (1.0 - torch.tensor(r_all, device=device, dtype=Q.dtype))).sum()
            (loss * scale).backward()
            lv = loss.item()
        elif name in ("dpo", "cpo"):
            cand, r_all = list(rows), list(rews)
            if greedy_row is not None:
                cand.append(greedy_row)
                r_all.append(greedy_rew)
            if name == "cpo" and P.get("with_ref"):
                cand.append(label_row)
                r_all.append(rews_ref_holder[0])
            pr = preference_pair(r_all, P["margin"])
            if pr is None:
                return 0.0, None, False
            pair = [cand[pr[0]], cand[pr[1]]]
            lp, mask = seq_token_logp(model, src_row, pair, pad, dt, device)
            seq = (lp * mask).sum(1)
            if name == "dpo":
                with torch.no_grad():
                    rlp, _ = seq_token_logp(ref_model, src_row, pair, pad, dt, device)
                    rseq = (rlp * mask).sum(1)
                margin = P["beta"] * ((seq[0] - rseq[0]) - (seq[1] - rseq[1]))
                loss = -F.logsigmoid(margin)
            else:
                margin = P["beta"] * (seq[0] - seq[1])
                loss = -F.logsigmoid(margin) - seq[0] / mask[0].sum().clamp(min=1)
            (loss * scale).backward()
            lv = loss.item()
        elif name in ("mbr", "raft"):
            texts = [codec.decode(r) for r in rows]
            if P["select"] == "mbr":
                pick = mbr_select(texts, lambda h, r: reward.chrf(h, r))
            elif P["select"] == "qe":
                qe = reward.reference_free_part
                if not qe:
                    raise ValueError("select=qe needs a reference-free reward term (e.g. reward=chrf+labse)")
                q = reward([src_text_holder[0]] * len(texts), texts, [""] * len(texts), terms=qe)
                pick = max(range(len(q)), key=lambda i: q[i])
            else:
                pick = max(range(len(rews)), key=lambda i: rews[i])
            lp, mask = seq_token_logp(model, src_row, [rows[pick]], pad, dt, device)
            loss = -(lp * mask).sum() / mask.sum().clamp(min=1)
            (loss * scale).backward()
            lv = loss.item()
        else:
            raise ValueError(name)
        if P["mle"] > 0 and label_row is not None:   # monolingual sources have no reference
            ml = mle_loss(src_row, label_row)
            (P["mle"] * ml * scale).backward()
            lv += P["mle"] * ml.item()
        return lv, klv, True

    rews_ref_holder, src_text_holder = [1.0], [""]
    while upd < a.updates:
        optim.zero_grad(set_to_none=True)
        for _ in range(a.grad_accum):
            if cursor + n_par > len(order):
                rng.shuffle(order)
                cursor = 0
            batch = [pairs[i] for i in order[cursor:cursor + n_par]]
            cursor += n_par
            if n_mono:
                if m_cursor + n_mono > len(m_order):
                    rng.shuffle(m_order)
                    m_cursor = 0
                batch += [mono[i] for i in m_order[m_cursor:m_cursor + n_mono]]
                m_cursor += n_mono
            B = len(batch)
            S_ = max(len(e[0]) for e in batch)
            input_ids = torch.full((B, S_), pad, dtype=torch.long)
            attn = torch.zeros((B, S_), dtype=torch.long)
            for r_, e in enumerate(batch):
                input_ids[r_, :len(e[0])] = torch.tensor(e[0])
                attn[r_, :len(e[0])] = 1
            input_ids, attn = input_ids.to(device), attn.to(device)
            refs = [e[2] for e in batch]
            srcs = [e[3] if e[3] is not None else tok.decode(e[0], skip_special_tokens=True) for e in batch]
            # candidate length cap: reference length, or ~1.2 x source length for monolingual sources
            ref_len = max(len(e[1]) if e[1] is not None else int(1.2 * len(e[0])) for e in batch)
            max_new = min(a.max_len, int(a.len_ratio * ref_len) + 10)
            with torch.no_grad(), torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
                samp = model.generate(input_ids=input_ids, attention_mask=attn, forced_bos_token_id=forced,
                                      do_sample=True, top_p=float(P["top_p"]), temperature=float(P["temp"]), top_k=0,
                                      num_return_sequences=K, max_new_tokens=max_new).tolist()
                greedy = model.generate(input_ids=input_ids, attention_mask=attn, forced_bos_token_id=forced,
                                        do_sample=False, num_beams=1, max_new_tokens=max_new).tolist() \
                    if use_greedy else None
            groups = [[_truncate(r, eos, pad) for r in samp[b * K:(b + 1) * K]] for b in range(B)]
            g_rows = [_truncate(r, eos, pad) for r in greedy] if greedy else [None] * B
            flat_h, flat_s, flat_r = [], [], []
            for b in range(B):
                flat_h += [codec.decode(r) for r in groups[b]] + ([codec.decode(g_rows[b])] if greedy else [])
                flat_s += [srcs[b]] * (K + (1 if greedy else 0))
                flat_r += [refs[b]] * (K + (1 if greedy else 0))
            with_ref = name == "cpo" and P.get("with_ref")  # (cpo never sees monolingual sources)
            if with_ref:  # the reference itself is a candidate for CPO
                flat_h += refs
                flat_s += srcs
                flat_r += refs
            all_r = reward(flat_s, flat_h, flat_r)
            per = K + (1 if greedy else 0)
            for b in range(B):
                rews = all_r[b * per: b * per + K]
                g_rew = all_r[b * per + K] if greedy else None
                if with_ref:
                    rews_ref_holder[0] = all_r[B * per + b]
                src_text_holder[0] = srcs[b]
                n_src = int(attn[b].sum().item())
                src_row = input_ids[b, :n_src]
                label_row = batch[b][1]
                try:
                    lv, klv, used = source_update(src_row, groups[b], rews, label_row, g_rows[b], g_rew,
                                                  1.0 / (B * a.grad_accum), max_new)
                except torch.OutOfMemoryError:
                    oom_skips += 1
                    torch.cuda.empty_cache()  # gradients already accumulated from earlier sources are kept
                    print(f"[rl] out of memory on one source; skipped ({oom_skips} so far)")
                    continue
                m = sum(rews) / K
                stats["reward"] += m
                stats["reward_sd"] += math.sqrt(sum((x - m) ** 2 for x in rews) / K)
                stats["n"] += 1
                if not used:
                    stats["skipped"] += 1
                    continue
                stats["loss"] += lv
                if klv is not None:
                    stats["kl"] += klv
                    stats["kl_n"] += 1
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        upd += 1
        if upd % a.eval_every == 0 or upd == a.updates:
            score, hyps, sh = dev_eval(model, tok, codec, dev_src, dev_ref)
            n = max(stats["n"], 1)
            rec = {"update": upd, "loss": round(stats["loss"] / max(n - stats["skipped"], 1), 4),
                   "train_reward": round(stats["reward"] / n, 4), "train_reward_sd": round(stats["reward_sd"] / n, 4),
                   "kl": round(stats["kl"] / stats["kl_n"], 5) if stats["kl_n"] else None,
                   "skipped_groups": int(stats["skipped"]), "dev_chrf++": round(score, 2), "new_token_share": sh,
                   "oom_skips": oom_skips,
                   "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1) if device.type == "cuda" else None,
                   "minutes": round((time.time() - t0) / 60, 1)}
            history.append(rec)
            stats = {k: 0 for k in stats}
            improved = score > best
            print(f"[rl] {method_label(a.method)} update {upd}/{a.updates} loss {rec['loss']:.4f} "
                  f"reward {rec['train_reward']:.3f} (sd {rec['train_reward_sd']:.3f}) kl {rec['kl']} "
                  f"skipped {rec['skipped_groups']} dev chrF++ {score:.2f} (start {init_score:.2f}) "
                  f"peak-mem {rec['max_mem_gb']} GB {rec['minutes']} min" + (" * best" if improved else ""))
            if improved:
                best, bad, best_update = score, 0, upd
                save_system(model, codec, meta, out / "best", {"stage": "rl", "seed": a.seed, "update": upd,
                                                               "method": a.method, "init": str(a.init)})
            else:
                bad += 1
                if bad >= a.patience and upd >= int(a.min_updates_frac * a.updates):
                    print(f"[rl] early stop: no improvement in {bad} evaluations")
                    break
    best_is_init = best_update == 0
    summary = {"method": a.method, "method_name": name, "label": method_label(a.method), "params": P,
               "reward": reward.spec, "lr": lr, "best_dev_chrf++": round(best, 2),
               "init_dev_chrf++": round(init_score, 2), "best_update": best_update, "best_is_init": best_is_init,
               "beat_init": best > init_score, "updates_done": upd, "oom_skips": oom_skips,
               "minutes": round((time.time() - t0) / 60, 1), "history": history, "args": vars(a)}
    (out / "done.json").write_text(json.dumps(summary, indent=2))
    print(f"[rl] done: {method_label(a.method)} best dev chrF++ {best:.2f} at update {best_update} "
          f"(start {init_score:.2f}), {oom_skips} sources skipped for memory, {summary['minutes']} min"
          + ("" if summary["beat_init"] else "  NOTE: no RL checkpoint beat the SFT model on dev"))


# --------------------------------------------------------------------------- #
# translate
# --------------------------------------------------------------------------- #
def run_translate(a):
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if amp_dtype() else torch.float32
    model, tok, codec, meta = load_system(a.system, a.variant, a.assets_dir, dtype=dtype, device=device)
    for inp, outp in zip(a.inputs, a.outputs):
        t0 = time.time()
        st: Dict[str, int] = {}
        hyps = translate(model, tok, codec, read_lines(inp), beam=a.beam, batch_size=a.batch_size,
                         max_new_tokens=a.max_new_tokens, progress=True, stats=st)
        Path(outp).parent.mkdir(parents=True, exist_ok=True)
        Path(outp).write_text("\n".join(h.replace("\n", " ") for h in hyps) + "\n", encoding="utf-8")
        extra = ""
        if meta["variant"] == "morph":
            ref_p = Path(inp).with_suffix(".sw")
            ref_share = share(count_new_tokens(codec, codec.encode_batch(read_lines(ref_p)))) if ref_p.exists() else None
            Path(str(outp) + ".tokstats.json").write_text(json.dumps(
                {"new_token_share": share(st), "ref_new_token_share": ref_share, **st}, indent=2))
            extra = f", new-token share {share(st)} (refs {ref_share})"
        print(f"[translate] {a.system} {inp} -> {outp} ({len(hyps)} sents, {time.time() - t0:.0f}s{extra})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sft")
    s.add_argument("--base", required=True, help=f"{list(BASE_MODELS)} or any HF id")
    s.add_argument("--variant", choices=["bpe", "morph"], required=True)
    s.add_argument("--assets-dir")
    s.add_argument("--train-dir", required=True, help="dir with train.en/sw and dev.en/sw")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--max-train-pairs", type=int, default=None)
    s.add_argument("--lr", type=float, default=2e-5)
    s.add_argument("--warmup", type=int, default=300)
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--grad-accum", type=int, default=4)
    s.add_argument("--label-smoothing", type=float, default=0.1)
    s.add_argument("--max-len", type=int, default=128)
    s.add_argument("--eval-every", type=int, default=100, help="optimizer updates between dev evaluations")
    s.add_argument("--dev-size", type=int, default=500)
    s.add_argument("--patience", type=int, default=6)
    s.add_argument("--min-updates-frac", type=float, default=0.5,
                   help="no early stopping before this fraction of the planned updates")
    s.add_argument("--optim", choices=["adamw", "adamw8bit", "adafactor"], default="adamw")
    s.add_argument("--morph-warmup-updates", type=int, default=300,
                   help="morph only: updates that train just the new embedding rows (0 = off)")
    s.add_argument("--morph-warmup-lr", type=float, default=1e-3)
    s.add_argument("--morph-init", choices=["mean", "mean-norm"], default="mean-norm",
                   help="morph only: initialisation of the new embedding rows")
    s.add_argument("--new-token-weight", type=float, default=2.0,
                   help="morph only: loss weight of target positions holding a new morph token")
    s.add_argument("--select-init", action=argparse.BooleanOptionalAction, default=False,
                   help="let the untouched starting model win model selection (off: FT is always fine-tuned)")
    s.add_argument("--save-last", action="store_true", help="also save the final checkpoint (~2.4 GB)")
    s.add_argument("--max-updates", type=int, default=None, help="cap on full fine-tuning updates (POC runs)")
    s.add_argument("--cograd-tasks", default=None,
                   help="CoGrad multi-task fine-tuning, e.g. mt,rev,dae (mt first; see cograd.py). Off by default")
    s.add_argument("--cograd-weights", default="", help="task loss weights w_i, e.g. 1,0.5,0.5")
    s.add_argument("--cograd-gamma", type=float, default=0.05,
                   help="transfer strength gamma (0 = plain multi-task learning, the ablation control)")
    s.add_argument("--cograd-norm", choices=["fisher", "raw"], default="fisher",
                   help="lambda in Eq. 11: per-tensor 1/mean(g^2) (fisher) or the paper's 1.0 (raw)")
    s.add_argument("--aux-pairs", type=int, default=20000, help="training pairs used to build each auxiliary task")
    s.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)

    r = sub.add_parser("rl")
    r.add_argument("--init", required=True, help="SFT checkpoint dir (…/sft/best)")
    r.add_argument("--train-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--method", default="grpo",
                   help="RL method spec, e.g. grpo, mrt, dpo:beta=0.2, grpo:kl=0,reward=chrf+labse (see rl_methods.py)")
    r.add_argument("--reward", default="chrf", help="default reward spec (a method spec can override it)")
    r.add_argument("--updates", type=int, default=300)
    r.add_argument("--batch-sources", type=int, default=4)
    r.add_argument("--grad-accum", type=int, default=4)
    r.add_argument("--seq-chunk", type=int, default=4, help="candidate sequences per forward/backward pass")
    r.add_argument("--len-ratio", type=float, default=1.5, help="candidate length cap = ratio x reference length + 10")
    r.add_argument("--lr", type=float, default=3e-6, help="default learning rate (a method spec can override it)")
    r.add_argument("--optim", choices=["adamw", "adamw8bit", "adafactor"], default="adamw")
    r.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--rl-pairs", type=int, default=20000, help="training pairs sampled for RL")
    r.add_argument("--mono-src", default=None,
                   help="English sentences (one per line) for reference-free RL; used when the method has mono > 0")
    r.add_argument("--mono-pairs", type=int, default=30000, help="monolingual sources sampled for RL")
    r.add_argument("--rt-model", default="nllb-600M",
                   help="frozen Swahili->English model for the round-trip (rt) reward")
    r.add_argument("--max-len", type=int, default=128)
    r.add_argument("--eval-every", type=int, default=25)
    r.add_argument("--dev-size", type=int, default=500)
    r.add_argument("--patience", type=int, default=4)
    r.add_argument("--min-updates-frac", type=float, default=0.5)
    r.add_argument("--select-init", action=argparse.BooleanOptionalAction, default=False,
                   help="let the SFT starting point win model selection (off: the RL result is an RL checkpoint)")

    t = sub.add_parser("translate")
    t.add_argument("--system", required=True)
    t.add_argument("--variant", choices=["bpe", "morph"], default="bpe")
    t.add_argument("--assets-dir")
    t.add_argument("--inputs", nargs="+", required=True)
    t.add_argument("--outputs", nargs="+", required=True)
    t.add_argument("--beam", type=int, default=5)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--max-new-tokens", type=int, default=256)

    a = ap.parse_args()
    if a.cmd == "translate" and len(a.inputs) != len(a.outputs):
        ap.error("--inputs and --outputs must have the same length")
    try:  # silence the per-call "max_new_tokens and max_length" generation warnings
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except ImportError:
        pass
    {"sft": run_sft, "rl": run_rl, "translate": run_translate}[a.cmd](a)


if __name__ == "__main__":
    main()
