"""
Morphology-aware vocabulary extension for NLLB-200 / AfriNLLB (Swahili target side).

NLLB's SentencePiece vocabulary is fixed and shared by 200 languages, so its
Swahili subwords often cut across morpheme boundaries.  The "morph" condition
keeps the pretrained model but changes how Swahili targets are tokenised:

1. Morfessor (trained on the Swahili training text) segments each word, e.g.
   "walikuwa" -> "wali" + "kuwa"  (frequent/short words are never split).
2. The most frequent morphs that NLLB lacks as single pieces are ADDED to the
   vocabulary, written in SentencePiece convention: a word-initial morph keeps the
   "▁" prefix ("▁wali"), a continuation morph has none ("kuwa").  Because of that
   convention, detokenisation is the standard SentencePiece rule (join pieces,
   "▁" -> space) for old and new tokens alike, so output is plain text.
3. Each new embedding row is initialised as the mean of the embeddings of the
   NLLB pieces it replaces (a light version of FOCUS / WECHSEL-style
   initialisation), so the model starts from sensible representations.
4. Encoding a Swahili sentence: words that Morfessor leaves whole use NLLB's own
   tokenisation unchanged; split words use the new morph token when it exists and
   otherwise NLLB pieces for that morph, so every token boundary inside a split
   word coincides with a morpheme boundary or an NLLB subword boundary.

The English source side and NLLB's language tokens are untouched.  The "bpe"
condition (NativeTargetCodec) uses NLLB's own SentencePiece model for targets.

Two modes of the morph condition
    hybrid (Morfessor + BPE, the default): frequent/short words are protected from splitting and keep
        NLLB's subwords; only the most frequent morphs become new tokens; everything else is BPE.
    only   (Morfessor only): Morfessor decides every boundary (no protected words).  Every Swahili
        word is written as one token per Morfessor morph - a whole word that Morfessor leaves
        unsplit is one token too - so no token boundary inside a word comes from BPE.  Morphs and
        words that occur at least `min_count` times get a token (NLLB's own piece when the identical
        string already exists, a new row otherwise); only rarer ones, numbers and punctuation fall
        back to NLLB pieces.  `words_all_morph_tokens_pct` in vocab_stats.json reports how much of the
        text is covered without that fallback.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from hybrid_tokenizer import MARKER, MorphSegmenter, _split_word, segmentable_core

SPM_SPACE = "▁"  # "▁"
MORPH_VOCAB_FILE = "morph_vocab.json"
MORPH_SEGMENTER_FILE = "morfessor_sw.pkl"


def _is_lang_or_special(piece: str) -> bool:
    return (piece.startswith("<") and piece.endswith(">")) or (
        len(piece) == 8 and piece[3] == "_" and piece[:3].isalpha() and piece[4:].isalpha())


class NativeTargetCodec:
    """Swahili targets with NLLB's own SentencePiece model (the BPE condition)."""

    kind = "bpe"

    def __init__(self, tokenizer):
        self.tok = tokenizer

    def encode(self, text: str) -> List[int]:
        return self.tok(text, add_special_tokens=False).input_ids

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        return self.tok(list(texts), add_special_tokens=False).input_ids

    def decode(self, ids: Sequence[int]) -> str:
        return " ".join(self.tok.decode(list(ids), skip_special_tokens=True).split())


class MorphTargetCodec:
    """Swahili targets with Morfessor boundaries + extended vocabulary (the morph condition)."""

    kind = "morph"

    def __init__(self, tokenizer, segmenter: MorphSegmenter, new_pieces: Sequence[str], base_id: int,
                 mode: str = "hybrid"):
        self.mode = mode
        self.tok = tokenizer
        self.seg = segmenter
        self.new_pieces = list(new_pieces)
        self.base_id = int(base_id)
        vocab: Dict[str, int] = tokenizer.get_vocab()
        self.p2i = dict(vocab)
        for i, p in enumerate(self.new_pieces):
            self.p2i[p] = self.base_id + i
        self.i2p = {i: p for p, i in self.p2i.items()}
        self.special_ids = set(tokenizer.all_special_ids)
        self.unk_id = tokenizer.unk_token_id
        # continuation pieces (no "▁"): used to spell out morphs that have no single token
        self.native_cont = {p: i for p, i in vocab.items() if not p.startswith(SPM_SPACE)
                            and not _is_lang_or_special(p) and i not in self.special_ids}
        self.cont = dict(self.native_cont)
        self.cont.update({p: self.p2i[p] for p in self.new_pieces if not p.startswith(SPM_SPACE)})
        self.max_piece = max(len(p) for p in self.cont) if self.cont else 1
        self._word_cache: Dict[str, List[int]] = {}

    # ----------------------------- encoding ----------------------------- #
    def _greedy(self, s: str, table: Dict[str, int]) -> List[int]:
        """Longest-match segmentation of a continuation morph into pieces without '▁'."""
        ids, i = [], 0
        while i < len(s):
            for j in range(min(len(s), i + self.max_piece), i, -1):
                pid = table.get(s[i:j])
                if pid is not None:
                    ids.append(pid)
                    i = j
                    break
            else:
                ids.append(self.unk_id)
                i += 1
        return ids

    def _native_word(self, word: str) -> List[int]:
        return self.tok(word, add_special_tokens=False).input_ids

    def encode_word(self, word: str) -> List[int]:
        hit = self._word_cache.get(word)
        if hit is not None:
            return hit
        parts = self.seg.segment_token(word)
        if len(parts) == 1:
            ids = self._native_word(word)
            if self.mode == "only":   # an unsplit word is one token (trailing punctuation stays separate)
                lead, core, trail = _split_word(word)
                pid = self.p2i.get(SPM_SPACE + core) if core and not lead else None
                if pid is not None:
                    ids = [pid] + (self._greedy(trail, self.cont) if trail else [])
        else:
            ids = []
            for k, part in enumerate(parts):
                if k == 0:
                    pid = self.p2i.get(SPM_SPACE + part)
                    ids += [pid] if pid is not None else self._native_word(part)
                else:
                    m = part[len(MARKER):] if part.startswith(MARKER) else part
                    pid = self.p2i.get(m)
                    if pid is None and self.mode == "only":   # last morph may carry trailing punctuation
                        c = _alpha_prefix(m)
                        pid2 = self.p2i.get(c) if 0 < len(c) < len(m) else None
                        if pid2 is not None:
                            ids += [pid2] + self._greedy(m[len(c):], self.cont)
                            continue
                    ids += [pid] if pid is not None else self._greedy(m, self.cont)
        self._word_cache[word] = ids
        return ids

    def encode(self, text: str) -> List[int]:
        text = unicodedata.normalize("NFKC", text).replace(MARKER, "")
        return [i for w in text.split() for i in self.encode_word(w)]

    def encode_batch(self, texts: Sequence[str]) -> List[List[int]]:
        return [self.encode(t) for t in texts]

    # ----------------------------- decoding ----------------------------- #
    def decode(self, ids: Sequence[int]) -> str:
        pieces = [self.i2p[i] for i in ids if i not in self.special_ids and i in self.i2p]
        return " ".join("".join(pieces).replace(SPM_SPACE, " ").split())

    # ------------------------------- I/O -------------------------------- #
    def save(self, out_dir: str | Path, base_model: str) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / MORPH_VOCAB_FILE).write_text(json.dumps(
            {"base_model": base_model, "base_id": self.base_id, "new_pieces": self.new_pieces, "mode": self.mode},
            ensure_ascii=False, indent=1), encoding="utf-8")
        self.seg.save(out_dir / MORPH_SEGMENTER_FILE)

    @classmethod
    def load(cls, model_dir: str | Path, tokenizer) -> "MorphTargetCodec":
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / MORPH_VOCAB_FILE).read_text(encoding="utf-8"))
        seg = MorphSegmenter.load(model_dir / MORPH_SEGMENTER_FILE)
        return cls(tokenizer, seg, meta["new_pieces"], meta["base_id"], meta.get("mode", "hybrid"))


# --------------------------------------------------------------------------- #
# building the extension
# --------------------------------------------------------------------------- #
def train_segmenter(train_sw: Iterable[str], protect_top_k: int = 1000, min_len: int = 4,
                    max_types: Optional[int] = None) -> MorphSegmenter:
    counts = Counter()
    for line in train_sw:
        for tok in line.split():
            core = segmentable_core(tok, min_len)
            if core:
                counts[core] += 1
    return MorphSegmenter.train(counts, protect_top_k=protect_top_k, min_len=min_len, max_types=max_types)


def _alpha_prefix(m: str) -> str:
    n = 0
    while n < len(m) and m[n].isalpha():
        n += 1
    return m[:n]


def select_new_pieces(tokenizer, segmenter: MorphSegmenter, train_sw: Iterable[str],
                      max_new: int = 4000, min_count: int = 20, mode: str = "hybrid") -> tuple:
    """Frequent alphabetic morphs that NLLB lacks as single pieces.

    hybrid: morphs of split words only.  only: also whole unsplit words, and the last morph of a
    word is counted without its trailing punctuation."""
    vocab = tokenizer.get_vocab()
    counts, split_words, words = Counter(), 0, 0
    word_pieces: list = []   # (pieces of each word, None if the word cannot be all-morph) for coverage, mode "only"
    for line in train_sw:
        for word in unicodedata.normalize("NFKC", line).split():
            words += 1
            parts = segmenter.segment_token(word)
            if mode == "only":
                lead, core, _ = _split_word(word)
                if len(parts) < 2:
                    pcs = [SPM_SPACE + core] if core.isalpha() and not lead else None
                else:
                    split_words += 1
                    pcs = [SPM_SPACE + parts[0]] if parts[0].isalpha() else None
                    if pcs is not None:
                        for part in parts[1:]:
                            c = _alpha_prefix(part[len(MARKER):])
                            if not c:
                                pcs = None
                                break
                            pcs.append(c)
                word_pieces.append(pcs)
                for piece in pcs or []:
                    if piece not in vocab:
                        counts[piece] += 1
                continue
            if len(parts) < 2:
                continue
            split_words += 1
            for k, part in enumerate(parts):
                core = part if k == 0 else part[len(MARKER):]
                if not core.isalpha():
                    continue
                piece = SPM_SPACE + core if k == 0 else core
                if piece not in vocab:
                    counts[piece] += 1
    new = [p for p, c in counts.most_common() if c >= min_count][:max_new]
    have = set(new)
    covered = sum(1 for pcs in word_pieces if pcs is not None and all(p in vocab or p in have for p in pcs))
    stats = {"mode": mode, "words": words, "split_words_pct": round(100 * split_words / max(words, 1), 2),
             "words_all_morph_tokens_pct": round(100 * covered / max(words, 1), 2) if mode == "only" else None,
             "candidate_pieces": len(counts), "added_pieces": len(new),
             "added_initial": sum(p.startswith(SPM_SPACE) for p in new),
             "added_continuation": sum(not p.startswith(SPM_SPACE) for p in new),
             "top_added": new[:40]}
    return new, stats


def extend_model(model, tokenizer, new_pieces: Sequence[str], init: str = "mean-norm") -> int:
    """Append rows for ``new_pieces`` and initialise them from NLLB subword means.

    init = "mean"      : mean of the embeddings of the NLLB pieces the morph replaces.
    init = "mean-norm" : the same direction, rescaled to the mean norm of those pieces.
                         Averaging shrinks the vector, which lowers the new token's logit
                         (logit = hidden . embedding with tied weights), so with plain "mean"
                         the model starts out almost never choosing a new token.

    Returns base_id (the id of the first new piece).  Input embeddings and the
    tied output projection are resized together.
    """
    import torch

    base_id = model.get_input_embeddings().num_embeddings
    try:
        model.resize_token_embeddings(base_id + len(new_pieces), mean_resizing=False)
    except TypeError:  # older transformers
        model.resize_token_embeddings(base_id + len(new_pieces))
    tmp = MorphTargetCodec.__new__(MorphTargetCodec)  # only for the greedy helper over native pieces
    vocab = tokenizer.get_vocab()
    special = set(tokenizer.all_special_ids)
    tmp.native_cont = {p: i for p, i in vocab.items() if not p.startswith(SPM_SPACE)
                       and not _is_lang_or_special(p) and i not in special}
    tmp.max_piece = max(len(p) for p in tmp.native_cont)
    tmp.unk_id = tokenizer.unk_token_id
    emb = model.get_input_embeddings().weight
    with torch.no_grad():
        for k, piece in enumerate(new_pieces):
            if piece.startswith(SPM_SPACE):
                sub = tokenizer(piece[1:], add_special_tokens=False).input_ids
            else:
                sub = MorphTargetCodec._greedy(tmp, piece, tmp.native_cont)
            sub = [i for i in sub if i != tokenizer.unk_token_id] or [tokenizer.unk_token_id]
            vec = emb[sub].mean(dim=0)
            if init == "mean-norm":
                vec = vec * (emb[sub].norm(dim=-1).mean() / vec.norm().clamp(min=1e-6))
            emb[base_id + k] = vec
    out = model.get_output_embeddings()
    if out is not None and out.weight.data_ptr() != emb.data_ptr():  # untied head: copy too
        with torch.no_grad():
            out.weight[base_id:base_id + len(new_pieces)] = emb[base_id:base_id + len(new_pieces)]
    return base_id


def build_assets(tokenizer, train_sw: Sequence[str], out_dir: str | Path, max_new: int = 4000,
                 min_count: int = 20, protect_top_k: int = 1000, min_len: int = 4,
                 max_types: Optional[int] = None, mode: str = "hybrid") -> dict:
    """Train Morfessor + choose new pieces once; reused by every base model and seed."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seg = train_segmenter(train_sw, protect_top_k, min_len, max_types)
    seg.save(out_dir / MORPH_SEGMENTER_FILE)
    new, stats = select_new_pieces(tokenizer, seg, train_sw, max_new, min_count, mode)
    (out_dir / "new_pieces.json").write_text(json.dumps(new, ensure_ascii=False, indent=0), encoding="utf-8")
    (out_dir / "vocab_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    return stats


def assets_mode(assets_dir: str | Path) -> str:
    p = Path(assets_dir) / "vocab_stats.json"
    return (json.loads(p.read_text(encoding="utf-8")).get("mode") or "hybrid") if p.exists() else "hybrid"


def load_assets(assets_dir: str | Path):
    assets_dir = Path(assets_dir)
    seg = MorphSegmenter.load(assets_dir / MORPH_SEGMENTER_FILE)
    new = json.loads((assets_dir / "new_pieces.json").read_text(encoding="utf-8"))
    return seg, new
