#!/usr/bin/env python
"""
Hybrid Morfessor + BPE tokenizer (runtime component).

How the hybrid works
--------------------
1. Morfessor (unsupervised morphology) proposes morpheme boundaries inside each
   word, e.g.  "walikuwa" -> "wa" + "li" + "kuwa".
2. Continuation morphs are prefixed with a joiner MARKER so the split is fully
   reversible:   "wa ⁐li ⁐kuwa"
3. SentencePiece-BPE is then trained on that morph-segmented text.  Because
   SentencePiece never merges across whitespace, every BPE piece stays *inside*
   a single morpheme: Morfessor boundaries act as hard constraints and BPE only
   controls vocabulary size / handles rare and unseen morphs.
4. Decoding: SentencePiece detokenises to "wa ⁐li ⁐kuwa" and the marker
   (plus surrounding spaces) is deleted -> "walikuwa".  Output is therefore
   plain text that can be scored against raw references, exactly like the
   output of NLLB-200 or M2M-100.

Very frequent words (``protect_top_k``) and short words (< ``min_len`` chars)
are never split, which keeps function words such as "kwa", "na", "ya" whole.

This module is imported by hybrid_preprocessing.py, train_hybrid.py,
flores_eval.py and baseline_comparison.py.
"""

from __future__ import annotations

import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

PAD, UNK, BOS, EOS = 0, 1, 2, 3

# U+2050 CLOSE UP. Has no NFKC decomposition, so SentencePiece's default
# nmt_nfkc normaliser leaves it untouched, and it does not occur in GoURMET.
MARKER = "⁐"

_WORD_RE = re.compile(r"^(\W*)(.*?)(\W*)$", re.UNICODE)
_MARKER_RE = re.compile(r"\s*" + MARKER + r"\s*")


# --------------------------------------------------------------------------- #
# Morfessor segmentation
# --------------------------------------------------------------------------- #
def _split_word(token: str):
    """Split a whitespace token into (leading punct, core, trailing punct)."""
    m = _WORD_RE.match(token)
    if m is None:  # pragma: no cover - regex always matches
        return "", token, ""
    return m.group(1), m.group(2), m.group(3)


def segmentable_core(token: str, min_len: int) -> Optional[str]:
    """Return the lower-cased alphabetic core of a token if it may be segmented."""
    _, core, _ = _split_word(token)
    if len(core) >= min_len and core.isalpha():
        return core.lower()
    return None


class MorphSegmenter:
    """Wraps a trained Morfessor Baseline model + protection rules + a cache."""

    def __init__(self, model, protected: Iterable[str] = (), min_len: int = 4,
                 marker: str = MARKER):
        self.model = model
        self.protected = frozenset(protected)
        self.min_len = min_len
        self.marker = marker
        self._cache: Dict[str, List[str]] = {}

    # ---------------------------- training ---------------------------- #
    @classmethod
    def train(cls, word_counts: Counter, protect_top_k: int = 1000, min_len: int = 4,
              dampening: str = "log", corpusweight: float = 1.0,
              max_types: Optional[int] = None, finish_threshold: float = 0.005,
              max_epochs: Optional[int] = None, verbose: bool = True) -> "MorphSegmenter":
        """Train Morfessor Baseline on lower-cased alphabetic word types.

        ``word_counts`` maps lower-cased word cores to corpus frequency.
        Compounds are passed to Morfessor as *strings* (Morfessor's default
        atom representation).  Passing ``tuple(word)`` -- as the earlier
        morfessor_preprocessing.py did -- trains a lexicon keyed by tuples,
        and ``viterbi_segment(str)`` then never finds known morphs.
        """
        import morfessor  # imported lazily so the module loads without it

        items = word_counts.most_common(max_types) if max_types else list(word_counts.items())
        if dampening == "log":
            modifier = lambda c: int(round(math.log(c + 1, 2)))  # Morfessor CLI "--dampening log"
        elif dampening == "ones":
            modifier = lambda c: 1
        else:
            modifier = None

        if verbose:
            print(f"[morfessor] training on {len(items):,} word types "
                  f"(dampening={dampening}, corpusweight={corpusweight})")
        model = morfessor.BaselineModel(corpusweight=corpusweight)
        model.load_data([(c, w) for w, c in items], count_modifier=modifier)
        model.train_batch(finish_threshold=finish_threshold, max_epochs=max_epochs)

        protected = [w for w, _ in word_counts.most_common(protect_top_k)] if protect_top_k else []
        return cls(model, protected=protected, min_len=min_len)

    # --------------------------- segmentation -------------------------- #
    def _segment_core(self, core_lower: str) -> List[str]:
        hit = self._cache.get(core_lower)
        if hit is not None:
            return hit
        if core_lower in self.protected:
            segs = [core_lower]
        else:
            segs, _ = self.model.viterbi_segment(core_lower)
            segs = ["".join(s) if isinstance(s, (tuple, list)) else s for s in segs]
            if "".join(segs) != core_lower:  # defensive: never corrupt text
                segs = [core_lower]
        self._cache[core_lower] = segs
        return segs

    def segment_token(self, token: str) -> List[str]:
        """Segment one whitespace token. Continuation morphs carry the marker."""
        lead, core, trail = _split_word(token)
        if len(core) < self.min_len or not core.isalpha() or len(core.lower()) != len(core):
            return [token]
        segs = self._segment_core(core.lower())
        if len(segs) == 1:
            return [token]
        # project boundaries found on the lower-cased form back onto original casing
        pieces, pos = [], 0
        for s in segs:
            pieces.append(core[pos:pos + len(s)])
            pos += len(s)
        out = [lead + pieces[0]] + [self.marker + p for p in pieces[1:]]
        out[-1] = out[-1] + trail
        return out

    def segment_line(self, line: str) -> str:
        line = line.replace(self.marker, "")
        return " ".join(p for tok in line.split() for p in self.segment_token(tok))

    # ------------------------------ I/O ------------------------------- #
    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "protected": sorted(self.protected),
                         "min_len": self.min_len, "marker": self.marker}, f)

    @classmethod
    def load(cls, path: str | Path) -> "MorphSegmenter":
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if isinstance(obj, dict) and "model" in obj:
            return cls(obj["model"], obj.get("protected", ()), obj.get("min_len", 4),
                       obj.get("marker", MARKER))
        # a bare Morfessor model (legacy morfessor_preprocessing.py output)
        return cls(obj, (), 1)


class LegacyMorfessorSegmenter:
    """Reproduces morfessor_preprocessing.py (morphs joined by plain spaces).

    Kept only so old Morfessor-only checkpoints can be evaluated; the output is
    NOT reversible (word boundaries are lost), so scores obtained with it are not
    comparable to scores on raw text.
    """

    def __init__(self, model):
        self.model = model
        self._cache: Dict[str, List[str]] = {}

    def segment_line(self, line: str) -> str:
        out = []
        for w in line.split():
            segs = self._cache.get(w)
            if segs is None:
                segs, _ = self.model.viterbi_segment(w)
                segs = ["".join(s) if isinstance(s, (tuple, list)) else s for s in segs]
                self._cache[w] = segs
            out.extend(segs)
        return " ".join(out)


# --------------------------------------------------------------------------- #
# Per-language processor: (optional Morfessor) -> SentencePiece
# --------------------------------------------------------------------------- #
class LangProcessor:
    def __init__(self, sp_model_path: str | Path, segmenter=None, reversible: bool = True):
        from sentencepiece import SentencePieceProcessor

        self.sp = SentencePieceProcessor()
        self.sp.load(str(sp_model_path))
        self.sp_model_path = str(sp_model_path)
        self.segmenter = segmenter
        self.reversible = reversible

    def vocab_size(self) -> int:
        return self.sp.get_piece_size()

    def pretokenize(self, text: str) -> str:
        text = text.strip()
        return self.segmenter.segment_line(text) if self.segmenter is not None else text

    def encode(self, text: str) -> List[int]:
        return self.sp.encode(self.pretokenize(text), out_type=int)

    def encode_pieces(self, text: str) -> List[str]:
        return self.sp.encode(self.pretokenize(text), out_type=str)

    def pieces_to_ids(self, pieces: Sequence[str]) -> List[int]:
        return [self.sp.piece_to_id(p) for p in pieces]

    def decode(self, ids: Sequence[int]) -> str:
        ids = [int(i) for i in ids if int(i) not in (PAD, BOS, EOS)]
        return postprocess(self.sp.decode(ids))


def postprocess(text: str) -> str:
    """Undo the morph joiner and normalise whitespace."""
    text = _MARKER_RE.sub("", text)
    return " ".join(text.split())


# --------------------------------------------------------------------------- #
# Two-sided tokenizer with a JSON config
# --------------------------------------------------------------------------- #
class HybridTokenizer:
    """src/tgt LangProcessors + the config needed to rebuild them anywhere."""

    def __init__(self, src: LangProcessor, tgt: LangProcessor, config: dict):
        self.src = src
        self.tgt = tgt
        self.config = config

    @property
    def reversible(self) -> bool:
        return self.src.reversible and self.tgt.reversible

    @staticmethod
    def _resolve(base: Path, p: Optional[str]) -> Optional[Path]:
        if p is None:
            return None
        p = Path(p)
        return p if p.is_absolute() else (base / p)

    @classmethod
    def from_config(cls, config_path: str | Path) -> "HybridTokenizer":
        config_path = Path(config_path)
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        base = config_path.parent
        procs = {}
        for side in ("src", "tgt"):
            morf_path = cls._resolve(base, cfg.get(f"{side}_morfessor"))
            seg = MorphSegmenter.load(morf_path) if morf_path else None
            procs[side] = LangProcessor(cls._resolve(base, cfg[f"{side}_sp_model"]), seg)
        return cls(procs["src"], procs["tgt"], cfg)

    @classmethod
    def from_data_dir(cls, data_dir: str | Path) -> "HybridTokenizer":
        """Build from a preprocessing output dir (hybrid, BPE-only or Morfessor-only)."""
        data_dir = Path(data_dir)
        if (data_dir / "hybrid_config.json").exists():
            return cls.from_config(data_dir / "hybrid_config.json")
        meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))

        def fix(p):  # metadata from Colab stores paths relative to the old cwd
            p = Path(p)
            return p if p.exists() else data_dir / p.name

        src = LangProcessor(fix(meta["bpe_en_model"]))
        if meta.get("use_morfessor"):
            with open(fix(meta["morfessor_model"]), "rb") as f:
                legacy = LegacyMorfessorSegmenter(pickle.load(f))
            tgt = LangProcessor(fix(meta["bpe_sw_model"]), legacy, reversible=False)
            kind = "morfessor_only_legacy"
        else:
            tgt = LangProcessor(fix(meta["bpe_sw_model"]))
            kind = "bpe_only"
        return cls(src, tgt, {"segmentation": kind, "data_dir": str(data_dir)})

    @classmethod
    def load(cls, spec: str | Path) -> "HybridTokenizer":
        """Accepts a hybrid_config.json path or a preprocessing data directory."""
        spec = Path(spec)
        return cls.from_config(spec) if spec.is_file() else cls.from_data_dir(spec)
