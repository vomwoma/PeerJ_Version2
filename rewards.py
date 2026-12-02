"""
Sentence-level rewards for reward-based fine-tuning, all scaled to [0, 1].

A reward spec is a weighted sum of terms, e.g. ``chrf``, ``chrf+labse`` (equal
weights) or ``0.7*chrf+0.3*labse``.

  term   needs reference?  what it is
  -----  ----------------  -----------------------------------------------------------
  chrf   yes               sentence chrF++ / 100 (sacreBLEU)
  bleu   yes               sentence BLEU (effective order) / 100
  labse  no                cosine(LaBSE(source), LaBSE(hypothesis)), clipped to [0, 1];
                           a cross-lingual adequacy signal (as in the GRPO-for-NLLB
                           work that mixes LaBSE with COMET-Kiwi)
  comet  yes               COMET-22 (Unbabel/wmt22-comet-da); needs `pip install unbabel-comet`
  kiwi   no                COMET-Kiwi QE (Unbabel/wmt22-cometkiwi-da, gated on HF)
  rt     no                round-trip consistency: the hypothesis is translated back to English
                           with a frozen, independent model (off-the-shelf NLLB-600M by default)
                           and scored with chrF++ against the English source. Needs no reference,
                           so RL can train on monolingual English (Swahili morphology only gets
                           partial credit through character n-grams of the back-translation).

Copy guard: reference-free terms can be gamed by leaving the output in English (a copied source
back-translates perfectly and is close to it in LaBSE space). When a reference-free term is used,
the whole reward is multiplied by a penalty that falls from 1 to 0 as chrF++(hypothesis, source)
rises from 0.40 to 0.70 (genuine Swahili output scores ~0.1-0.3 against its English source; names
and numbers account for the overlap).

Items without a reference (monolingual sources) get only the reference-free terms, re-weighted to
sum to 1.

Reference-free terms (labse, kiwi) can be gamed (e.g. copying the source scores
well on LaBSE), so they are best mixed with a reference-based term.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

REF_BASED = {"chrf", "bleu", "comet"}
REF_FREE = {"labse", "kiwi", "rt"}
RT_MODEL = "facebook/nllb-200-distilled-600M"
TERMS = REF_BASED | REF_FREE


def parse_reward(spec: str) -> List[Tuple[float, str]]:
    terms = []
    for part in spec.replace(" ", "").split("+"):
        if not part:
            continue
        m = re.fullmatch(r"(?:([0-9.]+)\*)?([a-z]+)", part)
        if not m or m.group(2) not in TERMS:
            raise ValueError(f"bad reward term {part!r} in {spec!r}; terms: {sorted(TERMS)}")
        terms.append((float(m.group(1)) if m.group(1) else None, m.group(2)))
    if not terms:
        raise ValueError("empty reward spec")
    if all(w is None for w, _ in terms):
        terms = [(1.0 / len(terms), n) for _, n in terms]
    elif any(w is None for w, _ in terms):
        raise ValueError(f"give weights for all terms or none: {spec!r}")
    return terms


class RewardFn:
    def __init__(self, spec: str, device: str = "cuda", rt_model: str = RT_MODEL, copy_guard: bool = True):
        self.spec = spec
        self.rt_model_id = rt_model
        self._rt = None
        self._rt_cache: Dict[tuple, float] = {}
        self.terms = parse_reward(spec)
        self.names = {n for _, n in self.terms}
        self.device = device
        self._labse = None
        self._comet: Dict[str, object] = {}
        self._src_cache: Dict[str, object] = {}
        from sacrebleu.metrics import BLEU, CHRF
        self._chrf = CHRF(word_order=2)
        self._bleu = BLEU(effective_order=True)
        self.copy_guard = copy_guard and any(n in REF_FREE for _, n in self.terms)

    @property
    def reference_free_part(self) -> List[Tuple[float, str]]:
        """Reference-free terms, re-weighted to sum to 1."""
        free = [(w, n) for w, n in self.terms if n in REF_FREE]
        tot = sum(w for w, _ in free)
        return [(w / tot, n) for w, n in free] if tot > 0 else []

    @staticmethod
    def copy_penalty(chrf_hyp_src: float) -> float:
        return max(0.0, min(1.0, 1.0 - (chrf_hyp_src - 0.40) / 0.30))

    def _rt_scores(self, srcs: Sequence[str], hyps: Sequence[str]) -> List[float]:
        """chrF++(back-translation of hyp into English, English source) / 100."""
        import torch
        todo = [i for i, (s, h) in enumerate(zip(srcs, hyps)) if h.strip() and (s, h) not in self._rt_cache]
        if todo:
            if self._rt is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                tok = AutoTokenizer.from_pretrained(self.rt_model_id)
                tok.src_lang = "swh_Latn"
                kw = {"dtype": torch.bfloat16} if self.device != "cpu" else {}
                try:
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(self.rt_model_id, **kw)
                except TypeError:
                    mdl = AutoModelForSeq2SeqLM.from_pretrained(
                        self.rt_model_id, **({"torch_dtype": torch.bfloat16} if kw else {}))
                self._rt = (tok, mdl.to(self.device).eval(), tok.convert_tokens_to_ids("eng_Latn"))
            tok, mdl, eng = self._rt
            order = sorted(todo, key=lambda i: len(hyps[i]))
            for k in range(0, len(order), 64):
                ids = order[k:k + 64]
                enc = tok([hyps[i] for i in ids], return_tensors="pt", padding=True, truncation=True,
                          max_length=200).to(self.device)
                with torch.no_grad():
                    out = mdl.generate(**enc, forced_bos_token_id=eng, num_beams=1, do_sample=False,
                                       max_new_tokens=min(200, int(1.5 * enc["input_ids"].shape[1]) + 10))
                for i, back in zip(ids, tok.batch_decode(out, skip_special_tokens=True)):
                    self._rt_cache[(srcs[i], hyps[i])] = self._chrf.sentence_score(back, [srcs[i]]).score / 100.0
            if len(self._rt_cache) > 200000:
                self._rt_cache.clear()
                return self._rt_scores(srcs, hyps)
        return [self._rt_cache.get((s, h), 0.0) if h.strip() else 0.0 for s, h in zip(srcs, hyps)]

    # ------------------------------------------------------------------ #
    def chrf(self, hyp: str, ref: str) -> float:
        return self._chrf.sentence_score(hyp, [ref]).score / 100.0 if hyp.strip() else 0.0

    def _labse_scores(self, srcs: Sequence[str], hyps: Sequence[str]) -> List[float]:
        import torch
        if self._labse is None:
            from sentence_transformers import SentenceTransformer
            self._labse = SentenceTransformer("sentence-transformers/LaBSE", device=self.device)
            if self.device != "cpu":
                self._labse.half()
        new_src = [s for s in dict.fromkeys(srcs) if s not in self._src_cache]
        if new_src:
            emb = self._labse.encode(new_src, batch_size=64, convert_to_tensor=True, normalize_embeddings=True,
                                     show_progress_bar=False)
            for s, e in zip(new_src, emb):
                self._src_cache[s] = e
            if len(self._src_cache) > 50000:
                self._src_cache.clear()
        h = self._labse.encode([x if x.strip() else "." for x in hyps], batch_size=64, convert_to_tensor=True,
                               normalize_embeddings=True, show_progress_bar=False)
        s = torch.stack([self._src_cache[x] for x in srcs])
        cos = (s.float() * h.float()).sum(-1).clamp(0, 1).tolist()
        return [c if hyp.strip() else 0.0 for c, hyp in zip(cos, hyps)]

    def _comet_scores(self, kind: str, srcs, hyps, refs) -> List[float]:
        name = "Unbabel/wmt22-comet-da" if kind == "comet" else "Unbabel/wmt22-cometkiwi-da"
        if kind not in self._comet:
            try:
                from comet import download_model, load_from_checkpoint
            except ImportError as e:
                raise RuntimeError(f"reward term {kind!r} needs `pip install unbabel-comet`") from e
            self._comet[kind] = load_from_checkpoint(download_model(name))
        model = self._comet[kind]
        data = [{"src": s, "mt": h} if kind == "kiwi" else {"src": s, "mt": h, "ref": r}
                for s, h, r in zip(srcs, hyps, refs)]
        out = model.predict(data, batch_size=64, gpus=1 if self.device != "cpu" else 0, progress_bar=False)
        return [max(0.0, min(1.0, float(x))) for x in out.scores]

    # ------------------------------------------------------------------ #
    def __call__(self, srcs: Sequence[str], hyps: Sequence[str], refs: Sequence[Optional[str]],
                 terms: Sequence[Tuple[float, str]] = None) -> List[float]:
        """Rewards in [0, 1]; an item whose reference is None gets the reference-free terms only."""
        terms = list(terms or self.terms)
        n = len(hyps)
        missing = [i for i, r in enumerate(refs) if r is None]
        if missing:
            free = self.reference_free_part
            if not free:
                raise ValueError(f"reward {self.spec!r} has no reference-free term for monolingual sources")
            with_ref = [i for i in range(n) if refs[i] is not None]
            out = [0.0] * n
            if with_ref:
                part = self([srcs[i] for i in with_ref], [hyps[i] for i in with_ref], [refs[i] for i in with_ref], terms)
                for i, v in zip(with_ref, part):
                    out[i] = v
            part = self([srcs[i] for i in missing], [hyps[i] for i in missing], [""] * len(missing), free)
            for i, v in zip(missing, part):
                out[i] = v
            return out
        total = [0.0] * n
        for w, name in terms:
            if name == "chrf":
                vals = [self.chrf(h, r) for h, r in zip(hyps, refs)]
            elif name == "bleu":
                vals = [self._bleu.sentence_score(h, [r]).score / 100.0 if h.strip() else 0.0
                        for h, r in zip(hyps, refs)]
            elif name == "labse":
                vals = self._labse_scores(srcs, hyps)
            elif name == "rt":
                vals = self._rt_scores(srcs, hyps)
            else:
                vals = self._comet_scores(name, srcs, hyps, refs)
            total = [t + w * v for t, v in zip(total, vals)]
        if self.copy_guard:
            total = [t * self.copy_penalty(self.chrf(h, s)) for t, h, s in zip(total, hyps, srcs)]
        return total
