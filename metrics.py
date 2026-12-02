"""
Shared MT scoring: BLEU, chrF++, spBLEU (FLORES-200 SPM), optional COMET,
and paired bootstrap resampling for significance.

Differences from evaluate.py that matter for trustworthy numbers:
  * every test sentence is scored -- empty hypotheses are kept (evaluate.py drops
    pairs whose hypothesis is empty, which silently removes the hardest items and
    can inflate BLEU far above chrF)
  * scoring is on detokenised surface text against the *raw* reference, so
    numbers are comparable across BPE, Morfessor, hybrid, NLLB-200 and M2M-100
  * the sacreBLEU signature is stored with every score
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from sacrebleu.metrics import BLEU, CHRF


def _bleu():
    return BLEU()


def _chrfpp():
    return CHRF(word_order=2)


def _spbleu():
    return BLEU(tokenize="flores200")


METRIC_FACTORIES = {"bleu": _bleu, "chrf++": _chrfpp, "spbleu": _spbleu}


def score_corpus(hyps: Sequence[str], refs: Sequence[str], srcs: Optional[Sequence[str]] = None,
                 spbleu: bool = True, comet: bool = False, extra: bool = False,
                 comet_model: str = "Unbabel/wmt22-comet-da", comet_batch_size: int = 32) -> dict:
    if len(hyps) != len(refs):
        raise ValueError(f"{len(hyps)} hypotheses vs {len(refs)} references")
    hyps = [h if h is not None else "" for h in hyps]
    bleu_m = _bleu()
    bleu = bleu_m.corpus_score(hyps, [refs])
    chrf_m = _chrfpp()
    chrf = chrf_m.corpus_score(hyps, [refs])
    res = {
        "n": len(hyps),
        "empty_hyps": sum(1 for h in hyps if not h.strip()),
        "bleu": round(bleu.score, 2),
        "chrf++": round(chrf.score, 2),
        "len_ratio": round(bleu.sys_len / max(bleu.ref_len, 1), 3),
        "bleu_signature": str(bleu_m.get_signature()),
        "chrf_signature": str(chrf_m.get_signature()),
    }
    if spbleu:
        try:  # needs a one-off download of the FLORES-200 SentencePiece model
            sp_m = _spbleu()
            res["spbleu"] = round(sp_m.corpus_score(hyps, [refs]).score, 2)
        except Exception as e:  # noqa: BLE001
            res["spbleu"] = None
            res["spbleu_error"] = str(e)[:200]
    if extra:
        res["bleu_nltk"] = round(nltk_corpus_bleu(hyps, refs), 2)
        res["meteor"] = round(100 * float(np.mean(meteor_sentence_scores(hyps, refs))), 2)
    if comet:
        if srcs is None:
            raise ValueError("COMET needs source sentences")
        res["comet"] = comet_score(srcs, hyps, refs, comet_model, comet_batch_size)
    return res


# --------------------------------------------------------------------------- #
# NLTK BLEU and METEOR
# --------------------------------------------------------------------------- #
def _tok13a(s: str):
    """sacreBLEU's 13a tokenisation, so every metric sees identical word tokens."""
    from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a
    global _T13A
    try:
        tok = _T13A
    except NameError:
        tok = _T13A = Tokenizer13a()
    return tok(s.strip()).split()


def nltk_corpus_bleu(hyps: Sequence[str], refs: Sequence[str]) -> float:
    """Corpus BLEU-4 from NLTK (13a tokens, case-sensitive, smoothing method 1).

    Reported alongside sacreBLEU to show the effect of implementation choices;
    sacreBLEU (with its signature) is the number to cite.
    """
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
    return 100 * corpus_bleu([[_tok13a(r)] for r in refs], [_tok13a(h) for h in hyps],
                             smoothing_function=SmoothingFunction().method1)


class _NoSynonyms:  # METEOR's WordNet module is English-only: disable it for Swahili
    def synsets(self, *args, **kwargs):
        return []


class _NoStem:      # Porter stemming is English-only: disable it for Swahili
    def stem(self, word):
        return word


def meteor_sentence_scores(hyps: Sequence[str], refs: Sequence[str]) -> list:
    """Sentence METEOR (NLTK; alpha=0.9, beta=3, gamma=0.5) with exact matching only.

    NLTK's stem and synonym stages use the English Porter stemmer and English
    WordNet, which are wrong for Swahili, so both are disabled.  The corpus
    score is the mean of sentence scores (as in HF `evaluate`).
    """
    from nltk.translate.meteor_score import meteor_score
    out = []
    for h, r in zip(hyps, refs):
        ht, rt = _tok13a(h), _tok13a(r)
        out.append(meteor_score([rt], ht, stemmer=_NoStem(), wordnet=_NoSynonyms()) if ht and rt else 0.0)
    return out


_COMET_CACHE = {}


def comet_score(srcs, hyps, refs, model_name="Unbabel/wmt22-comet-da", batch_size=32):
    try:
        import torch
        from comet import download_model, load_from_checkpoint
    except ImportError:
        print("[comet] unbabel-comet not installed; skipping")
        return None
    if model_name not in _COMET_CACHE:
        _COMET_CACHE[model_name] = load_from_checkpoint(download_model(model_name))
    model = _COMET_CACHE[model_name]
    data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
    out = model.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0,
                        progress_bar=False)
    return round(float(out.system_score) * 100, 2)


# --------------------------------------------------------------------------- #
# paired bootstrap resampling (Koehn 2004)
# --------------------------------------------------------------------------- #
class _StatScorer:
    """Corpus metric computed from per-sentence sufficient statistics.

    Uses sacreBLEU's own per-sentence statistics (the same mechanism its
    --paired-bs implementation uses); falls back to full recomputation if the
    private API ever changes.
    """

    def __init__(self, metric_name: str, hyps: Sequence[str], refs: Sequence[str]):
        self.hyps, self.refs = list(hyps), list(refs)
        self.sentence = None
        if metric_name == "meteor":  # sentence-averaged metric: resample the sentence scores
            self.sentence = 100 * np.asarray(meteor_sentence_scores(self.hyps, self.refs), dtype=np.float64)
            return
        self.metric = METRIC_FACTORIES[metric_name]()
        try:
            stats = self.metric._extract_corpus_statistics(self.hyps, [self.refs])
            self.stats = np.asarray(stats, dtype=np.float64)
            self.fast = True
        except Exception:  # noqa: BLE001
            self.fast = False

    def score(self, idx: np.ndarray) -> float:
        if self.sentence is not None:
            return float(self.sentence[idx].mean())
        if self.fast:
            summed = self.stats[idx].sum(axis=0)
            summed = [int(x) if float(x).is_integer() else float(x) for x in summed]
            return float(self.metric._compute_score_from_stats(summed).score)
        h = [self.hyps[i] for i in idx]
        r = [self.refs[i] for i in idx]
        return float(self.metric.corpus_score(h, [r]).score)


def paired_bootstrap(systems: Dict[str, Sequence[str]], refs: Sequence[str], baseline: str,
                     metrics=("bleu", "chrf++"), n_samples: int = 1000, seed: int = 12345) -> dict:
    """Compare every system against ``baseline`` on identical resamples.

    Returns per system & metric: observed delta (system - baseline), 95% CI of
    the delta, and p = fraction of resamples whose delta has the opposite sign
    to the observed delta (or is zero), i.e. a one-sided paired bootstrap test.
    """
    n = len(refs)
    rng = np.random.default_rng(seed)
    samples = [rng.integers(0, n, n) for _ in range(n_samples)]
    full = np.arange(n)
    out = {}
    for metric in metrics:
        scorers = {name: _StatScorer(metric, hyps, refs) for name, hyps in systems.items()}
        base_full = scorers[baseline].score(full)
        base_s = np.array([scorers[baseline].score(s) for s in samples])
        for name, sc in scorers.items():
            if name == baseline:
                continue
            obs = sc.score(full) - base_full
            sys_s = np.array([sc.score(s) for s in samples])
            delta = sys_s - base_s
            if obs > 0:
                p = float(np.mean(delta <= 0))
            elif obs < 0:
                p = float(np.mean(delta >= 0))
            else:
                p = 1.0
            out.setdefault(name, {})[metric] = {
                "delta": round(obs, 2),
                "ci95": [round(float(np.percentile(delta, 2.5)), 2),
                         round(float(np.percentile(delta, 97.5)), 2)],
                "p_value": round(max(p, 1.0 / n_samples), 4),
            }
    return out
