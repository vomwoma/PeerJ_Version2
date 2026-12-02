"""
Statistics for comparing NMT systems across multiple independent training runs.

Two sources of randomness matter when claiming "system A beats system B":

  1. *Training randomness*: initialisation, dropout and batch order (the seed).
     One run per system cannot separate a real improvement from a lucky seed
     (Clark et al., 2011; Reimers & Gurevych, 2017).
  2. *Test-set sampling*: a different sample of test sentences would give
     different scores (Koehn, 2004).

This module covers both:

  * ``summarize``                  mean, std, 95% t-interval over seeds
  * ``compare_seed_scores``        Welch t-test, paired t-test (same seed set),
                                   exact permutation tests, Hedges' g
  * ``compare_to_constant``        seeds of one system vs a deterministic system
                                   (e.g. a pretrained NLLB-200 / M2M-100 score)
  * ``multi_seed_bootstrap``       paired bootstrap over test sentences where
                                   each resample is scored with every seed and
                                   averaged per system (Clark et al., 2011), so
                                   the CI reflects test sampling *and* averages
                                   out seed noise
  * ``holm``                       Holm-Bonferroni correction for the family of
                                   comparisons (several configs x metrics x test sets)
  * ``seeds_needed``               seeds required to detect a given difference

Decision rule used by multi_seed_runs.py: "A > B" is reported as significant
only if the Holm-adjusted seed-level p-value < alpha AND the multi-seed bootstrap
95% CI of the delta excludes 0.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
# descriptive
# --------------------------------------------------------------------------- #
def summarize(scores: Sequence[float], confidence: float = 0.95) -> dict:
    x = np.asarray(scores, dtype=float)
    n = len(x)
    mean = float(x.mean()) if n else float("nan")
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    sem = sd / math.sqrt(n) if n > 1 else 0.0
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * sem) if n > 1 else float("nan")
    return {"n": n, "mean": round(mean, 3), "sd": round(sd, 3), "sem": round(sem, 3),
            "ci95": [round(mean - half, 3), round(mean + half, 3)] if n > 1 else None,
            "min": round(float(x.min()), 3) if n else None, "max": round(float(x.max()), 3) if n else None}


def hedges_g(a: Sequence[float], b: Sequence[float]) -> float:
    """Bias-corrected standardised mean difference (a - b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = math.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("inf") if a.mean() != b.mean() else 0.0
    j = 1 - 3 / (4 * (na + nb) - 9)
    return float(j * (a.mean() - b.mean()) / sp)


# --------------------------------------------------------------------------- #
# permutation tests (exact when feasible)
# --------------------------------------------------------------------------- #
def paired_permutation_test(diffs: Sequence[float], n_resamples: int = 100_000, seed: int = 0) -> float:
    """Two-sided sign-flip test on paired differences. Exact for n <= 20."""
    d = np.asarray(diffs, float)
    n = len(d)
    obs = abs(d.mean())
    if n <= 20:
        signs = np.array(list(itertools.product([1, -1], repeat=n)), dtype=float)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([1.0, -1.0], size=(n_resamples, n))
    null = np.abs((signs * d).mean(axis=1))
    return float(np.mean(null >= obs - 1e-12))


def unpaired_permutation_test(a: Sequence[float], b: Sequence[float], n_resamples: int = 100_000,
                              seed: int = 0) -> float:
    """Two-sided difference-in-means permutation test. Exact if <= 200k splits."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    na, n = len(a), len(a) + len(b)
    obs = abs(a.mean() - b.mean())
    if math.comb(n, na) <= 200_000:
        total = pooled.sum()
        sums = np.array([pooled[list(c)].sum() for c in itertools.combinations(range(n), na)])
        null = np.abs(sums / na - (total - sums) / (n - na))
    else:
        rng = np.random.default_rng(seed)
        null = np.empty(n_resamples)
        for i in range(n_resamples):
            p = rng.permutation(pooled)
            null[i] = abs(p[:na].mean() - p[na:].mean())
    return float(np.mean(null >= obs - 1e-12))


# --------------------------------------------------------------------------- #
# seed-level comparisons
# --------------------------------------------------------------------------- #
def compare_seed_scores(a: Dict[int, float], b: Dict[int, float]) -> dict:
    """Compare per-seed scores of system A and system B (dicts seed -> score).

    The paired tests are used only when both systems were trained with the same
    seeds; seed pairing removes shared variance such as the identical batch order.
    """
    va, vb = list(a.values()), list(b.values())
    out = {"delta_mean": round(float(np.mean(va) - np.mean(vb)), 3),
           "hedges_g": round(hedges_g(va, vb), 3)}
    if len(va) >= 2 and len(vb) >= 2:
        if np.var(va) == 0 and np.var(vb) == 0:
            out["welch_p"] = 0.0 if np.mean(va) != np.mean(vb) else 1.0
        else:
            out["welch_p"] = float(stats.ttest_ind(va, vb, equal_var=False).pvalue)
        out["perm_p"] = unpaired_permutation_test(va, vb)
    common = sorted(set(a) & set(b))
    if len(common) >= 2:
        d = np.array([a[s] - b[s] for s in common])
        out["paired_n"] = len(common)
        out["paired_delta_sd"] = round(float(d.std(ddof=1)), 3)
        # identical per-seed differences: the t statistic is undefined (0/0 or x/0), not "p = 0"
        out["paired_t_p"] = (float(stats.ttest_rel([a[s] for s in common], [b[s] for s in common]).pvalue)
                             if d.std() > 1e-3 else None)   # ~identical differences: t is meaningless
        out["paired_perm_p"] = paired_permutation_test(d)
        out["min_attainable_paired_perm_p"] = round(2 / 2 ** len(common), 4)
    # primary p-value: paired t if available (more powerful), else Welch
    if "paired_t_p" in out:
        out["p_primary"] = out["paired_t_p"]
        out["primary_test"] = ("paired t (matched seeds)" if out["paired_t_p"] is not None
                               else "paired t undefined (identical per-seed differences)")
    else:
        out["p_primary"] = out.get("welch_p")
        out["primary_test"] = "Welch t"
    return out


def compare_to_constant(a: Sequence[float], c: float) -> dict:
    """Seeds of a trained system vs one deterministic score (pretrained baseline)."""
    x = np.asarray(a, float)
    out = {"delta_mean": round(float(x.mean() - c), 3), "n": len(x)}
    if len(x) >= 2:
        out["p_primary"] = float(stats.ttest_1samp(x, c).pvalue) if x.std() > 1e-3 else None
        out["primary_test"] = ("one-sample t vs fixed baseline" if x.std() > 1e-3
                               else "one-sample t undefined (identical seed scores)")
        out["fraction_of_seeds_above"] = round(float(np.mean(x > c)), 3)
    return out


# --------------------------------------------------------------------------- #
# multi-seed paired bootstrap over test sentences (Clark et al., 2011)
# --------------------------------------------------------------------------- #
def multi_seed_bootstrap(hyps_a: List[Sequence[str]], hyps_b: List[Sequence[str]], refs: Sequence[str],
                         metric: str = "bleu", n_samples: int = 1000, seed: int = 12345) -> dict:
    """Bootstrap the delta of seed-averaged corpus scores.

    ``hyps_a`` / ``hyps_b`` are lists of hypothesis lists, one per seed (a
    deterministic baseline is a list with one element).  Each resample of test
    sentences is scored for every seed and averaged within each system.
    """
    from metrics import _StatScorer  # sacreBLEU sufficient statistics

    n = len(refs)
    rng = np.random.default_rng(seed)
    idx = [rng.integers(0, n, n) for _ in range(n_samples)]
    sa = [_StatScorer(metric, h, refs) for h in hyps_a]
    sb = [_StatScorer(metric, h, refs) for h in hyps_b]
    full = np.arange(n)
    obs = np.mean([s.score(full) for s in sa]) - np.mean([s.score(full) for s in sb])
    deltas = np.array([np.mean([s.score(i) for s in sa]) - np.mean([s.score(i) for s in sb]) for i in idx])
    if obs > 0:
        p = float(np.mean(deltas <= 0))
    elif obs < 0:
        p = float(np.mean(deltas >= 0))
    else:
        p = 1.0
    return {"delta": round(float(obs), 3),
            "ci95": [round(float(np.percentile(deltas, 2.5)), 3), round(float(np.percentile(deltas, 97.5)), 3)],
            "p_one_sided": round(max(p, 1 / n_samples), 4), "n_samples": n_samples,
            "seeds_a": len(hyps_a), "seeds_b": len(hyps_b)}


# --------------------------------------------------------------------------- #
# multiple comparisons & power
# --------------------------------------------------------------------------- #
def holm(pvalues: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm-Bonferroni adjusted p-values (controls family-wise error rate)."""
    items = [(k, p) for k, p in pvalues.items() if p is not None and not math.isnan(p)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adj, running = {}, 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adj[k] = running
    return {k: adj.get(k) for k in pvalues}


def seeds_needed(sd_diff: float, delta: float, alpha: float = 0.05, power: float = 0.8,
                 paired: bool = True, max_n: int = 200) -> Optional[int]:
    """Smallest number of seeds per system for a two-sided t-test to reach ``power``.

    ``sd_diff`` is the SD of paired seed differences (paired=True) or the
    per-system seed SD (paired=False).  Uses the noncentral t distribution.
    """
    if delta == 0 or sd_diff <= 0 or math.isnan(sd_diff):
        return None
    for n in range(2, max_n + 1):
        if paired:
            df, ncp = n - 1, abs(delta) / (sd_diff / math.sqrt(n))
        else:
            df, ncp = 2 * n - 2, abs(delta) / (sd_diff * math.sqrt(2 / n))
        tcrit = stats.t.ppf(1 - alpha / 2, df)
        pw = 1 - stats.nct.cdf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp)
        if pw >= power:
            return n
    return None


def tost(a_scores, b_scores=None, margin: float = 0.5, constant: float = None) -> dict:
    """Two one-sided tests (TOST) for equivalence within +/- margin.

    Paired over matched seeds (a_scores, b_scores: {seed: score}) or, with `constant`, one-sample
    against a fixed baseline (a_scores: list).  Equivalence is shown when p_tost < alpha, i.e. the
    (1 - 2 alpha) CI of the difference lies inside (-margin, +margin).  Needs >= 2 runs.
    """
    import numpy as np
    from scipy import stats
    if constant is not None:
        d = np.asarray(list(a_scores), dtype=float) - float(constant)
    else:
        common = sorted(set(a_scores) & set(b_scores))
        d = np.asarray([a_scores[s] - b_scores[s] for s in common], dtype=float)
    n = len(d)
    if n < 2 or d.std(ddof=1) <= 1e-3:
        return {"n": n, "p_tost": None, "margin": margin}
    se = d.std(ddof=1) / np.sqrt(n)
    p_low = 1 - stats.t.cdf((d.mean() + margin) / se, n - 1)     # H0: delta <= -margin
    p_high = stats.t.cdf((d.mean() - margin) / se, n - 1)        # H0: delta >= +margin
    return {"n": n, "delta": round(float(d.mean()), 3), "margin": margin,
            "p_tost": round(float(max(p_low, p_high)), 4)}
