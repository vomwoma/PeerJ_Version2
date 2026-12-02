"""
Reward-based fine-tuning methods for the RL ablation (method logic without torch), plus the
names/defaults of the gradient-free GA methods implemented in ga_optimize.py.

Every method starts from the same SFT checkpoint, samples K translations per source
sentence, scores them with a sentence-level reward (rewards.py) and turns the
scores into a training signal.  Methods differ only in that last step:

  name     family                 signal per source                          reference
  -------  ---------------------  -----------------------------------------  -------------------------------
  mrt      expected risk          sum_k Q_k (1 - r_k), Q = softmax(a*mean    Shen et al. 2016; Edunov et al.
                                  log p) over K samples + greedy              2018 (MLE anchor)
  scst     REINFORCE              A_k = r_k - r(greedy)                      Rennie et al. 2017
  rloo     REINFORCE              A_k = r_k - mean_{j!=k} r_j                Ahmadian et al. 2024
  grpo     group-relative PG      A_k = (r_k - mean) / std, KL to SFT        Shao et al. 2024 (DeepSeekMath)
  drgrpo   group-relative PG      A_k = r_k - mean, constant length norm,   Liu et al. 2025 (Dr. GRPO)
                                  no KL
  rtgrpo   group-relative PG      GRPO (+ zero-spread groups dropped) with   round-trip consistency RL for
                                  reward 0.5*round-trip chrF++ + 0.25*LaBSE  low-resource NMT (2026); the
                                  + 0.25*chrF++; half of each batch is       reference-free part lets RL
                                  monolingual English (reference-free part   train on new English text
                                  only), copy guard against English output
  dapo     group-relative PG      std-normalised A, token-level loss,       Yu et al. 2025 (DAPO)
                                  no KL, groups with zero reward spread
                                  dropped (dynamic sampling)
  dpo      preference (online)    best vs worst sample, DPO loss vs SFT     Rafailov et al. 2023; Guo et al.
                                  reference model                            2024 (online DPO)
  cpo      preference             best vs worst of {samples, reference},     Xu et al. 2024 (CPO / ALMA-R)
                                  reference-free DPO + NLL on the winner
  mbr      self-distillation      NLL on the MBR choice among samples        Finkelstein et al. 2024
                                  (chrF++ utility; no reference needed)      (MBR fine-tuning)
  raft     best-of-K distill.     NLL on the highest-reward sample           Dong et al. 2023 (RAFT);
                                                                             Gulcehre et al. 2023 (ReST)

Generation and the update use the same weights (one gradient step per batch of
samples), so PPO-style ratio clipping would be inactive and is not used; GRPO/DAPO
here are their on-policy (num_iterations = 1) forms, as in TRL's default.

A method is given as a spec string: ``name`` or ``name:key=value,key=value``, e.g.
``grpo``, ``grpo:kl=0``, ``grpo:reward=0.5*chrf+0.5*labse``, ``dpo:beta=0.2,k=12``.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional, Sequence

COMMON = {"k": 8, "greedy": 0, "temp": 1.0, "top_p": 1.0, "mle": 0.0, "kl": 0.0, "reward": None, "lr": None,
          "mono": 0.0}   # mono = share of each batch drawn from monolingual English (--mono-src)
METHODS: Dict[str, dict] = {
    "mrt":    {"k": 4, "greedy": 1, "top_p": 0.95, "alpha": 1.0, "mle": 0.2},
    "scst":   {"k": 4, "greedy": 1, "agg": "sum"},
    "rloo":   {"agg": "sum"},
    "grpo":   {"std": 1, "agg": "seq", "kl": 0.04},
    "drgrpo": {"std": 0, "agg": "const", "kl": 0.0},
    "dapo":   {"std": 1, "agg": "token", "kl": 0.0, "dyn": 1},
    # round-trip GRPO: reference-free reward on monolingual English + chrF++ anchor on parallel pairs
    "rtgrpo": {"std": 1, "agg": "seq", "kl": 0.04, "dyn": 1, "reward": "0.5*rt+0.25*labse+0.25*chrf",
               "mono": 0.5},
    "dpo":    {"beta": 0.1, "margin": 0.0},
    "cpo":    {"beta": 0.1, "margin": 0.0, "with_ref": 1},
    "mbr":    {"select": "mbr", "mle": 0.0},
    "raft":   {"select": "reward", "mle": 0.0},
}
# Gradient-free counterparts (ga_optimize.py): genetic algorithms over a compact genome, no gradients,
# no token log-probabilities, no per-sample reward; fitness = corpus-level score on a GA-only data split.
GA_COMMON = {"pop": 16, "gens": 30, "elite": 2, "tourn": 3, "cx": 0.7, "fit_n": 128, "fit": "0.5*bleu+0.5*chrf",
             "decay": 0.97, "hall": 6, "budget_min": None}
GA_METHODS: Dict[str, dict] = {
    # layer-wise scaling of the fine-tuning task vector: theta = theta_base + alpha_layer * (theta_sft - theta_base)
    "ga-tv": {"sigma": 0.1, "init_sigma": 0.15, "rate": 0.3, "lo": 0.0, "hi": 2.0, "blend": 0.3},
    # evolution of additive offsets to every LayerNorm gain/bias (mutation applied per tensor block)
    "ga-ln": {"sigma": 0.005, "init_sigma": 0.005, "rate": 0.25},
}
DISPLAY = {"ga-tv": "GA-TV", "ga-ln": "GA-LN", "rtgrpo": "RT-GRPO", "mrt": "MRT", "scst": "SCST", "rloo": "RLOO", "grpo": "GRPO", "drgrpo": "Dr.GRPO", "dapo": "DAPO",
           "dpo": "DPO", "cpo": "CPO", "mbr": "MBR-FT", "raft": "RAFT"}
PG_METHODS = ("scst", "rloo", "grpo", "drgrpo", "dapo", "rtgrpo")
DESCRIPTION = {
    "ga-tv": "genetic algorithm over layer-wise task-vector scales (gradient-free)",
    "ga-ln": "genetic algorithm over LayerNorm gain/bias offsets (gradient-free)",
    "mrt": "minimum risk training (expected risk over samples + greedy)",
    "scst": "REINFORCE with the greedy translation as baseline",
    "rloo": "REINFORCE with leave-one-out baseline",
    "grpo": "group-normalised advantages + KL to the SFT model",
    "rtgrpo": "GRPO with a round-trip + LaBSE + chrF++ reward, half the sources monolingual English",
    "drgrpo": "GRPO without std / length normalisation, no KL",
    "dapo": "token-level GRPO, no KL, zero-spread groups dropped",
    "dpo": "online DPO on best-vs-worst sample",
    "cpo": "contrastive preference optimisation (reference-free DPO + NLL)",
    "mbr": "fine-tune on MBR-selected sample (self-distillation)",
    "raft": "fine-tune on best-of-K sample by reward",
}


def _cast(v: str):
    if re.fullmatch(r"[+-]?\d+", v):
        return int(v)
    try:
        return float(v)
    except ValueError:
        return v


def parse_method(spec: str) -> dict:
    """``'grpo:kl=0,k=12'`` -> {'name': 'grpo', 'spec': ..., 'params': {...defaults + overrides}}."""
    spec = spec.strip()
    name, _, rest = spec.partition(":")
    name = name.lower()
    if name in GA_METHODS:
        params = {**GA_COMMON, **GA_METHODS[name]}
    elif name in METHODS:
        params = {**COMMON, **METHODS[name]}
    else:
        raise ValueError(f"unknown method {name!r}; RL: {sorted(METHODS)}; GA: {sorted(GA_METHODS)}")
    overrides = {}
    if rest:
        for kv in rest.split(","):
            if not kv.strip():
                continue
            k, eq, v = kv.partition("=")
            if not eq:
                raise ValueError(f"bad option {kv!r} in {spec!r} (expected key=value)")
            k = k.strip()
            if k not in params:
                raise ValueError(f"option {k!r} does not apply to {name}; options: {sorted(params)}")
            overrides[k] = _cast(v.strip())
    params.update(overrides)
    return {"name": name, "spec": spec, "params": params, "overrides": overrides}


def is_ga(spec: str) -> bool:
    return spec.strip().split(":", 1)[0].lower() in GA_METHODS


def method_label(spec: str) -> str:
    """Display label, e.g. 'GRPO', 'GRPO[kl=0]'."""
    m = parse_method(spec)
    base = DISPLAY[m["name"]]
    if not m["overrides"]:
        return base
    return base + "[" + ",".join(f"{k}={v}" for k, v in m["overrides"].items()) + "]"


def method_dir(spec: str) -> str:
    """Filesystem-safe directory name for a spec."""
    return re.sub(r"[^A-Za-z0-9.+-]+", "_", spec.strip().replace(":", "__").replace("=", "-").replace("*", "x"))


def needs_reference_model(params: dict, name: str) -> bool:
    return name == "dpo" or float(params.get("kl") or 0) > 0


# --------------------------------------------------------------------------- #
# advantages / selection (pure python, unit-tested)
# --------------------------------------------------------------------------- #
def advantages(name: str, rewards: Sequence[float], params: dict,
               greedy_reward: Optional[float] = None) -> Optional[List[float]]:
    """Per-sample advantages for the policy-gradient methods; None = skip this group."""
    r = [float(x) for x in rewards]
    K = len(r)
    if K == 0:
        return None
    mean = sum(r) / K
    if name == "scst":
        if greedy_reward is None:
            raise ValueError("scst needs the greedy reward (greedy=1)")
        return [x - greedy_reward for x in r]
    if name == "rloo":
        if K < 2:
            return None
        tot = sum(r)
        return [x - (tot - x) / (K - 1) for x in r]
    if name in ("grpo", "drgrpo", "dapo", "rtgrpo"):
        std = math.sqrt(sum((x - mean) ** 2 for x in r) / (K - 1)) if K > 1 else 0.0
        if params.get("dyn") and std < 1e-6:
            return None
        if params.get("std"):
            return [(x - mean) / (std + 1e-4) for x in r]
        return [x - mean for x in r]
    raise ValueError(f"{name} is not a policy-gradient method")


def token_weights(agg: str, lengths: Sequence[int], cap: int) -> List[float]:
    """Weight applied to every token of sequence k when summing the per-token objective.

    seq   : mean over tokens, then over sequences (original GRPO)
    token : mean over all tokens of the group (DAPO)
    const : sum / (K * generation budget) (Dr. GRPO)
    sum   : sequence sum, mean over sequences (REINFORCE / RLOO)
    """
    K = len(lengths)
    if agg == "seq":
        return [1.0 / (K * max(n, 1)) for n in lengths]
    if agg == "token":
        tot = max(sum(lengths), 1)
        return [1.0 / tot] * K
    if agg == "const":
        return [1.0 / (K * max(cap, 1))] * K
    if agg == "sum":
        return [1.0 / K] * K
    raise ValueError(f"unknown aggregation {agg!r}")


def preference_pair(rewards: Sequence[float], margin: float = 0.0):
    """(winner, loser) indices for DPO/CPO, or None if the rewards do not separate them."""
    if len(rewards) < 2:
        return None
    w = max(range(len(rewards)), key=lambda i: rewards[i])
    l = min(range(len(rewards)), key=lambda i: rewards[i])
    if rewards[w] - rewards[l] <= margin:
        return None
    return w, l


def mbr_select(cands: Sequence[str], utility) -> int:
    """Index of the candidate with the highest mean utility against the others."""
    n = len(cands)
    if n == 1:
        return 0
    best, best_u = 0, -1e9
    cache: Dict[tuple, float] = {}
    for i in range(n):
        u = 0.0
        for j in range(n):
            if i == j:
                continue
            key = (cands[i], cands[j])
            if key not in cache:
                cache[key] = utility(cands[i], cands[j])
            u += cache[key]
        if u > best_u:
            best, best_u = i, u
    return best
