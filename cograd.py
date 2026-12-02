"""
CoGrad (Yang et al., 2023, "Gradient Coordination for Quantifying and Maximizing Knowledge
Transference in Multi-Task Learning", Alibaba; arXiv:2303.05847) adapted to NMT fine-tuning.

The paper (multi-task recommendation) measures transfer from task j to task i as the drop in L_i
caused by a step along task j's gradient, Delta L_{j->i} ~ gamma_j g_i^T g_j (Eq. 6), and adds the
gradient of that quantity to each task's gradient (Eq. 10):

    g_hat_i = g_i - sum_{j != i} gamma_j H_i g_j                                   (Eq. 10)

with the Hessian-vector product approximated element-wise (Eq. 11):

    H_i g_j ~ lambda * g_i (.) g_i (.) g_j                                         (Eq. 11)

and the shared parameters updated with sum_i w_i g_hat_i (Alg. 1, line 11); task-specific
parameters keep their own gradient.

Adaptation to an encoder-decoder translation model
--------------------------------------------------
* Tasks (all share every transformer weight; there are no task-specific towers):
    mt   English -> Swahili on the parallel training pairs (the target task)
    rev  Swahili -> English on the same pairs (bidirectional training)
    dae  Swahili denoising: noised Swahili (word dropout + local shuffle) -> clean Swahili, with
         the Swahili side tokenised exactly like the mt targets (so, for the morph variant, the
         decoder practises the new morph tokens on extra Swahili text)
* The modulation is applied to the transformer body.  The 256k-row shared embedding matrix (input
  embeddings and output projection) gets the plain weighted sum of task gradients: keeping one
  copy of it per task would cost ~1 GB of GPU memory each for no clear benefit.
* lambda: the paper fixes lambda = 1.  Transformer gradients are ~1e-4..1e-2 per element, so
  g (.) g (.) g is ~1e-6 of g and Eq. 10 would be a no-op.  `norm="fisher"` sets lambda per tensor
  to 1 / mean(g_i^2), i.e. it treats g_i^2 as a diagonal empirical-Fisher estimate of the Hessian
  scaled to unit mean; gamma is then dimensionless (0.01-0.2).  `norm="raw"` is the paper's lambda = 1.
* gamma = 0 gives plain multi-task learning with summed gradients (the ablation control).
"""

from __future__ import annotations

import random
from typing import List, Sequence

TASKS = ("mt", "rev", "dae")


def parse_tasks(spec: str) -> List[str]:
    tasks = [t.strip() for t in spec.split(",") if t.strip()]
    bad = [t for t in tasks if t not in TASKS]
    if bad or not tasks or tasks[0] != "mt":
        raise ValueError(f"--cograd-tasks must start with mt and use {TASKS}; got {spec!r}")
    return tasks


def parse_weights(spec: str, n: int) -> List[float]:
    w = [float(x) for x in spec.split(",")] if spec else [1.0] * n
    if len(w) != n:
        raise ValueError(f"--cograd-weights needs {n} values, got {spec!r}")
    return w


def cograd_combine(grads: Sequence, weights: Sequence[float], gamma: float, norm: str = "fisher",
                   eps: float = 1e-20):
    """sum_i w_i * (g_i - gamma * sum_{j!=i} lambda_i g_i (.) g_i (.) g_j)  for one parameter tensor.

    Works for torch tensors and numpy arrays (element-wise arithmetic only)."""
    T = len(grads)
    total = None
    for i in range(T):
        g_i = grads[i]
        if gamma and T > 1:
            sq = g_i * g_i
            lam = 1.0 / (float(sq.mean()) + eps) if norm == "fisher" else 1.0
            others = None
            for j in range(T):
                if j != i:
                    others = grads[j] if others is None else others + grads[j]
            g_i = g_i - (gamma * lam) * sq * others
        term = weights[i] * g_i
        total = term if total is None else total + term
    return total


def noise_swahili(text: str, rng: random.Random, drop: float = 0.1, shuffle_k: float = 3.0) -> str:
    """Denoising-task input: drop each word with probability `drop` (keeping at least one) and
    shuffle locally (each word moves at most ~shuffle_k positions)."""
    words = text.split()
    if not words:
        return text
    kept = [w for w in words if rng.random() >= drop] or [rng.choice(words)]
    keys = [i + rng.uniform(0, shuffle_k) for i in range(len(kept))]
    return " ".join(w for _, w in sorted(zip(keys, kept), key=lambda x: x[0]))
