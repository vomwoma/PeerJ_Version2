#!/usr/bin/env python
"""
Genetic-algorithm (GA) optimisation of a fine-tuned NLLB-200 / AfriNLLB model: the gradient-free
counterpart of the RL stage (nllb_train.py rl), run by nllb_experiments.py on the same SFT
checkpoints, seeds, test sets, metrics and statistics, so the two can be compared side by side.

Why it is a different technique (no shared machinery or data with RL)
---------------------------------------------------------------------
                         RL (nllb_train.py rl)                 GA (this script)
  search                 gradient descent on the policy        population search: selection,
                         (backpropagation through the model)   crossover, mutation; no gradients
  what changes           all non-embedding weights             a compact genome (below)
  signal                 per-sample sentence reward on         corpus-level fitness
                         sampled translations, token log-probs (0.5*BLEU + 0.5*chrF++) of greedy output
  training data          sampled TRAIN pairs                   none: a GA-only slice of the dev file
  model selection        dev[0 : rl_dev_size]                  GA-select slice, disjoint from RL's dev
  random numbers         seed                                  separate stream (seed + 7,000,003)

Both start from the same SFT checkpoint of the same seed (the shared starting point being
compared), neither reads the other's outputs, and neither sees a test set.

Genomes
-------
ga-tv  layer-wise task-vector scaling.  With Delta = theta_SFT - theta_base (what fine-tuning
       changed), each transformer layer l gets  theta_l = theta_base,l + alpha_l * Delta_l.
       The genome is alpha (one gene per encoder/decoder layer + the two final LayerNorms, ~26 genes;
       alpha = 1 everywhere reproduces the SFT model).  Embeddings stay at their SFT values (the
       morph variant's new rows have no base value).  Crossover: BLX-alpha blend; mutation: Gaussian.
ga-ln  additive offsets to every LayerNorm gain and bias (~1e5 genes).  Crossover: block-uniform
       (whole tensors from one parent); mutation: Gaussian on a random subset of tensors.

Algorithm
---------
Population P (default 16) seeded with the identity genome (= the SFT model) plus mutants.  Each
generation draws a fresh mini-batch of fit_n sentences from the GA-fitness slice and scores *every*
individual on it (noisy fitness, so elites cannot overfit one batch), keeps the elite, and fills
the rest by tournament selection, crossover and mutation; the mutation scale decays geometrically.
The best genome of each generation enters a hall of fame; the final model is the hall-of-fame member
(identity excluded, as for RL) with the best chrF++ on the GA-select slice.

Output (same layout as an RL run, read by nllb_experiments.py):
  OUT/best/      the optimised checkpoint (deleted by the orchestrator once its translations exist)
  OUT/done.json  init/best score on the GA-select slice, generation of the best, history, minutes
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
GA_RNG_OFFSET = 7_000_003


# --------------------------------------------------------------------------- #
# pure GA machinery (numpy only; unit-tested without a GPU)
# --------------------------------------------------------------------------- #
def parse_fitness(spec: str) -> List[Tuple[float, str]]:
    """'0.5*bleu+0.5*chrf' -> [(0.5, 'bleu'), (0.5, 'chrf')]; terms: bleu, chrf."""
    terms = []
    for part in str(spec).replace(" ", "").split("+"):
        m = re.fullmatch(r"(?:([0-9.]+)\*)?(bleu|chrf)", part)
        if not m:
            raise ValueError(f"bad fitness term {part!r} in {spec!r} (use bleu, chrf, e.g. 0.5*bleu+0.5*chrf)")
        terms.append((float(m.group(1)) if m.group(1) else None, m.group(2)))
    if all(w is None for w, _ in terms):
        terms = [(1.0 / len(terms), n) for _, n in terms]
    elif any(w is None for w, _ in terms):
        raise ValueError(f"give weights for all terms or none: {spec!r}")
    return terms


def ga_splits(n_dev: int, rl_dev_size: int, offset: int, fit_frac: float) -> Tuple[range, range]:
    """GA-fitness and GA-select index ranges inside the dev file, both disjoint from RL's dev[0:rl_dev_size]."""
    if offset < rl_dev_size:
        raise ValueError(f"--ga-offset {offset} overlaps the RL dev slice [0:{rl_dev_size}]")
    pool = n_dev - offset
    if pool < 200:
        raise ValueError(f"only {pool} dev sentences after offset {offset}; the GA needs >= 200")
    cut = offset + int(round(fit_frac * pool))
    return range(offset, cut), range(cut, n_dev)


def tournament(scores: Sequence[float], k: int, rng: np.random.Generator) -> int:
    idx = rng.choice(len(scores), size=min(k, len(scores)), replace=False)
    return int(max(idx, key=lambda i: scores[i]))


def blend_crossover(a: np.ndarray, b: np.ndarray, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """BLX-alpha: each gene drawn uniformly from the parents' interval widened by alpha on both sides."""
    u = rng.uniform(-alpha, 1.0 + alpha, size=a.shape)
    return a + u * (b - a)


def block_crossover(a: np.ndarray, b: np.ndarray, blocks: Sequence[slice], rng: np.random.Generator) -> np.ndarray:
    child = a.copy()
    for sl in blocks:
        if rng.random() < 0.5:
            child[sl] = b[sl]
    return child


def gaussian_mutation(x: np.ndarray, sigma: float, rate: float, rng: np.random.Generator,
                      blocks: Sequence[slice] = None) -> np.ndarray:
    """Add N(0, sigma) to a random share `rate` of genes (or of blocks, when blocks are given)."""
    y = x.copy()
    if blocks is None:
        mask = rng.random(x.shape) < rate
        if not mask.any():
            mask[rng.integers(len(x))] = True
        y[mask] += rng.normal(0.0, sigma, size=int(mask.sum()))
    else:
        chosen = [sl for sl in blocks if rng.random() < rate] or [blocks[rng.integers(len(blocks))]]
        for sl in chosen:
            y[sl] += rng.normal(0.0, sigma, size=y[sl].shape)
    return y


def next_generation(pop: List[np.ndarray], scores: Sequence[float], P: dict, sigma: float,
                    rng: np.random.Generator, kind: str, blocks=None) -> List[np.ndarray]:
    order = np.argsort(scores)[::-1]
    new = [pop[i].copy() for i in order[: P["elite"]]]
    while len(new) < len(pop):
        p1 = pop[tournament(scores, P["tourn"], rng)]
        if rng.random() < P["cx"]:
            p2 = pop[tournament(scores, P["tourn"], rng)]
            child = blend_crossover(p1, p2, P["blend"], rng) if kind == "tv" else block_crossover(p1, p2, blocks, rng)
        else:
            child = p1.copy()
        child = gaussian_mutation(child, sigma, P["rate"], rng, None if kind == "tv" else blocks)
        if kind == "tv":
            child = np.clip(child, P["lo"], P["hi"])
        new.append(child.astype(np.float32))
    return new


# --------------------------------------------------------------------------- #
# genomes (torch)
# --------------------------------------------------------------------------- #
LAYER_RE = re.compile(r"(?:^|\.)(encoder|decoder)\.layers\.(\d+)\.")
EMBED_KEYS = ("embed_tokens", "embed_positions", "shared", "lm_head")


class TaskVectorGenome:
    kind = "tv"

    def __init__(self, model, base_state: Dict[str, "object"], device):
        import torch
        groups: Dict[str, int] = {}
        self.items = []
        skipped = 0
        for name, p in model.named_parameters():
            if any(k in name for k in EMBED_KEYS):
                continue
            m = LAYER_RE.search(name)
            if m:
                g = f"{m.group(1)}{int(m.group(2)):02d}"
            elif "layer_norm" in name or "layernorm" in name:
                g = ("encoder" if ".encoder." in f".{name}" else "decoder") + "_final_ln"
            else:
                continue
            b = base_state.get(name)
            if b is None or tuple(b.shape) != tuple(p.shape):
                skipped += 1
                continue
            gi = groups.setdefault(g, len(groups))
            b = b.to(device=device, dtype=torch.float32)
            self.items.append((p, b, p.data.float() - b, gi))
        self.groups = sorted(groups, key=groups.get)
        self.dim = len(groups)
        self.identity = np.ones(self.dim, dtype=np.float32)
        self.blocks = None
        print(f"[ga-tv] {self.dim} genes (layers: {', '.join(self.groups)}); {len(self.items)} tensors; "
              f"{skipped} skipped (no matching base tensor)")

    def apply(self, g: np.ndarray):
        import torch
        with torch.no_grad():
            for p, b, d, gi in self.items:
                p.copy_((b + float(g[gi]) * d).to(p.dtype))


class LayerNormGenome:
    kind = "ln"

    def __init__(self, model, device):
        self.items, self.blocks = [], []
        off = 0
        for name, p in model.named_parameters():
            if ("layer_norm" in name or "layernorm" in name) and not any(k in name for k in EMBED_KEYS):
                n = p.numel()
                self.items.append((p, p.data.float().clone(), slice(off, off + n)))
                self.blocks.append(slice(off, off + n))
                off += n
        self.dim = off
        self.identity = np.zeros(self.dim, dtype=np.float32)
        print(f"[ga-ln] {self.dim:,} genes in {len(self.items)} LayerNorm tensors")

    def apply(self, g: np.ndarray):
        import torch
        with torch.no_grad():
            for p, orig, sl in self.items:
                p.copy_((orig + torch.from_numpy(g[sl]).to(orig.device).view_as(orig)).to(p.dtype))


# --------------------------------------------------------------------------- #
def corpus_scores(hyps: Sequence[str], refs: Sequence[str]) -> Dict[str, float]:
    from sacrebleu.metrics import BLEU, CHRF
    return {"bleu": BLEU().corpus_score(list(hyps), [list(refs)]).score,
            "chrf": CHRF(word_order=2).corpus_score(list(hyps), [list(refs)]).score}


def run(a):
    import torch
    from nllb_train import (amp_dtype, load_system, read_lines, resolve, save_system, set_seed, translate)
    from rl_methods import method_label, parse_method

    M = parse_method(a.method)
    name, P = M["name"], M["params"]
    if name not in ("ga-tv", "ga-ln"):
        raise SystemExit(f"{a.method} is not a GA method (ga-tv, ga-ln)")
    fit_terms = parse_fitness(P["fit"])
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed + GA_RNG_OFFSET)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    dev_src = read_lines(Path(a.train_dir) / "dev.en")
    dev_ref = read_lines(Path(a.train_dir) / "dev.sw")
    fit_rng, sel_rng = ga_splits(len(dev_src), a.rl_dev_size, max(a.ga_offset, a.rl_dev_size), a.fit_frac)
    fit_src, fit_ref = [dev_src[i] for i in fit_rng], [dev_ref[i] for i in fit_rng]
    sel_src, sel_ref = [dev_src[i] for i in sel_rng], [dev_ref[i] for i in sel_rng]

    model, tok, codec, meta = load_system(a.init, device=device)   # fp32 weights: exact SFT + alpha*Delta
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if name == "ga-tv":
        base = load_system(resolve(a.base))[0]   # off-the-shelf weights on CPU (no vocabulary extension)
        genome = TaskVectorGenome(model, dict(base.named_parameters()), device)
        del base
    else:
        genome = LayerNormGenome(model, device)
    torch.cuda.empty_cache()

    def decode(srcs):
        return translate(model, tok, codec, srcs, beam=1, batch_size=a.decode_batch, max_new_tokens=a.max_new_tokens)

    def fitness(g, srcs, refs):
        genome.apply(g)
        sc = corpus_scores(decode(srcs), refs)
        return sum(w * sc[t] for w, t in fit_terms), sc

    t0 = time.time()
    init_sel = corpus_scores(decode(sel_src), sel_ref)
    print(f"[ga] {method_label(a.method)} init {a.init} | genome {genome.dim:,} genes | pop {P['pop']} x "
          f"{P['gens']} generations | fitness {P['fit']} on {P['fit_n']} of {len(fit_src)} GA-fitness sentences "
          f"(dev[{fit_rng.start}:{fit_rng.stop}]) | selection on dev[{sel_rng.start}:{sel_rng.stop}] "
          f"(RL uses dev[0:{a.rl_dev_size}]) | start chrF++ {init_sel['chrf']:.2f} BLEU {init_sel['bleu']:.2f}")

    sigma = float(P["sigma"])
    pop = [genome.identity.copy()]
    while len(pop) < P["pop"]:
        child = gaussian_mutation(genome.identity, float(P["init_sigma"]), 1.0 if genome.kind == "tv" else P["rate"],
                                  rng, genome.blocks)
        if genome.kind == "tv":
            child = np.clip(child, P["lo"], P["hi"])
        pop.append(child.astype(np.float32))

    history, hall, evals = [], [], 0
    budget = float(P["budget_min"]) if P.get("budget_min") not in (None, "None") else None
    for gen in range(1, int(P["gens"]) + 1):
        batch = rng.choice(len(fit_src), size=min(int(P["fit_n"]), len(fit_src)), replace=False)
        srcs, refs = [fit_src[i] for i in batch], [fit_ref[i] for i in batch]
        scores, parts = [], []
        for g in pop:
            f, sc = fitness(g, srcs, refs)
            scores.append(f)
            parts.append(sc)
            evals += 1
        b = int(np.argmax(scores))
        ident = float(np.mean([s for g, s in zip(pop, scores) if np.array_equal(g, genome.identity)] or [np.nan]))
        rec = {"update": gen, "best_fitness": round(scores[b], 3), "mean_fitness": round(float(np.mean(scores)), 3),
               "identity_fitness": None if np.isnan(ident) else round(ident, 3),
               "best_bleu": round(parts[b]["bleu"], 2), "best_chrf": round(parts[b]["chrf"], 2),
               "sigma": round(sigma, 5), "evaluations": evals, "minutes": round((time.time() - t0) / 60, 1)}
        if genome.kind == "tv":
            rec["best_alpha"] = [round(float(x), 3) for x in pop[b]]
        history.append(rec)
        if not np.array_equal(pop[b], genome.identity):
            hall.append((gen, pop[b].copy()))
        print(f"[ga] gen {gen}/{P['gens']} fitness best {rec['best_fitness']:.2f} mean {rec['mean_fitness']:.2f} "
              f"(SFT {rec['identity_fitness']}) BLEU {rec['best_bleu']:.2f} chrF++ {rec['best_chrf']:.2f} "
              f"sigma {sigma:.4f} {rec['minutes']} min")
        if budget is not None and (time.time() - t0) / 60 > budget:
            print(f"[ga] time budget {budget} min reached")
            break
        pop = next_generation(pop, scores, P, sigma, rng, genome.kind, genome.blocks)
        sigma *= float(P["decay"])

    # ---- model selection on the GA-select slice (identity excluded, like RL's --no-select-init) ----
    cands = hall[-int(P["hall"]):]
    if not cands:  # the identity won every generation: fall back to the best non-identity of the last population
        cands = [(len(history), next(g for g in pop if not np.array_equal(g, genome.identity)))]
    best = None
    for gen, g in cands:
        genome.apply(g)
        sc = corpus_scores(decode(sel_src), sel_ref)
        print(f"[ga] select: generation {gen} genome -> chrF++ {sc['chrf']:.2f} BLEU {sc['bleu']:.2f}")
        if best is None or sc["chrf"] > best[2]["chrf"]:
            best = (gen, g, sc)
    gen, g, sc = best
    genome.apply(g)
    history.append({"update": len(history), "dev_chrf++": round(sc["chrf"], 2), "phase": "selection"})
    save_system(model, codec, meta, out / "best", {"stage": "ga", "seed": a.seed, "generation": gen,
                                                   "method": a.method, "init": str(a.init)})
    np.save(out / "best_genome.npy", g)
    summary = {"method": a.method, "method_name": name, "label": method_label(a.method), "params": P,
               "fitness": P["fit"], "best_dev_chrf++": round(sc["chrf"], 2), "best_dev_bleu": round(sc["bleu"], 2),
               "init_dev_chrf++": round(init_sel["chrf"], 2), "init_dev_bleu": round(init_sel["bleu"], 2),
               "best_update": gen, "best_is_init": False, "beat_init": sc["chrf"] > init_sel["chrf"],
               "updates_done": len(history) - 1, "evaluations": evals, "oom_skips": 0,
               "genome_size": int(genome.dim), "best_alpha": [round(float(x), 3) for x in g] if genome.kind == "tv" else None,
               "fitness_split": f"dev[{fit_rng.start}:{fit_rng.stop}]", "selection_split": f"dev[{sel_rng.start}:{sel_rng.stop}]",
               "rl_dev_split": f"dev[0:{a.rl_dev_size}]", "minutes": round((time.time() - t0) / 60, 1),
               "history": history, "args": vars(a)}
    (out / "done.json").write_text(json.dumps(summary, indent=2))
    print(f"[ga] done: {method_label(a.method)} generation {gen} | GA-select chrF++ {sc['chrf']:.2f} "
          f"(SFT {init_sel['chrf']:.2f}) BLEU {sc['bleu']:.2f} (SFT {init_sel['bleu']:.2f}) | {evals} evaluations, "
          f"{summary['minutes']} min" + ("" if summary["beat_init"] else "  NOTE: below the SFT model on GA-select"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="SFT checkpoint dir (…/sft/best)")
    ap.add_argument("--base", required=True, help="off-the-shelf model the SFT started from (for ga-tv)")
    ap.add_argument("--train-dir", required=True, help="dir with dev.en / dev.sw")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--method", default="ga-tv", help="ga-tv | ga-ln, with key=value overrides (see rl_methods.py)")
    ap.add_argument("--rl-dev-size", type=int, default=500, help="dev[0:N] belongs to RL and is never used here")
    ap.add_argument("--ga-offset", type=int, default=500, help="first dev line the GA may use (>= --rl-dev-size)")
    ap.add_argument("--fit-frac", type=float, default=0.55, help="share of the GA dev pool used for fitness")
    ap.add_argument("--decode-batch", type=int, default=64)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    a = ap.parse_args()
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except ImportError:
        pass
    run(a)


if __name__ == "__main__":
    main()
