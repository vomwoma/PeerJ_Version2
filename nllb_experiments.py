#!/usr/bin/env python
"""
Experiment runner: transfer-learned NLLB-200 / AfriNLLB for English->Swahili with
(a) native subword (BPE) vs morphology-aware target vocabulary and
(b) reward-based fine-tuning, including an ablation over RL methods, and
(c) a gradient-free genetic-algorithm (GA) stage (ga_optimize.py: ga-tv, ga-ln) run on the same
    SFT checkpoints, seeds, test sets and statistics, compared side by side with RL
    (comparison family "ga-vs-rl"). GA and RL share only the SFT starting point: the GA uses no
    gradients and no training data, and its fitness/selection data is a slice of the dev file
    disjoint from the slice RL uses for model selection.

Systems per base model (NLLB-600M, AfriNLLB):
    off-the-shelf          deterministic, 1 run
    FT-BPE                 supervised fine-tuning, NLLB's SentencePiece targets      x seeds
    FT-Morph               supervised fine-tuning, morphology-aware vocabulary        x seeds
    FT-BPE+<M>, FT-Morph+<M>
                           FT + RL method M (MRT, SCST, RLOO, GRPO, Dr.GRPO, DAPO,    x seeds
                           DPO, CPO, MBR-FT, RAFT; see rl_methods.py)
Which RL methods run on which (base, variant) is set by the RL grid, e.g.
    {"*": ["grpo"], "nllb-600M:bpe": ["mrt", "scst", "rloo", "grpo", "dpo", "cpo", "mbr"]}
The first method of the "*" entry (or --primary-rl) is the primary RL method used in
the main comparisons ("FT-BPE+RL" in the questions below); the others form the ablation.

Test sets: GoURMET test (raw = the original split; filtered = its LaBSE-aligned
subset) and FLORES devtest, optionally MAFAND test / NTREX / TICO-19.
Metrics: sacreBLEU (13a), BLEU (NLTK), chrF++, METEOR (exact match), spBLEU.

Stages (all resumable; finished work is detected and skipped)
    plan      record the design in RUNS/plan.json (first call; later calls may add seeds/methods)
    prepare   test sets (fixed, capped subsets) + Morfessor / extended vocabulary
    offshelf  decode test sets with the off-the-shelf models
    run       per (seed, base, variant): SFT -> decode -> each RL method -> decode -> prune
    analyze   mean, SD, 95% CI per system; tests, Holm, verdicts, plain-language interpretation
    all       everything in order

Statistical design
    * Matched seeds: seed s fixes data order/subsample for both variants, and every RL
      run of seed s starts from the SFT run of seed s -> paired t-test over seeds.
    * Off-the-shelf models are deterministic under beam search -> one-sample t-test of
      the trained system's seed scores against the fixed baseline score.
    * Test-set sampling -> paired bootstrap resampling of test sentences (Koehn, 2004)
      with scores averaged over seeds in every resample (Clark et al., 2011).
    * Fewer than 2 runs on a side: the paired bootstrap (two-sided) is the only test,
      and the verdict says it covers test-set variation only, not seed variation.
    * Holm-Bonferroni within each family (main questions / RL ablation) x metric x test set.
    * A difference is called significant only if the Holm-adjusted p < alpha AND the
      bootstrap 95% CI of the difference excludes 0.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

VARIANTS = ("bpe", "morphonly", "morph", "bpe-cg", "morph-cg")
# bpe = NLLB's SentencePiece only; morphonly = Morfessor only; morph = Morfessor + BPE (hybrid)
VNAME = {"bpe": "BPE", "morphonly": "MorfOnly", "morph": "Morph", "bpe-cg": "BPE-CoGrad", "morph-cg": "Morph-CoGrad"}


def vocab_of(variant: str) -> str:
    """Target codec of a variant for nllb_train.py: 'bpe' or 'morph' ('morphonly' is the morph codec
    with Morfessor-only assets; the '-cg' suffix = CoGrad multi-task SFT)."""
    return "morph" if variant.split("-")[0].startswith("morph") else "bpe"


def assets_for(plan: dict, base: str, variant: str) -> str:
    return plan["assets_only" if variant.split("-")[0] == "morphonly" else "assets"][base]
METRICS = [("bleu", "sacreBLEU"), ("bleu_nltk", "BLEU (NLTK)"), ("chrf++", "chrF++"),
           ("meteor", "METEOR"), ("spbleu", "spBLEU")]
BOOTSTRAP_METRICS = ("bleu", "chrf++", "meteor")
HEADLINE_METRICS = ("bleu", "chrf++", "meteor")   # used in the written interpretation
RAW_TESTS = ("GoURMET-test",)                      # misaligned: reported, not interpreted
DEFAULT_GRID = {"*": ["grpo"]}


def ft(variant: str) -> str:
    return f"FT-{VNAME[variant]}"


def rl_sys(variant: str, label: str) -> str:
    return f"{ft(variant)}+{label}"


def read_lines(p) -> List[str]:
    lines = Path(p).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def write_lines(p, lines):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(x.replace("\n", " ") for x in lines) + "\n", encoding="utf-8")


def run_cmd(cmd: List[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("\n$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
            f.write(line)
        return proc.wait()



# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #
def plan_variants(plan: dict) -> List[str]:
    return list(plan.get("variants") or VARIANTS)


def mroot(spec: str) -> str:
    """Sub-folder of a unit holding this optimiser's runs: 'ga' for genetic algorithms, 'rl' otherwise."""
    from rl_methods import is_ga
    return "ga" if is_ga(spec) else "rl"


def mpath(unit: Path, spec: str) -> Path:
    from rl_methods import method_dir
    return unit / mroot(spec) / method_dir(spec)


def rl_dev_size(plan: dict) -> int:
    """dev[0:N] used by RL for model selection (the GA never touches it)."""
    args = plan.get("rl_args", [])
    if "--dev-size" in args:
        return int(args[args.index("--dev-size") + 1])
    return 500  # nllb_train.py rl default


def rl_methods_for(plan: dict, base: str, variant: str) -> List[str]:
    """RL method specs to run for (base, variant), primary first, without duplicates."""
    grid = plan.get("rl_grid") or DEFAULT_GRID
    keys = ["*", f"{base}:*", f"*:{variant}", f"{base}:{variant}"]
    out: List[str] = []
    prim = plan.get("primary_rl")
    for k in keys:
        for m in grid.get(k, []):
            if m not in out:
                out.append(m)
    if prim in out:
        out.remove(prim)
        out.insert(0, prim)
    return out


def _primary(grid: dict, given: Optional[str]) -> str:
    from rl_methods import is_ga
    if given:
        return given
    for specs in [grid.get("*", [])] + list(grid.values()):
        for m in specs:
            if not is_ga(m):
                return m
    return "grpo"


def load_plan(a) -> dict:
    from rl_methods import parse_method
    runs = Path(a.runs_dir)
    pp = runs / "plan.json"
    grid = json.loads(a.rl_grid) if a.rl_grid else None
    for specs in (grid or {}).values():
        for s in specs:
            parse_method(s)  # fail early on a typo
    if pp.exists():
        plan = json.loads(pp.read_text())
        changed = False
        for s in a.seeds or []:
            if s not in plan["seeds"]:
                plan["seeds"].append(s)
                changed = True
        for key in ("sft_args", "rl_args", "ga_args", "cograd_args"):
            given = getattr(a, key.replace("_args", "_args_str"))
            if key not in plan:  # plans made before the GA stage existed
                plan[key] = shlex.split(given or "")
                changed = True
            elif given is not None and shlex.split(given) != plan[key]:
                sys.exit(f"plan.json fixes {key}; runs with other settings are not comparable. "
                         "Use a new --runs-dir to change them.")
        if grid:  # methods may be added (the existing ones keep their results)
            old = plan.get("rl_grid") or {}
            for k, specs in grid.items():
                for s in specs:
                    if s not in old.get(k, []):
                        old.setdefault(k, []).append(s)
                        changed = True
            plan["rl_grid"] = old
        if changed:
            pp.write_text(json.dumps(plan, indent=2))
        return plan
    if not a.train_dir:
        sys.exit("first call must give --train-dir (output of build_clean_corpus.py)")
    grid = grid or dict(DEFAULT_GRID)
    plan = {
        "bases": a.bases, "variants": a.variants, "seeds": a.seeds or [1, 2, 3],
        "train_dir": str(Path(a.train_dir).resolve()),
        "tests": a.tests, "max_test_sentences": a.max_test_sentences, "beam": a.beam,
        "sft_args": shlex.split(a.sft_args_str or ""), "rl_args": shlex.split(a.rl_args_str or ""),
        "ga_args": shlex.split(a.ga_args_str or ""),
        "cograd_args": shlex.split(a.cograd_args_str or ""),
        "rl_grid": grid, "primary_rl": _primary(grid, a.primary_rl),
        "morph": {"max_new": a.morph_max_new, "min_count": a.morph_min_count,
                  "protect_top_k": a.morph_protect_top_k},
        "created": time.strftime("%Y-%m-%d %H:%M"),
    }
    runs.mkdir(parents=True, exist_ok=True)
    pp.write_text(json.dumps(plan, indent=2))
    n_sft = len(plan["bases"]) * len(plan_variants(plan)) * len(plan["seeds"])
    n_rl = sum(len(rl_methods_for(plan, b, v)) for b in plan["bases"] for v in plan_variants(plan)) * len(plan["seeds"])
    print(f"plan written: {pp}\n  {n_sft} SFT runs + {n_rl} RL/GA runs "
          f"({len(plan['bases'])} bases x {len(plan_variants(plan))} variants x {len(plan['seeds'])} seeds); "
          f"primary RL method: {plan['primary_rl']}")
    for b in plan["bases"]:
        for v in plan_variants(plan):
            print(f"  RL/GA on {b}:{v}: {', '.join(rl_methods_for(plan, b, v)) or '(none)'}")
    return plan


# --------------------------------------------------------------------------- #
# prepare
# --------------------------------------------------------------------------- #
TEST_SOURCES = {
    "GoURMET-test": ("eval/gourmet_test_raw", "original GoURMET test split (last 5%), unfiltered"),
    "GoURMET-test-filtered": ("eval/gourmet_test_filtered", "GoURMET test pairs passing the LaBSE filter"),
    "MAFAND-test": ("test", "MAFAND-MT news test"),
    "NTREX": ("eval/ntrex", "NTREX-128 newstest2019"),
    "TICO-19": ("eval/tico19", "TICO-19 test"),
}


def stage_prepare(plan: dict, a):
    runs = Path(a.runs_dir)
    tdir = runs / "tests"
    train_dir = Path(plan["train_dir"])
    manifest = {}
    for name in plan["tests"]:
        if (tdir / f"{name}.en").exists():
            manifest[name] = {"n": len(read_lines(tdir / f"{name}.en"))}
            continue
        if name.startswith("FLORES"):
            from flores_eval import load_flores
            split = name.split("-", 1)[1] if "-" in name else "devtest"
            src, ref, prov = load_flores(split, hf_token=a.hf_token)
            desc = f"FLORES+ {split} ({prov})"
        else:
            rel, desc = TEST_SOURCES[name]
            src, ref = read_lines(train_dir / f"{rel}.en"), read_lines(train_dir / f"{rel}.sw")
        n_full = len(src)
        cap = plan["max_test_sentences"]
        if cap and n_full > cap:  # fixed random subset, identical for every system
            keep = sorted(random.Random(0).sample(range(n_full), cap))
            src, ref = [src[i] for i in keep], [ref[i] for i in keep]
        write_lines(tdir / f"{name}.en", src)
        write_lines(tdir / f"{name}.sw", ref)
        manifest[name] = {"n": len(src), "n_full": n_full, "description": desc}
        print(f"[tests] {name}: {len(src)} of {n_full} sentences — {desc}")
    (tdir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # morphology-aware vocabulary assets (Morfessor + new pieces), once per distinct tokenizer
    from nllb_morph_vocab import build_assets
    from nllb_train import load_tokenizer, resolve
    train_sw = read_lines(train_dir / "train.sw")
    import hashlib  # stable across processes (unlike hash())
    kinds = [("assets", "hybrid", plan["morph"])]
    if "morphonly" in plan_variants(plan):   # Morfessor-only vocabulary: no protected words, a token per morph
        kinds.append(("assets_only", "only", plan.get("morph_only") or
                      {"max_new": 60000, "min_count": 2, "protect_top_k": 0, "min_len": 2}))
    for key, mode, m in kinds:
        assets = plan.setdefault(key, {})
        for base in plan["bases"]:
            if base in assets and (Path(assets[base]) / "new_pieces.json").exists():
                continue
            tok = load_tokenizer(resolve(base))
            vocab_sig = hashlib.md5(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest()[:12]
            adir = runs / key / vocab_sig
            if not (adir / "new_pieces.json").exists():
                print(f"[{key}] training Morfessor ({mode}) + selecting new pieces for tokenizer of {base}")
                stats = build_assets(tok, train_sw, adir, max_new=m["max_new"], min_count=m["min_count"],
                                     protect_top_k=m["protect_top_k"], min_len=m.get("min_len", 4), mode=mode)
                print(f"[{key}] {json.dumps({k: v for k, v in stats.items() if k != 'top_added'})}")
                print(f"[{key}] most frequent added pieces: {stats['top_added'][:20]}")
            assets[base] = str(adir)
    (runs / "plan.json").write_text(json.dumps(plan, indent=2))


def test_paths(plan, runs: Path):
    return [(t, runs / "tests" / f"{t}.en") for t in plan["tests"]]


def decode_missing(system: str, hyp_dir: Path, plan: dict, runs: Path, a, variant: str = "bpe") -> bool:
    todo = [(t, p) for t, p in test_paths(plan, runs)
            if not (hyp_dir / f"{t}.sw").exists() or len(read_lines(hyp_dir / f"{t}.sw")) != len(read_lines(p))]
    if not todo:
        return True
    cmd = [sys.executable, str(HERE / "nllb_train.py"), "translate", "--system", system, "--variant", variant,
           "--beam", str(plan["beam"]), "--batch-size", str(a.batch_size),
           "--inputs", *[str(p) for _, p in todo], "--outputs", *[str(hyp_dir / f"{t}.sw") for t, _ in todo]]
    return run_cmd(cmd, hyp_dir.parent / "translate.log") == 0


# --------------------------------------------------------------------------- #
# offshelf + run
# --------------------------------------------------------------------------- #
def stage_offshelf(plan: dict, a):
    from nllb_train import resolve
    runs = Path(a.runs_dir)
    for base in plan["bases"]:
        ok = decode_missing(resolve(base), runs / base / "offshelf" / "hyps", plan, runs, a)
        print(f"[offshelf] {base}: {'done' if ok else 'FAILED'}")


def hyps_complete(hyp_dir: Path, plan: dict, runs: Path) -> bool:
    return all((hyp_dir / f"{t}.sw").exists() and len(read_lines(hyp_dir / f"{t}.sw")) == len(read_lines(p))
               for t, p in test_paths(plan, runs))


def checkpoint_ok(d: Path) -> bool:
    """A usable saved model: system.json plus complete weights (not just an empty/partial folder).

    On Colab a checkpoint written to Google Drive can end up without its weights file when the
    session ends before Drive finished uploading it (or when the Drive quota is full)."""
    if not (d / "system.json").exists():
        return False
    single = d / "model.safetensors"
    if single.exists():
        return single.stat().st_size > 50_000_000
    index = d / "model.safetensors.index.json"
    if index.exists():
        try:
            shards = set(json.loads(index.read_text())["weight_map"].values())
        except (ValueError, KeyError):
            return False
        return all((d / s).exists() and (d / s).stat().st_size > 0 for s in shards)
    pt = d / "pytorch_model.bin"
    return pt.exists() and pt.stat().st_size > 50_000_000


def _stash(path: Path, why: str) -> Optional[Path]:
    """Move a stale directory aside (kept for inspection, never deleted)."""
    if not path.exists():
        return None
    dst = path.with_name(f"{path.name}.stale-{time.strftime('%Y%m%d-%H%M%S')}")
    path.rename(dst)
    print(f"[stale] {path} -> {dst} ({why})")
    return dst


def _copy_hyps(src: Path, dst: Path, plan: dict, runs: Path):
    dst.mkdir(parents=True, exist_ok=True)
    for t, _ in test_paths(plan, runs):
        for suffix in (".sw", ".sw.tokstats.json"):
            if (src / f"{t}{suffix}").exists():
                shutil.copyfile(src / f"{t}{suffix}", dst / f"{t}{suffix}")


def stage_run(plan: dict, a):
    from rl_methods import is_ga
    runs = Path(a.runs_dir)
    py, script, ga_script = sys.executable, str(HERE / "nllb_train.py"), str(HERE / "ga_optimize.py")
    worked, t_start = 0, time.time()

    def out_of_time() -> bool:
        if a.max_hours is not None and (time.time() - t_start) / 3600 > a.max_hours:
            print(f"--max-hours {a.max_hours} reached; re-run to continue")
            return True
        return False

    for seed in plan["seeds"]:
        for base in plan["bases"]:
            for variant in plan_variants(plan):
                unit = runs / base / variant / f"seed{seed}"
                sft = unit / "sft"
                methods = rl_methods_for(plan, base, variant) if not a.skip_rl else []
                pending = [m for m in methods if not hyps_complete(mpath(unit, m) / "hyps", plan, runs)]
                if hyps_complete(sft / "hyps", plan, runs) and not pending:
                    continue
                if a.max_units is not None and worked >= a.max_units:
                    print(f"--max-units {a.max_units} reached; re-run to continue")
                    return
                if out_of_time():
                    return
                worked += 1
                print(f"\n======== {base} | {variant} | seed {seed} | RL: {', '.join(pending) or '-'} ========")
                # 0. RL still has to train but the SFT checkpoint it starts from is gone or incomplete
                #    (e.g. the Colab session ended before Drive finished uploading model.safetensors):
                #    retrain SFT; RL results of this unit came from the lost SFT model, so they are
                #    set aside and redone to keep the SFT -> RL pairing intact.
                needs_rl = [m for m in pending if not (mpath(unit, m) / "done.json").exists()]
                if needs_rl and (sft / "done.json").exists() and not checkpoint_ok(sft / "best"):
                    print(f"!!! {sft / 'best'} has no usable weights (incomplete Drive upload, full Drive, or "
                          "pruned); retraining SFT for this unit and redoing its RL runs")
                    _stash(sft, "SFT checkpoint missing or incomplete")
                    _stash(unit / "rl", "RL runs started from the lost SFT checkpoint")
                    _stash(unit / "ga", "GA runs started from the lost SFT checkpoint")
                    (unit / "COMPLETE").unlink(missing_ok=True)
                    pending = list(methods)
                # 1. supervised fine-tuning
                if not (sft / "done.json").exists():
                    cmd = [py, script, "sft", "--base", base, "--variant", vocab_of(variant), "--train-dir",
                           plan["train_dir"], "--out", str(sft), "--seed", str(seed)] + plan["sft_args"]
                    if vocab_of(variant) == "morph":
                        cmd += ["--assets-dir", assets_for(plan, base, variant)]
                    if variant.endswith("-cg"):  # CoGrad multi-task fine-tuning (cograd.py)
                        cmd += plan.get("cograd_args") or ["--cograd-tasks", "mt,rev,dae"]
                    if run_cmd(cmd, sft / "train.log") != 0:
                        print(f"!!! SFT failed for {unit}; see {sft / 'train.log'}")
                        continue
                if not hyps_complete(sft / "hyps", plan, runs) and not checkpoint_ok(sft / "best"):
                    print(f"!!! {sft / 'best'} has no usable weights and its translations are incomplete; "
                          f"delete {sft} to retrain this unit")
                    continue
                if not decode_missing(str(sft / "best"), sft / "hyps", plan, runs, a):
                    continue
                # 2. reward-based fine-tuning, one run per method
                for m in pending:
                    if out_of_time():
                        return
                    rl = mpath(unit, m)
                    if not (rl / "done.json").exists():
                        if not checkpoint_ok(sft / "best"):
                            print(f"!!! {sft / 'best'} has no usable weights; re-run this cell to retrain the unit")
                            break
                        if is_ga(m):  # gradient-free; own data split, never reads RL outputs
                            n = rl_dev_size(plan)
                            cmd = [py, ga_script, "--init", str(sft / "best"), "--base", base, "--train-dir",
                                   plan["train_dir"], "--out", str(rl), "--seed", str(seed), "--method", m,
                                   "--rl-dev-size", str(n), "--ga-offset", str(max(n, 500))] + plan.get("ga_args", [])
                        else:
                            cmd = [py, script, "rl", "--init", str(sft / "best"), "--train-dir", plan["train_dir"],
                                   "--out", str(rl), "--seed", str(seed), "--method", m] + plan["rl_args"]
                        if run_cmd(cmd, rl / "train.log") != 0:
                            print(f"!!! {'GA' if is_ga(m) else 'RL'} {m} failed for {unit}; see {rl / 'train.log'}")
                            continue
                    info = json.loads((rl / "done.json").read_text())
                    if not checkpoint_ok(rl / "best") and not hyps_complete(rl / "hyps", plan, runs):
                        if info.get("best_is_init"):  # SFT start kept (only with --select-init)
                            _copy_hyps(sft / "hyps", rl / "hyps", plan, runs)
                        else:
                            print(f"!!! {rl / 'best'} has no usable weights; it will be retrained on the next run")
                            _stash(rl, "RL checkpoint missing or incomplete")
                            continue
                    elif not decode_missing(str(rl / "best"), rl / "hyps", plan, runs, a):
                        continue
                    # RL checkpoints are only needed for decoding: removed once their translations exist
                    # (about 2.4 GB each), unless --keep-rl-checkpoints
                    if not a.keep_rl_checkpoints and (rl / "best").exists() and hyps_complete(rl / "hyps", plan, runs):
                        shutil.rmtree(rl / "best")
                done = all(hyps_complete(mpath(unit, m) / "hyps", plan, runs) for m in methods)
                if done:
                    (unit / "COMPLETE").write_text(time.strftime("%Y-%m-%d %H:%M"))
                    if a.prune and (sft / "best").exists():  # translations are cached; ~2.4 GB per checkpoint
                        shutil.rmtree(sft / "best")
                        print(f"[prune] removed checkpoints of {unit} (hypotheses and logs kept)")


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #
def score_dir(hyp_dir: Path, tests: Dict[str, tuple], spbleu: bool) -> Dict[str, dict]:
    from metrics import score_corpus
    cache = hyp_dir / "scores.json"
    scores = json.loads(cache.read_text()) if cache.exists() else {}
    changed = False
    for t, (src, ref) in tests.items():
        hp = hyp_dir / f"{t}.sw"
        if not hp.exists():
            continue
        hyps = read_lines(hp)
        if len(hyps) != len(ref):
            continue
        if t not in scores or "meteor" not in scores[t]:
            scores[t] = score_corpus(hyps, ref, srcs=src, spbleu=spbleu, extra=True)
            changed = True
    if changed:
        cache.write_text(json.dumps(scores, indent=2))
    return scores


def collect(plan: dict, runs: Path, tests: Dict[str, tuple], spbleu: bool):
    """S[(base, system)][seed][test] = metrics; H = hypotheses; also system meta."""
    from rl_methods import method_dir, method_label
    S: Dict[tuple, Dict] = {}
    H: Dict[tuple, Dict] = {}
    meta: Dict[tuple, dict] = {}
    for base in plan["bases"]:
        hd = runs / base / "offshelf" / "hyps"
        sc = score_dir(hd, tests, spbleu) if hd.exists() else {}
        if sc:
            S[(base, "off-the-shelf")] = {"fixed": sc}
            H[(base, "off-the-shelf")] = {"fixed": {t: read_lines(hd / f"{t}.sw") for t in sc}}
            meta[(base, "off-the-shelf")] = {"kind": "offshelf"}
        for variant in plan_variants(plan):
            entries = [(None, ft(variant), "sft")] + [
                (m, rl_sys(variant, method_label(m)), f"{mroot(m)}/{method_dir(m)}") for m in rl_methods_for(plan, base, variant)]
            for spec, system, sub in entries:
                for seed in plan["seeds"]:
                    hd = runs / base / variant / f"seed{seed}" / sub / "hyps"
                    sc = score_dir(hd, tests, spbleu) if hd.exists() else {}
                    if not sc:
                        continue
                    S.setdefault((base, system), {})[seed] = sc
                    H.setdefault((base, system), {})[seed] = {t: read_lines(hd / f"{t}.sw") for t in sc}
                    meta[(base, system)] = {"kind": (mroot(spec) if spec else "ft"), "variant": variant, "spec": spec}
    return S, H, meta


def comparisons_plan(plan: dict) -> List[tuple]:
    """(family, base_a, A, base_b, B, question) for every pre-specified comparison."""
    from rl_methods import is_ga, method_label
    P = method_label(plan.get("primary_rl") or "grpo")
    out = []
    for b in plan["bases"]:
        vs = plan_variants(plan)
        main = []
        for v in vs:
            main += [(ft(v), "off-the-shelf", f"fine-tuning effect ({VNAME[v]})"),
                     (rl_sys(v, P), ft(v), f"RL effect ({VNAME[v]}, {P})"),
                     (rl_sys(v, P), "off-the-shelf", f"full method ({VNAME[v]}+{P}) vs off-the-shelf")]
        for mv, bv, tag in (("morph", "bpe", ""), ("morph-cg", "bpe-cg", " (CoGrad)")):
            if mv in vs and bv in vs:
                main += [(ft(mv), ft(bv), f"morphology-aware vocabulary{tag}"),
                         (rl_sys(mv, P), rl_sys(bv, P), f"morphology-aware vocabulary{tag}, with {P}")]
        if "morphonly" in vs:
            if "bpe" in vs:
                main.append((ft("morphonly"), ft("bpe"), "Morfessor-only vs BPE-only"))
            if "morph" in vs:
                main.append((ft("morph"), ft("morphonly"), "Morfessor+BPE vs Morfessor-only"))
        for v in ("bpe", "morph"):  # CoGrad vs plain fine-tuning, same vocabulary
            if v in vs and f"{v}-cg" in vs:
                main += [(ft(f"{v}-cg"), ft(v), f"CoGrad effect ({VNAME[v]})"),
                         (rl_sys(f"{v}-cg", P), rl_sys(v, P), f"CoGrad effect ({VNAME[v]}, with {P})")]
        out += [("main", b, A, b, B, q) for A, B, q in main]
        for v in plan_variants(plan):
            specs = rl_methods_for(plan, b, v)
            labels = [method_label(m) for m in specs if not is_ga(m)]
            ga_labels = [method_label(m) for m in specs if is_ga(m)]
            # GA vs RL: each GA method against FT (its own effect) and against the primary RL method
            for L in ga_labels:
                out.append(("ga-vs-rl", b, rl_sys(v, L), b, ft(v), f"GA effect ({VNAME[v]}, {L})"))
                if P in labels:
                    out.append(("ga-vs-rl", b, rl_sys(v, L), b, rl_sys(v, P), f"{L} vs {P} ({VNAME[v]})"))
            for L in labels:
                if L != P:
                    out.append(("ablation", b, rl_sys(v, L), b, ft(v), f"RL effect ({VNAME[v]}, {L})"))
                    if P in labels:
                        out.append(("ablation", b, rl_sys(v, P), b, rl_sys(v, L), f"{P} vs {L} ({VNAME[v]})"))
            if "MRT" in labels:
                for L in labels:
                    if L != "MRT":
                        out.append(("ablation", b, rl_sys(v, L), b, rl_sys(v, "MRT"), f"{L} vs MRT ({VNAME[v]})"))
    if len(plan["bases"]) > 1:
        b0, b1 = plan["bases"][:2]
        out.append(("main", b0, rl_sys("morph", P), b1, "off-the-shelf",
                    f"{b0} full method vs {b1} off-the-shelf"))
    return out


def _identical(H, ka, kb, seeds_a, seeds_b, t) -> bool:
    if set(seeds_a) == set(seeds_b):
        return all(H[ka][s][t] == H[kb][s][t] for s in seeds_a)
    return False


def stage_analyze(plan: dict, a):
    from significance import compare_seed_scores, compare_to_constant, holm, multi_seed_bootstrap, seeds_needed, summarize

    runs = Path(a.runs_dir)
    out = runs / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    tests = {t: (read_lines(runs / "tests" / f"{t}.en"), read_lines(runs / "tests" / f"{t}.sw"))
             for t in plan["tests"] if (runs / "tests" / f"{t}.en").exists()}
    S, H, meta = collect(plan, runs, tests, a.spbleu)
    if not S:
        sys.exit("nothing to analyze yet")
    # POOLED: all interpreted test sets concatenated (one larger test set = narrower confidence intervals)
    pool = [t for t in tests if t not in RAW_TESTS]
    if a.pool and len(pool) >= 2:
        from metrics import score_corpus
        p_src = [x for t in pool for x in tests[t][0]]
        p_ref = [x for t in pool for x in tests[t][1]]
        for key in S:
            for seed in S[key]:
                if all(t in H[key][seed] for t in pool):
                    hyp = [x for t in pool for x in H[key][seed][t]]
                    S[key][seed]["POOLED"] = score_corpus(hyp, p_ref, srcs=p_src, spbleu=a.spbleu, extra=True)
                    H[key][seed]["POOLED"] = hyp
        tests["POOLED"] = (p_src, p_ref)
        print(f"[analyze] POOLED test set = {' + '.join(pool)} ({len(p_ref):,} sentences)")
    metric_keys = [m for m, _ in METRICS if a.spbleu or m != "spbleu"]
    diagnostics = _diagnostics(plan, runs, list(tests))

    # ---- per-run table ----
    rows = []
    for (base, cond), by_seed in S.items():
        for seed, by_test in by_seed.items():
            for t, m in by_test.items():
                rows.append({"base": base, "system": cond, "seed": seed, "test": t,
                             **{k: m.get(k) for k in metric_keys}})
    _write_csv(out / "per_run_scores.csv", rows)

    # ---- summaries ----
    summary = []
    for (base, cond), by_seed in S.items():
        for t in tests:
            for mk in metric_keys:
                vals = [by_seed[s][t][mk] for s in by_seed if t in by_seed[s] and by_seed[s][t].get(mk) is not None]
                if not vals:
                    continue
                d = summarize(vals)
                summary.append({"base": base, "system": cond, "test": t, "metric": mk, "n_runs": d["n"],
                                "seeds": ",".join(str(s) for s in by_seed if s != "fixed") or "fixed",
                                "mean": d["mean"], "sd": d["sd"] if d["n"] > 1 else None,
                                "ci95_low": d["ci95"][0] if d["ci95"] else None,
                                "ci95_high": d["ci95"][1] if d["ci95"] else None})
    _write_csv(out / "summary.csv", summary)

    # ---- comparisons ----
    morph_adopt = _morph_adoption(diagnostics)
    comps = []
    for fam, ba, A, bb, B, why in comparisons_plan(plan):
        ka, kb = (ba, A), (bb, B)
        if ka not in S or kb not in S:
            continue
        for t in tests:
            for mk in metric_keys:
                a_sc = {s: v[t][mk] for s, v in S[ka].items() if t in v and v[t].get(mk) is not None}
                b_sc = {s: v[t][mk] for s, v in S[kb].items() if t in v and v[t].get(mk) is not None}
                if not a_sc or not b_sc:
                    continue
                fixed_b = "fixed" in b_sc
                seed_level = len(a_sc) >= 2 and (fixed_b or len(b_sc) >= 2)
                rec = {"family": fam, "base_a": ba, "a": A, "base_b": bb, "b": B, "question": why, "test": t,
                       "metric": mk, "runs_a": len(a_sc), "runs_b": 1 if fixed_b else len(b_sc)}
                if seed_level:
                    if fixed_b:
                        c = compare_to_constant(list(a_sc.values()), b_sc["fixed"])
                    else:
                        c = compare_seed_scores(a_sc, b_sc)
                        sd = c.get("paired_delta_sd")
                        c["seeds_for_80pct_power"] = seeds_needed(sd, c["delta_mean"]) if sd else None
                    rec.update(c)
                    rec["level"] = "seed" if c.get("p_primary") is not None else "test-set only"
                else:
                    import numpy as np
                    rec["delta_mean"] = round(float(np.mean(list(a_sc.values())) - np.mean(list(b_sc.values()))), 3)
                    rec["level"] = "test-set only"
                if a.bootstrap and mk in BOOTSTRAP_METRICS:
                    ha = [H[ka][s][t] for s in a_sc]
                    hb = [H[kb][s][t] for s in b_sc]
                    bs = multi_seed_bootstrap(ha, hb, tests[t][1], mk, n_samples=a.bootstrap)
                    bs["p_two_sided"] = round(min(1.0, 2 * bs["p_one_sided"]), 4)
                    rec["bootstrap"] = bs
                    if rec["level"] == "test-set only":   # no seed-level test (1 run, or undefined t)
                        rec["p_seed_test_note"] = rec.get("primary_test")
                        rec["p_primary"] = bs["p_two_sided"]
                        rec["primary_test"] = "paired bootstrap over sentences (two-sided)"
                rec["flags"] = _flags(rec, S, H, meta, diagnostics, morph_adopt, ka, kb, a_sc, b_sc, t)
                comps.append(rec)
    # Holm-Bonferroni within each family (main / ablation) x metric [x test set]
    def family(c):
        return (c["family"],) + {"metric": (c["metric"],), "metric-test": (c["metric"], c["test"]),
                                 "all": ()}[a.holm_scope]
    fams: Dict[tuple, list] = {}
    for c in comps:
        fams.setdefault(family(c), []).append(c)
    for fam in fams.values():
        adj = holm({str(i): c.get("p_primary") for i, c in enumerate(fam)})
        for i, c in enumerate(fam):
            c["p_holm"] = adj[str(i)]
    for c in comps:
        c["verdict"] = _verdict(c, a.alpha)
    primary = _primary_analysis(comps, S, a)
    target = _target_check(comps, a)
    report = {"plan": plan, "alpha": a.alpha, "holm_scope": a.holm_scope, "primary": primary, "target": target,
              "tests": {t: len(v[1]) for t, v in tests.items()}, "summary": summary, "comparisons": comps,
              "diagnostics": diagnostics, "runs": {f"{b}|{s}": sorted(str(k) for k in v) for (b, s), v in S.items()}}
    report["interpretation"] = _interpret(report, plan)
    report["ablation"] = _ablation(report, plan, S, diagnostics)
    report["ga_vs_rl"] = _ga_vs_rl(report, plan, S, diagnostics)
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    flat = [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in c.items()} for c in comps]
    keys = sorted({k for r in flat for k in r}, key=lambda k: (k not in ("family", "question", "test", "metric"), k))
    _write_csv(out / "comparisons.csv", flat, keys or ["family", "question", "test", "metric", "verdict"])
    _write_csv(out / "diagnostics.csv", diagnostics)
    _write_csv(out / "rl_ablation.csv", report["ablation"])
    _write_csv(out / "ga_vs_rl.csv", report["ga_vs_rl"])
    md = _markdown(report, metric_keys)
    (out / "report.md").write_text(md, encoding="utf-8")
    try:
        _plots(summary, plan, tests, metric_keys, out)
        _ablation_plot(comps, plan, tests, out)
    except Exception as e:  # noqa: BLE001
        print(f"[plots] skipped: {e}")
    print(md)
    print(f"\nwritten to {out}: report.md, summary.csv, comparisons.csv, rl_ablation.csv, diagnostics.csv, "
          "per_run_scores.csv, results.json, *.png")


def _primary_analysis(comps: List[dict], S: dict, a) -> dict:
    """Pre-registered primary analysis: every RL/GA method vs the SFT model it started from, on ONE
    metric and ONE test set (default chrF++ on POOLED), Holm-corrected over these comparisons only,
    plus a TOST equivalence test (is the effect inside +/- margin?)."""
    from significance import holm, tost
    rows = [c for c in comps if c["test"] == a.primary_test and c["metric"] == a.primary_metric
            and c["base_a"] == c["base_b"] and c["family"] == "main"
            and (any(c["question"].startswith(q) for q in a.primary_questions) if a.primary_questions
                 else (c["a"].startswith(c["b"] + "+") or c["question"].startswith("CoGrad effect")))]
    adj = holm({str(i): c.get("p_primary") for i, c in enumerate(rows)})
    out = []
    for i, c in enumerate(rows):
        a_sc = {s: v[c["test"]][c["metric"]] for s, v in S[(c["base_a"], c["a"])].items() if c["test"] in v}
        b_sc = {s: v[c["test"]][c["metric"]] for s, v in S[(c["base_b"], c["b"])].items() if c["test"] in v}
        eq = (tost(list(a_sc.values()), margin=a.equivalence_margin, constant=b_sc["fixed"]) if "fixed" in b_sc
              else tost(a_sc, b_sc, a.equivalence_margin))
        bs = c.get("bootstrap") or {}
        p = adj[str(i)]
        boot_sig = bool(bs) and (bs["ci95"][0] > 0 or bs["ci95"][1] < 0)
        if p is not None and p < a.alpha and boot_sig:
            verdict = "significant " + ("improvement" if c["delta_mean"] > 0 else "degradation")
        elif eq.get("p_tost") is not None and eq["p_tost"] < a.alpha:
            verdict = f"equivalent (within ±{a.equivalence_margin})"
        else:
            verdict = "inconclusive"
        out.append({"base": c["base_a"], "system": c["a"], "vs": c["b"], "runs": c["runs_a"],
                    "delta": c["delta_mean"], "test": c.get("primary_test"), "p": c.get("p_primary"),
                    "p_holm": p, "ci95": bs.get("ci95"), "p_tost": eq.get("p_tost"), "verdict": verdict,
                    "level": c.get("level")})
    return {"metric": a.primary_metric, "test": a.primary_test, "margin": a.equivalence_margin, "rows": out}


def _target_check(comps: List[dict], a) -> dict:
    """Is each trained system more than `target_gain` points above off-the-shelf on sacreBLEU, chrF++
    and METEOR (primary test set)?  'met' = the bootstrap 95% CI lies entirely above the target."""
    rows = []
    for c in comps:
        if c["b"] != "off-the-shelf" or c["test"] != a.primary_test or c["metric"] not in ("bleu", "chrf++", "meteor") \
                or c["base_a"] != c["base_b"] or c["family"] != "main":
            continue
        bs = c.get("bootstrap") or {}
        ci = bs.get("ci95")
        rows.append({"base": c["base_a"], "system": c["a"], "metric": c["metric"], "delta": c["delta_mean"],
                     "ci95": ci, "runs": c["runs_a"],
                     "status": ("met" if ci and ci[0] > a.target_gain else
                                "not met" if ci and ci[1] < a.target_gain else
                                "undecided" if ci else ("point estimate above" if c["delta_mean"] > a.target_gain
                                                        else "point estimate below"))})
    return {"target": a.target_gain, "test": a.primary_test, "rows": rows}


def _write_csv(path: Path, rows: List[dict], keys: Optional[List[str]] = None):
    keys = keys or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        if not keys:  # empty but parseable
            f.write("empty\n")
            return
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------------- #
# diagnostics, validity flags, verdicts
# --------------------------------------------------------------------------- #
def _diagnostics(plan: dict, runs: Path, tests: List[str]) -> List[dict]:
    """One row per training run (SFT and each RL method) from done.json + token stats."""
    from rl_methods import method_dir, method_label
    rows = []
    for base in plan["bases"]:
        for variant in plan_variants(plan):
            for seed in plan["seeds"]:
                unit = runs / base / variant / f"seed{seed}"
                sp = unit / "sft" / "done.json"
                if not sp.exists():
                    continue
                sft = json.loads(sp.read_text())
                row = {"stage": "sft", "base": base, "variant": variant, "seed": seed, "method": "",
                       "system": ft(variant), "dev_start": sft.get("init_dev_chrf++"),
                       "dev_best": sft.get("best_dev_chrf++"), "dev_final": sft.get("final_dev_chrf++"),
                       "best_at": f"{sft.get('best_phase')} {sft.get('best_step')}",
                       "beat_start": sft.get("beat_init", not sft.get("best_is_init")),
                       "updates": f"{sft.get('updates_done')}/{sft.get('updates_planned')}"}
                if vocab_of(variant) == "morph":
                    row["new_tok_share_dev"] = sft.get("best_new_token_share")
                    row["new_tok_share_refs"] = sft.get("ref_new_token_share")
                    row["tf_new_acc"] = sft.get("best_tf_new_acc")
                    row["tf_new_prob"] = sft.get("best_tf_new_prob")
                    shares = []
                    for t in tests:
                        ts = unit / "sft" / "hyps" / f"{t}.sw.tokstats.json"
                        if ts.exists():
                            d = json.loads(ts.read_text())
                            row[f"new_tok_share_{t}"] = d.get("new_token_share")
                            if d.get("new_token_share") is not None and d.get("ref_new_token_share"):
                                shares.append(d["new_token_share"] / d["ref_new_token_share"])
                    ratio = (row["new_tok_share_dev"] / row["new_tok_share_refs"]
                             if row.get("new_tok_share_dev") is not None and row.get("new_tok_share_refs") else None)
                    row["adoption_ratio"] = round(sum(shares) / len(shares), 3) if shares else (
                        round(ratio, 3) if ratio is not None else None)
                rows.append(row)
                for m in rl_methods_for(plan, base, variant):
                    rp = mpath(unit, m) / "done.json"
                    if not rp.exists():
                        continue
                    rl = json.loads(rp.read_text())
                    hist = rl.get("history", [])
                    kls = [h["kl"] for h in hist if h.get("kl") is not None]
                    rows.append({"stage": mroot(m), "evaluations": rl.get("evaluations"), "base": base, "variant": variant, "seed": seed, "method": m,
                                 "system": rl_sys(variant, method_label(m)), "dev_start": rl.get("init_dev_chrf++"),
                                 "dev_best": rl.get("best_dev_chrf++"),
                                 "dev_final": hist[-1].get("dev_chrf++") if hist else None,
                                 "best_at": f"{'generation' if mroot(m) == 'ga' else 'update'} {rl.get('best_update')}",
                                 "beat_start": rl.get("beat_init", not rl.get("best_is_init")),
                                 "updates": rl.get("updates_done"), "minutes": rl.get("minutes"),
                                 "oom_skips": rl.get("oom_skips"), "kl_last": kls[-1] if kls else None,
                                 "skipped_groups": sum(h.get("skipped_groups", 0) or 0 for h in hist),
                                 "reward": rl.get("reward")})
    return rows


def _morph_adoption(diag: List[dict]) -> Dict[str, Optional[float]]:
    """base -> mean adoption ratio (generated new-token share / reference share) of FT-Morph runs."""
    out: Dict[str, list] = {}
    for d in diag:
        if d["stage"] == "sft" and vocab_of(d["variant"]) == "morph" and d.get("adoption_ratio") is not None:
            out.setdefault(d["base"], []).append(d["adoption_ratio"])
    return {b: sum(v) / len(v) for b, v in out.items()}


def _flags(rec, S, H, meta, diag, adopt, ka, kb, a_sc, b_sc, t) -> List[str]:
    flags = []
    if "fixed" not in b_sc and _identical(H, ka, kb, list(a_sc), list(b_sc), t):
        flags.append("identical outputs: the two systems produced the same translations, so this is not a test")
    involves_morph = "Morph" in ka[1] or "Morph" in kb[1]
    if involves_morph and "morphology" in rec["question"] or (involves_morph and "full method" in rec["question"]):
        r = adopt.get(rec["base_a"] if "Morph" in ka[1] else rec["base_b"])
        if r is not None and r < 0.2:
            flags.append(f"morph tokens barely used (generated/reference share {r:.2f}): "
                         "this does not test the morphology-aware vocabulary")
    for key in (ka, kb):
        m = meta.get(key, {})
        if m.get("kind") == "ft":
            runs_ = [d for d in diag if d["stage"] == "sft" and d["base"] == key[0] and d["system"] == key[1]]
            below = sum(1 for d in runs_ if d.get("beat_start") is False)
            if below:
                flags.append(f"{key[1]} ({key[0]}) is below its starting model on dev in {below}/{len(runs_)} runs")
    if rec["runs_a"] < 2 or rec["runs_b"] < 2 and "fixed" not in b_sc:
        flags.append("fewer than 2 runs on a side: seed variation is not assessed")
    return flags


def _verdict(c: dict, alpha: float) -> str:
    p = c.get("p_holm")
    if p is None:
        return "no test (needs ≥2 runs or a bootstrap metric)"
    bs = c.get("bootstrap")
    direction = "higher" if c["delta_mean"] > 0 else "lower"
    boot_sig = bs is None or bs["ci95"][0] > 0 or bs["ci95"][1] < 0
    if any(f.startswith("identical outputs") for f in c.get("flags", [])):
        return "not testable (identical outputs)"
    if c.get("level") == "test-set only":
        return f"significantly {direction} (test-set level only)" if p < alpha and boot_sig else \
            "not significant (test-set level)"
    if p < alpha and boot_sig:
        return f"significantly {direction}"
    if p < alpha:
        return "seed-level only"
    if bs is not None and boot_sig:
        return f"not significant across seeds (bootstrap CI excludes 0, {direction})"
    return "not significant"


def _f(x, nd=2):
    return "–" if x is None else (str(x) if isinstance(x, int) else f"{x:.{nd}f}")


def _fs(x, nd=2):
    return "–" if x is None else f"{x:+.{nd}f}"


# --------------------------------------------------------------------------- #
# written interpretation + ablation summary
# --------------------------------------------------------------------------- #
def _interpret(r: dict, plan: dict) -> List[dict]:
    """One entry per main question: a plain-language answer built from the verdicts."""
    names = dict(METRICS)
    from rl_methods import method_label
    P = method_label(plan.get("primary_rl") or "grpo")
    comps = [c for c in r["comparisons"] if c["family"] in ("main", "ga-vs-rl")
             or (c["family"] == "ablation" and c["question"].startswith(f"{P} vs "))]
    out = []
    for q in dict.fromkeys(c["question"] for c in comps):
        cs = [c for c in comps if c["question"] == q and c["test"] not in RAW_TESTS and c["metric"] in HEADLINE_METRICS]
        if not cs:
            continue
        cells = {}
        for c in cs:
            cells.setdefault((c["base_a"], c["test"]), []).append(c)
        lines = []
        count = {"gain": 0, "loss": 0, "lean_up": 0, "lean_down": 0, "disagree": 0, "single": 0, "none": 0}
        for (base, t), group in cells.items():
            group.sort(key=lambda c: HEADLINE_METRICS.index(c["metric"]))
            need = len(group) // 2 + 1          # majority of the headline metrics (2 of 3)
            sig_up = [c for c in group if c["verdict"].startswith("significantly") and c["delta_mean"] > 0]
            sig_dn = [c for c in group if c["verdict"].startswith("significantly") and c["delta_mean"] < 0]
            lean = [c for c in group if c["verdict"].startswith("not significant across seeds")]
            any_up = sig_up + [c for c in lean if c["delta_mean"] > 0]
            any_dn = sig_dn + [c for c in lean if c["delta_mean"] < 0]
            nm = lambda cs_: ", ".join(names[c["metric"]] for c in cs_)
            if len(sig_up) >= need and not any_dn:
                head, k = "significant gain", "gain"
            elif len(sig_dn) >= need and not any_up:
                head, k = "significant loss", "loss"
            elif any_up and any_dn:
                head, k = f"metrics disagree (higher: {nm(any_up)}; lower: {nm(any_dn)})", "disagree"
            elif len(any_up) >= need:
                head, k = (f"higher on the test set (bootstrap CI excludes 0 for {nm(any_up)}), but not significant "
                           f"across {group[0]['runs_a']} seeds"), "lean_up"
            elif len(any_dn) >= need:
                head, k = (f"lower on the test set (bootstrap CI excludes 0 for {nm(any_dn)}), but not significant "
                           f"across {group[0]['runs_a']} seeds"), "lean_down"
            elif sig_up or sig_dn:
                head, k = (f"significant {'gain' if sig_up else 'loss'} on {nm(sig_up or sig_dn)} only; not supported "
                           "by the other metrics"), "single"
            else:
                head, k = "no significant difference", "none"
            count[k] += 1
            parts = []
            for c in group:
                bs = c.get("bootstrap")
                ci = f" [{bs['ci95'][0]:+.2f}, {bs['ci95'][1]:+.2f}]" if bs else ""
                parts.append(f"{names[c['metric']]} {c['delta_mean']:+.2f}{ci}, p(Holm) {_f(c.get('p_holm'), 3)}")
            level = " (test-set level only)" if all(c.get("level") == "test-set only" for c in group) else ""
            lines.append(f"{base} · {t}: **{head}**{level} — " + "; ".join(parts))
        n_cells = len(cells)
        flags = sorted({f for c in cs for f in c.get("flags", [])})
        if count["gain"] == n_cells:
            verdict = "Yes"
        elif count["gain"] and not count["loss"]:
            verdict = "Partly"
        elif count["loss"] and not count["gain"]:
            verdict = "No (worse)"
        elif count["gain"] and count["loss"]:
            verdict = "Mixed"
        elif count["lean_up"] or count["lean_down"]:
            verdict = "Not established"
        else:
            verdict = "Not shown"
        labels = {"gain": "significant gain", "loss": "significant loss",
                  "lean_up": "consistently higher on the test set but not confirmed across seeds",
                  "lean_down": "consistently lower on the test set but not confirmed across seeds",
                  "disagree": "metrics disagree", "single": "a single metric only", "none": "no difference"}
        answer = f"{verdict}: " + "; ".join(f"{labels[k]} in {v} of {n_cells}" for k, v in count.items() if v) + " cells."
        if count["lean_up"] or count["lean_down"]:
            answer += f" More seeds are needed to confirm the consistent differences ({max(c['runs_a'] for c in cs)} so far)."
        if (count["gain"] or count["loss"]) and all(c.get("level") == "test-set only" for c in cs):
            answer += " (Test-set level only: one run per system, so training-seed variation is not assessed.)"
        if any("not a test" in f or "does not test" in f for f in flags):
            answer += " Caution: validity problems below mean this comparison does not test what it is meant to."
        out.append({"question": q, "answer": answer, "details": lines, "flags": flags})
    return out


def _ablation(r: dict, plan: dict, S: dict, diag: List[dict]) -> List[dict]:
    """Per (base, variant, method): Δ vs FT on each interpreted test (seed means), verdicts, run stats."""
    from rl_methods import DESCRIPTION, is_ga, method_label, parse_method
    import numpy as np
    rows = []
    tests = [t for t in r["tests"] if t not in RAW_TESTS] or list(r["tests"])
    for base in plan["bases"]:
        for v in plan_variants(plan):
            ftk = (base, ft(v))
            for m in rl_methods_for(plan, base, v):
                if is_ga(m):
                    continue
                key = (base, rl_sys(v, method_label(m)))
                if key not in S or ftk not in S:
                    continue
                row = {"base": base, "variant": v, "method": method_label(m), "spec": m,
                       "what": DESCRIPTION[parse_method(m)["name"]], "runs": len(S[key])}
                deltas = []
                for t in tests:
                    for mk in ("bleu", "chrf++"):
                        common = [s for s in S[key] if s in S[ftk] and t in S[key][s] and t in S[ftk][s]]
                        if not common:
                            continue
                        d = float(np.mean([S[key][s][t][mk] - S[ftk][s][t][mk] for s in common]))
                        row[f"d_{mk}_{t}"] = round(d, 3)
                        if mk == "bleu":
                            deltas.append(d)
                        c = next((c for c in r["comparisons"] if c["a"] == key[1] and c["b"] == ftk[1]
                                  and c["base_a"] == base and c["test"] == t and c["metric"] == mk), None)
                        if c:
                            row[f"verdict_{mk}_{t}"] = c["verdict"]
                row["mean_d_bleu"] = round(float(np.mean(deltas)), 3) if deltas else None
                runs_ = [d for d in diag if d["stage"] == "rl" and d["base"] == base and d["variant"] == v
                         and d["method"] == m]
                if runs_:
                    row["dev_gain"] = round(float(np.mean([(d["dev_best"] or 0) - (d["dev_start"] or 0)
                                                           for d in runs_])), 3)
                    row["minutes"] = round(float(np.mean([d.get("minutes") or 0 for d in runs_])), 1)
                    row["beat_sft_on_dev"] = f"{sum(bool(d.get('beat_start')) for d in runs_)}/{len(runs_)}"
                rows.append(row)
    rows.sort(key=lambda x: (x["base"], x["variant"], -(x["mean_d_bleu"] if x["mean_d_bleu"] is not None else -1e9)))
    return rows


def _ga_vs_rl(r: dict, plan: dict, S: dict, diag: List[dict]) -> List[dict]:
    """Side-by-side rows per (base, variant): FT, the RL methods, the GA methods (seed means ± SD, Δ vs FT)."""
    from rl_methods import is_ga, method_label
    import numpy as np
    rows = []
    tests = [t for t in r["tests"] if t not in RAW_TESTS] or list(r["tests"])
    P = method_label(plan.get("primary_rl") or "grpo")
    for base in plan["bases"]:
        for v in plan_variants(plan):
            specs = rl_methods_for(plan, base, v)
            if not any(is_ga(m) for m in specs):
                continue
            ftk = (base, ft(v))
            entries = [("SFT", None, ft(v))] + [("RL", m, rl_sys(v, method_label(m))) for m in specs if not is_ga(m)] \
                + [("GA", m, rl_sys(v, method_label(m))) for m in specs if is_ga(m)]
            for kind, spec, system in entries:
                key = (base, system)
                if key not in S:
                    continue
                row = {"base": base, "variant": v, "optimiser": kind, "system": system, "runs": len(S[key]),
                       "primary_rl": bool(spec) and method_label(spec) == P}
                for t in tests:
                    for mk in ("bleu", "chrf++", "meteor"):
                        vals = [S[key][s][t][mk] for s in S[key] if t in S[key][s]]
                        if vals:
                            row[f"{mk}_{t}"] = round(float(np.mean(vals)), 2)
                            row[f"{mk}_{t}_sd"] = round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else None
                        if spec and ftk in S:
                            common = [s for s in S[key] if s in S[ftk] and t in S[key][s] and t in S[ftk][s]]
                            if common:
                                row[f"d_{mk}_{t}"] = round(float(np.mean([S[key][s][t][mk] - S[ftk][s][t][mk]
                                                                          for s in common])), 2)
                    if kind == "GA":
                        c = next((c for c in r["comparisons"] if c["family"] == "ga-vs-rl" and c["a"] == system
                                  and c["b"] == rl_sys(v, P) and c["base_a"] == base and c["test"] == t
                                  and c["metric"] == "bleu"), None)
                        if c:
                            row[f"vs_rl_{t}"] = c["verdict"]
                runs_ = [d for d in diag if d["base"] == base and d["variant"] == v and d.get("system") == system
                         and d["stage"] in ("rl", "ga")]
                if runs_:
                    row["minutes"] = round(float(np.mean([d.get("minutes") or 0 for d in runs_])), 1)
                rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _markdown(r: dict, metric_keys) -> str:
    from rl_methods import method_label
    names = dict(METRICS)
    plan = r["plan"]
    done_seeds = sorted({s for k, v in r["runs"].items() for s in v if s != "fixed"}, key=lambda x: int(x))
    L = ["# NLLB / AfriNLLB English→Swahili: vocabulary × RL experiment\n",
         f"Planned seeds: {plan['seeds']} · seeds with results: {[int(s) for s in done_seeds] or 'none'} · "
         f"beam {plan['beam']} · α = {r['alpha']} · primary RL method: {method_label(plan.get('primary_rl') or 'grpo')} · "
         "test sets: " + ", ".join(f"{t} (n={n})" for t, n in r["tests"].items()) + "\n"]
    # ---- pre-registered primary analysis ----
    pr = r.get("primary") or {}
    if pr.get("rows"):
        names_ = dict(METRICS)
        L.append(f"\n## Primary analysis (pre-registered): {names_.get(pr['metric'], pr['metric'])} on {pr['test']}\n")
        L.append("The comparisons fixed before the runs, on one metric and one test set; Holm correction across "
                 "these comparisons only. TOST tests equivalence "
                 f"within ±{pr['margin']} points (an \"equivalent\" verdict is a positive finding of no practical "
                 "effect). Everything after this section is secondary/exploratory.\n")
        L.append("| Base | System | vs | runs | Δ | test | p | p (Holm) | bootstrap 95% CI | p (TOST) | verdict |")
        L.append("|---|---|---|---:|---:|---|---:|---:|---|---:|---|")
        for x in pr["rows"]:
            ci = f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]" if x.get("ci95") else "–"
            L.append(f"| {x['base']} | {x['system']} | {x['vs']} | {x['runs']} | {x['delta']:+.2f} | {x['test'] or '–'} | "
                     f"{_f(x['p'], 4)} | {_f(x['p_holm'], 4)} | {ci} | {_f(x['p_tost'], 4)} | **{x['verdict']}** |")
    # ---- target check ----
    tg = r.get("target") or {}
    if tg.get("rows"):
        names_ = dict(METRICS)
        L.append(f"\n## Target check: more than +{tg['target']:g} points over off-the-shelf on {tg['test']}\n")
        L.append("met = the whole bootstrap 95% CI of the gain is above the target; not met = the whole CI is below "
                 "it; undecided = the CI contains the target.\n")
        L.append("| Base | System | runs | metric | Δ vs off-the-shelf | 95% CI | target |")
        L.append("|---|---|---:|---|---:|---|---|")
        for x in tg["rows"]:
            ci = f"[{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]" if x.get("ci95") else "–"
            L.append(f"| {x['base']} | {x['system']} | {x['runs']} | {names_[x['metric']]} | {x['delta']:+.2f} | {ci} | "
                     f"**{x['status']}** |")
    # ---- interpretation ----
    L.append("\n## Interpretation\n")
    L.append("How to read this: a difference is called significant only if its Holm-adjusted p-value is below "
             f"{r['alpha']} **and** the bootstrap 95% CI of the difference excludes 0. With ≥2 matched seeds the "
             "p-value comes from a paired t-test over seeds (or a one-sample t-test against the deterministic "
             "off-the-shelf score); with one run per system only the bootstrap over test sentences is available, "
             "which ignores training-seed variation (marked *test-set level only*). Raw GoURMET-test is excluded "
             "from the interpretation (largely misaligned). Δ = A − B, with the bootstrap CI in brackets.\n")
    if not r["interpretation"]:
        L.append("_No comparison has results on both sides yet._\n")
    for it in r["interpretation"]:
        L.append(f"**{it['question']}** — {it['answer']}\n")
        for line in it["details"]:
            L.append(f"- {line}")
        for f in it["flags"]:
            L.append(f"- ⚠ {f}")
        L.append("")
    # ---- GA vs RL ----
    gv = r.get("ga_vs_rl") or []
    if gv:
        tests = [t for t in r["tests"] if t not in RAW_TESTS] or list(r["tests"])
        L.append("\n## GA vs RL, side by side\n")
        L.append("Both optimisers start from the same SFT checkpoint of each seed and are scored on the same test "
                 "sets. They share nothing else: RL uses gradients, sampled training pairs, a per-sentence chrF++ "
                 "reward and dev[0:N] for selection; the GA uses no gradients and no training data, only a "
                 "corpus-level BLEU/chrF++ fitness on a separate slice of the dev file and a further disjoint slice "
                 "for selection. Cells: mean over seeds (± SD), Δ vs SFT in brackets. Verdict = GA vs the primary "
                 "RL method on sacreBLEU (family ga-vs-rl, Holm + bootstrap).\n")
        L.append("| Base | Variant | Optimiser | System | runs | " + " | ".join(
            f"sacreBLEU {t} | chrF++ {t} | METEOR {t}" for t in tests) + " | GA vs RL (sacreBLEU) | min/run |")
        L.append("|---|---|---|---|---:|" + "---:|---:|---:|" * len(tests) + "---|---:|")
        for x in gv:
            cells = []
            for t in tests:
                for mk in ("bleu", "chrf++", "meteor"):
                    m_ = x.get(f"{mk}_{t}")
                    sd = x.get(f"{mk}_{t}_sd")
                    d = x.get(f"d_{mk}_{t}")
                    cells.append("–" if m_ is None else f"{m_:.2f}" + (f" ± {sd:.2f}" if sd is not None else "")
                                 + (f" ({d:+.2f})" if d is not None else ""))
            vs = "; ".join(f"{t}: {x[f'vs_rl_{t}']}" for t in tests if x.get(f"vs_rl_{t}")) or "–"
            name = x["system"] + (" (primary)" if x.get("primary_rl") else "")
            L.append(f"| {x['base']} | {VNAME[x['variant']]} | {x['optimiser']} | {name} | {x['runs']} | "
                     + " | ".join(cells) + f" | {vs} | {_f(x.get('minutes'), 1)} |")
    # ---- ablation ----
    abl = r["ablation"]
    if abl:
        tests = [t for t in r["tests"] if t not in RAW_TESTS] or list(r["tests"])
        L.append("\n## RL ablation (Δ vs the SFT model it started from, mean over seeds)\n")
        L.append("Ranked by mean ΔsacreBLEU over the test sets. Verdicts are per comparison (family: RL ablation, "
                 "Holm within each metric × test set). The reward is computed from the reference (chrF++ by "
                 "default), so chrF++ gains partly reflect direct optimisation; sacreBLEU is the independent check.\n")
        hdr = "| Base | Variant | Method | runs | " + " | ".join(
            f"Δ sacreBLEU {t} | Δ chrF++ {t}" for t in tests) + " | dev Δ | beat SFT on dev | min/run | what |"
        L.append(hdr)
        L.append("|---|---|---|---:|" + "---:|---:|" * len(tests) + "---:|---|---:|---|")
        for x in abl:
            cells = []
            for t in tests:
                for mk in ("bleu", "chrf++"):
                    d = x.get(f"d_{mk}_{t}")
                    v = x.get(f"verdict_{mk}_{t}", "")
                    mark = "**" if v.startswith("significantly") else ""
                    cells.append(f"{mark}{_fs(d)}{mark}" + (" †" if "test-set level only" in v else ""))
            L.append(f"| {x['base']} | {VNAME[x['variant']]} | {x['method']} | {x['runs']} | " + " | ".join(cells)
                     + f" | {_fs(x.get('dev_gain'))} | {x.get('beat_sft_on_dev', '–')} | {_f(x.get('minutes'), 1)} | "
                     f"{x['what']} |")
        L.append("\n*Bold = significant (Holm + bootstrap). † = test-set level only (1 run). "
                 "Full tests in comparisons.csv (family = ablation).*\n")
        for base in plan["bases"]:
            for v in plan_variants(plan):
                rows = [x for x in abl if x["base"] == base and x["variant"] == v and x["mean_d_bleu"] is not None]
                if len(rows) >= 2:
                    best = rows[0]
                    sig = [k for k, val in best.items() if k.startswith("verdict_") and str(val).startswith(
                        "significantly higher")]
                    L.append(f"- {base} · {VNAME[v]}: best method **{best['method']}** (mean ΔsacreBLEU "
                             f"{best['mean_d_bleu']:+.2f} vs SFT); "
                             + (f"significant on {len(sig)} metric × test cell(s)." if sig else
                                "not significantly better than SFT on any test set."))
    # ---- runs completed ----
    L.append("\n## Runs completed\n")
    L.append("| Base | System | runs | seeds |")
    L.append("|---|---|---:|---|")
    for k, v in sorted(r["runs"].items()):
        b, s = k.split("|", 1)
        L.append(f"| {b} | {s} | {len(v)} | {', '.join(v)} |")
    # ---- score tables ----
    systems = list(dict.fromkeys(x["system"] for x in r["summary"]))
    order = ["off-the-shelf"] + [ft(v) for v in plan_variants(plan)]
    for v in plan_variants(plan):
        order += [s for s in systems if s.startswith(ft(v) + "+")]
    for t in r["tests"]:
        L.append(f"\n## {t}\n")
        L.append("Off-the-shelf: one deterministic run. Trained systems: mean ± SD [95% t-interval] over seeds.\n")
        L.append("| Base | System | runs | " + " | ".join(names[m] for m in metric_keys) + " |")
        L.append("|---|---|---:|" + "---:|" * len(metric_keys))
        for base in plan["bases"]:
            for cond in order:
                cells, n = [], None
                for mk in metric_keys:
                    s = next((x for x in r["summary"] if x["base"] == base and x["system"] == cond
                              and x["test"] == t and x["metric"] == mk), None)
                    if s is None:
                        cells.append("–")
                        continue
                    n = s["n_runs"]
                    cells.append(f"{s['mean']:.2f}" if s["sd"] is None else
                                 f"{s['mean']:.2f} ± {s['sd']:.2f} [{_f(s['ci95_low'])}, {_f(s['ci95_high'])}]")
                if n is not None:
                    L.append(f"| {base} | {cond} | {n} | " + " | ".join(cells) + " |")
        cs = [c for c in r["comparisons"] if c["test"] == t and c["family"] == "main"]
        if cs:
            L.append(f"\n**Main comparisons on {t}** (Δ = A − B)\n")
            L.append("| A | B | metric | runs A/B | Δ mean | test | p | p (Holm) | bootstrap Δ [95% CI] | verdict |")
            L.append("|---|---|---|---|---:|---|---:|---:|---|---|")
            for c in cs:
                bs = c.get("bootstrap")
                bst = f"{bs['delta']:+.2f} [{bs['ci95'][0]:+.2f}, {bs['ci95'][1]:+.2f}]" if bs else "–"
                L.append(f"| {c['base_a']} {c['a']} | {c['base_b']} {c['b']} | {names[c['metric']]} | "
                         f"{c['runs_a']}/{c['runs_b']} | {c['delta_mean']:+.2f} | {c.get('primary_test', '–')} | "
                         f"{_f(c.get('p_primary'), 4)} | {_f(c.get('p_holm'), 4)} | {bst} | {c['verdict']} |")
    # ---- diagnostics ----
    d = r.get("diagnostics") or []
    sft_rows = [x for x in d if x["stage"] == "sft"]
    if sft_rows:
        L.append("\n## Training diagnostics: SFT (dev chrF++, greedy)\n")
        L.append("| Base | Variant | Seed | start → best (final) | best at | beat start? | new-token share dev / refs | "
                 "adoption ratio | teacher-forced top-1 on new tokens |")
        L.append("|---|---|---:|---|---|---|---|---:|---:|")
        for x in sft_rows:
            morph = vocab_of(x["variant"]) == "morph"
            L.append(f"| {x['base']} | {x['variant']} | {x['seed']} | {_f(x['dev_start'])} → {_f(x['dev_best'])} "
                     f"({_f(x['dev_final'])}) | {x['best_at']} | {'yes' if x['beat_start'] else '**no**'} | "
                     + (f"{_f(x.get('new_tok_share_dev'), 4)} / {_f(x.get('new_tok_share_refs'), 4)} | "
                        f"{_f(x.get('adoption_ratio'), 2)} | {_f(x.get('tf_new_acc'), 3)} |" if morph else "– | – | – |"))
        L.append("\n*adoption ratio = share of generated tokens that are new morph tokens ÷ the same share in the "
                 "references (1 = the model uses them as often as the references would; < 0.2 = effectively "
                 "unused). Teacher-forced top-1 = how often the gold new token is the model's first choice given "
                 "the reference prefix.*")
    rl_rows = [x for x in d if x["stage"] in ("rl", "ga")]
    if rl_rows:
        L.append("\n## Training diagnostics: RL and GA runs\n")
        L.append("*For GA runs, 'dev' is the GA-select slice of the dev file (disjoint from RL's dev slice), "
                 "'best at' is the generation, and the KL column is empty.*\n")
        L.append("| Base | Variant | Seed | Method | dev start → best | best at | beat SFT? | KL (last) | "
                 "skipped groups | OOM skips | minutes |")
        L.append("|---|---|---:|---|---|---|---|---:|---:|---:|---:|")
        for x in rl_rows:
            L.append(f"| {x['base']} | {x['variant']} | {x['seed']} | {method_label(x['method'])} | "
                     f"{_f(x['dev_start'])} → {_f(x['dev_best'])} | {x['best_at']} | "
                     f"{'yes' if x['beat_start'] else '**no**'} | {_f(x.get('kl_last'), 4)} | "
                     f"{_f(x.get('skipped_groups'))} | {_f(x.get('oom_skips'))} | {_f(x.get('minutes'), 1)} |")
    L += ["\n## Method notes\n",
          "- **sacreBLEU** is BLEU with sacreBLEU's 13a tokenisation (signature in results.json) — the number to "
          "cite. **BLEU (NLTK)** is NLTK corpus BLEU-4 on the same tokens with smoothing method 1.",
          "- **METEOR** uses NLTK's implementation with exact matching only (its stemming and WordNet stages are "
          "English-specific). Corpus METEOR = mean sentence score.",
          "- Model selection: FT and RL systems are the best *trained* checkpoint on dev chrF++ (the starting model "
          "is not eligible), so every FT/RL system differs from the model it started from.",
          "- RL methods (rl_methods.py) are on-policy with one gradient step per batch of samples; PPO-style ratio "
          "clipping is therefore inactive and not used.",
          "- GoURMET-test is the original (largely misaligned) split; GoURMET-test-filtered keeps its LaBSE-aligned "
          "pairs and is the meaningful GoURMET number.",
          "- AfriNLLB was tuned on FLORES dev (layer selection) and trained on data that may overlap MAFAND/NTREX.",
          f"- Holm-Bonferroni family: main questions and RL ablation separately, × {r.get('holm_scope')}.",
          "- With few seeds the seed-level test has little power (3 seeds → 2 degrees of freedom); "
          "'seeds_for_80pct_power' in comparisons.csv estimates how many matched seeds a difference needs."]
    return "\n".join(L) + "\n"


def _plots(summary, plan, tests, metric_keys, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from rl_methods import method_label

    P = method_label(plan.get("primary_rl") or "grpo")
    vs = plan_variants(plan)
    order = (["off-the-shelf"] + [ft(v) for v in vs] + [rl_sys(v, P) for v in vs])[:8]
    # validated categorical palette (fixed order, one hue per system) + distinct markers,
    # so identity never depends on colour alone; the table in report.md is the text view
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    markers = ["s", "o", "D", "^", "v", "P", "X", "*"]
    bases = plan["bases"]
    for mk, label in METRICS:
        if mk not in metric_keys:
            continue
        fig, axes = plt.subplots(len(tests), len(bases), figsize=(5.2 * len(bases), 2.3 * len(tests)),
                                 squeeze=False, sharex="row")
        for i, t in enumerate(tests):
            for j, base in enumerate(bases):
                ax = axes[i][j]
                for k, cond in enumerate(order):
                    s = next((x for x in summary if x["base"] == base and x["system"] == cond
                              and x["test"] == t and x["metric"] == mk), None)
                    if s is None:
                        continue
                    y = len(order) - 1 - k
                    if s["ci95_low"] is not None:
                        ax.hlines(y, s["ci95_low"], s["ci95_high"], color=colors[k], linewidth=2)
                    ax.plot(s["mean"], y, marker=markers[k], color=colors[k], markersize=8, linestyle="none",
                            markeredgecolor="white", markeredgewidth=1.5)
                ax.set_yticks(range(len(order)))
                ax.set_yticklabels(list(reversed(order)), fontsize=9)
                _style(ax)
                ax.set_title(f"{base} · {t}", fontsize=10, loc="left", color="#3d3d3a")
                if i == len(tests) - 1:
                    ax.set_xlabel(f"{label} (mean, 95% CI over seeds)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"plot_{mk.replace('++', 'pp')}.png", dpi=150)
        plt.close(fig)


def _style(ax):
    ax.grid(axis="x", color="#e4e3dc", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)


def _ablation_plot(comps, plan, tests, out: Path):
    """Δ vs SFT (bootstrap 95% CI) per RL method: one panel per (base · variant) × test set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tlist = [t for t in tests if t not in RAW_TESTS] or list(tests)
    for mk, label in (("bleu", "sacreBLEU"), ("chrf++", "chrF++")):
        cells = []
        for base in plan["bases"]:
            for v in plan_variants(plan):
                rows = [c for c in comps if c["base_a"] == base and c["b"] == ft(v) and c["a"].startswith(ft(v) + "+")
                        and c["metric"] == mk]
                if len({c["a"] for c in rows}) >= 2:
                    cells.append((base, v, rows))
        if not cells:
            continue
        fig, axes = plt.subplots(len(cells), len(tlist), squeeze=False,
                                 figsize=(4.6 * len(tlist), 0.42 * max(len({c['a'] for c in cells[0][2]}), 3) + 1.4
                                          if len(cells) == 1 else 2.9 * len(cells)))
        for i, (base, v, rows) in enumerate(cells):
            meths = sorted({c["a"] for c in rows})
            for j, t in enumerate(tlist):
                ax = axes[i][j]
                ax.axvline(0, color="#8d8c86", linewidth=1)
                for y, m in enumerate(meths):
                    c = next((c for c in rows if c["a"] == m and c["test"] == t), None)
                    if not c:
                        continue
                    bs = c.get("bootstrap")
                    sig = c["verdict"].startswith("significantly")
                    if bs:
                        ax.hlines(y, bs["ci95"][0], bs["ci95"][1], color="#2a78d6", linewidth=2)
                    ax.plot(c["delta_mean"], y, marker="o", markersize=8, linestyle="none",
                            color="#2a78d6" if sig else "white", markeredgecolor="#2a78d6", markeredgewidth=1.5)
                ax.set_yticks(range(len(meths)))
                ax.set_yticklabels([m.split("+", 1)[1] for m in meths], fontsize=9)
                _style(ax)
                ax.set_title(f"{base} · {VNAME[v]} · {t}", fontsize=10, loc="left", color="#3d3d3a")
                ax.set_xlabel(f"Δ {label} vs FT-{VNAME[v]} (filled = significant)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"plot_ablation_{mk.replace('++', 'pp')}.png", dpi=150)
        plt.close(fig)


# --------------------------------------------------------------------------- #
REQUIRED_FILES = ["nllb_train.py", "nllb_morph_vocab.py", "hybrid_tokenizer.py", "metrics.py",
                  "significance.py", "flores_eval.py", "rl_methods.py", "rewards.py", "ga_optimize.py"]


def check_files():
    missing = [f for f in REQUIRED_FILES if not (HERE / f).exists()]
    if missing:
        sys.exit(f"Missing helper files in {HERE}: {', '.join(missing)}\n"
                 "Copy them from the project / pipeline zip into this folder and re-run.")


def main():
    check_files()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "prepare", "offshelf", "run", "analyze", "all"])
    ap.add_argument("--runs-dir", default="runs/nllb_morph_rl")
    ap.add_argument("--train-dir", help="output dir of build_clean_corpus.py")
    ap.add_argument("--bases", nargs="+", default=["nllb-600M", "afrinllb-548M"])
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS),
                    help="target vocabularies to run (default both)")
    ap.add_argument("--tests", nargs="+", default=["GoURMET-test", "GoURMET-test-filtered", "FLORES-devtest"],
                    help="any of GoURMET-test, GoURMET-test-filtered, FLORES-devtest, FLORES-dev, "
                         "MAFAND-test, NTREX, TICO-19")
    ap.add_argument("--max-test-sentences", type=int, default=2000,
                    help="larger test sets are reduced to a fixed random subset of this size")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--sft-args", dest="sft_args_str", default=None, help="extra args for `nllb_train.py sft`")
    ap.add_argument("--rl-args", dest="rl_args_str", default=None, help="extra args for `nllb_train.py rl`")
    ap.add_argument("--ga-args", dest="ga_args_str", default=None, help="extra args for `ga_optimize.py`")
    ap.add_argument("--cograd-args", dest="cograd_args_str", default=None,
                    help='extra `nllb_train.py sft` args for the -cg variants, e.g. "--cograd-tasks mt,rev,dae '
                         '--cograd-weights 1,0.5,0.5 --cograd-gamma 0.05"')
    ap.add_argument("--rl-grid", default=None,
                    help='JSON: which RL method specs run where, e.g. \'{"*": ["grpo"], "nllb-600M:bpe": '
                         '["mrt", "rloo", "dpo"]}\' (keys: *, base:variant, base:*, *:variant)')
    ap.add_argument("--primary-rl", default=None, help="RL method spec used in the main comparisons")
    ap.add_argument("--morph-max-new", type=int, default=4000)
    ap.add_argument("--morph-min-count", type=int, default=20)
    ap.add_argument("--morph-protect-top-k", type=int, default=1000)
    ap.add_argument("--max-units", type=int, default=None, help="(seed, base, variant) units per session")
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new training runs after this time")
    ap.add_argument("--skip-rl", action="store_true")
    ap.add_argument("--prune", action=argparse.BooleanOptionalAction, default=True,
                    help="delete a unit's SFT checkpoint once all its RL methods are done (~2.4 GB); "
                         "--no-prune keeps it so RL methods can be added later")
    ap.add_argument("--keep-rl-checkpoints", action="store_true",
                    help="keep RL checkpoints after decoding (default: deleted, ~2.4 GB each)")
    ap.add_argument("--batch-size", type=int, default=32, help="decoding batch size")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--holm-scope", choices=["metric-test", "metric", "all"], default="metric-test",
                    help="Holm-Bonferroni family within main / ablation: per metric and test set (default), "
                         "per metric, or all")
    ap.add_argument("--pool", action=argparse.BooleanOptionalAction, default=True,
                    help="add a POOLED test set (all non-raw test sets concatenated)")
    ap.add_argument("--primary-metric", default="chrf++", choices=[m for m, _ in METRICS])
    ap.add_argument("--primary-test", default="POOLED", help="test set of the pre-registered primary analysis")
    ap.add_argument("--primary-questions", nargs="+", default=None,
                    help="question prefixes that form the primary analysis (default: each RL/GA method vs its SFT "
                         "model, and the CoGrad effect)")
    ap.add_argument("--equivalence-margin", type=float, default=0.5, help="TOST margin in metric points")
    ap.add_argument("--target-gain", type=float, default=5.0,
                    help="gain over off-the-shelf (points) checked for sacreBLEU, chrF++ and METEOR")
    ap.add_argument("--bootstrap", type=int, default=2000,
                    help="bootstrap resamples (the smallest attainable two-sided p is 2/N, before Holm)")
    ap.add_argument("--spbleu", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    plan = load_plan(a)
    if a.stage in ("prepare", "all"):
        stage_prepare(plan, a)
        plan = json.loads((Path(a.runs_dir) / "plan.json").read_text())
    if a.stage in ("offshelf", "all"):
        stage_offshelf(plan, a)
    if a.stage in ("run", "all"):
        if "assets" not in plan:
            sys.exit("run the `prepare` stage first")
        stage_run(plan, a)
    if a.stage in ("analyze", "all"):
        stage_analyze(plan, a)


if __name__ == "__main__":
    main()
