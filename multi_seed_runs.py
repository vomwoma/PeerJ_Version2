#!/usr/bin/env python
"""
Multiple independent training runs + statistical significance across runs.

Trains every configuration (e.g. hybrid Morfessor+BPE, BPE-only control) with
several random seeds, evaluates every run on the GoURMET test split and FLORES,
and tests whether differences hold up across seeds *and* test sentences.

Stages (each is resumable; finished work is detected and skipped):

  plan      record configs, seeds and shared training arguments in RUNS/plan.json
  train     train every (seed, config) pair with train_hybrid.py; seeds are the
            outer loop, so an interrupted session still leaves matched pairs
  evaluate  translate GoURMET test + FLORES with every run (and NLLB-200 /
            M2M-100 once, since they are deterministic) and score them
  analyze   seed-level statistics, multi-seed bootstrap, Holm correction ->
            RUNS/analysis/significance.md (+ .json, .csv)
  all       plan (if needed) + train + evaluate + analyze

Example (Colab; repeat the same command after a disconnect and it continues)
---------------------------------------------------------------------------
python multi_seed_runs.py all --runs-dir runs/multiseed \\
    --config hybrid data/hybrid_morf_bpe --config bpe_only data/bpe_fixed_only \\
    --seeds 1 2 3 4 5 \\
    --train-args "--epochs 40 --batch-size 128 --lr 3e-4 --warmup-steps 4000 --patience 8 \\
                  --d-model 512 --n-layers 6 --n-heads 8 --d-ff 2048 --max-len 128 --test-beam 5" \\
    --datasets gourmet flores --baselines nllb-600M m2m-418M --beam 5

# limit GPU time per session: train at most 2 runs, then stop
python multi_seed_runs.py train --runs-dir runs/multiseed --max-runs 2
# analyse whatever is finished so far
python multi_seed_runs.py analyze --runs-dir runs/multiseed
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

HERE = Path(__file__).resolve().parent
METRICS = ("bleu", "chrf++", "spbleu", "comet")
BOOTSTRAP_METRICS = ("bleu", "chrf++")


def read_lines(p) -> List[str]:
    lines = Path(p).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def write_lines(p, lines):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(x.replace("\n", " ") for x in lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# plan
# --------------------------------------------------------------------------- #
def load_or_create_plan(args) -> dict:
    runs = Path(args.runs_dir)
    plan_path = runs / "plan.json"
    if plan_path.exists():
        plan = json.loads(plan_path.read_text())
        changed = False
        # allow adding seeds / configs later; never silently change training args
        for name, data_dir in (args.config or []):
            if name not in plan["configs"]:
                plan["configs"][name] = data_dir
                changed = True
        for s in (args.seeds or []):
            if s not in plan["seeds"]:
                plan["seeds"].append(s)
                changed = True
        if args.train_args is not None and shlex.split(args.train_args) != plan["train_args"]:
            sys.exit("plan.json already fixes the training arguments; runs with different settings are "
                     "not comparable. Use a new --runs-dir to change them.")
        if changed:
            plan_path.write_text(json.dumps(plan, indent=2))
        return plan
    if not args.config or not args.seeds:
        sys.exit("first call must define --config NAME DATA_DIR (repeatable) and --seeds")
    plan = {"configs": {n: d for n, d in args.config}, "seeds": list(args.seeds),
            "train_args": shlex.split(args.train_args or ""), "created": time.strftime("%Y-%m-%d %H:%M"),
            "reference": args.config[0][0]}
    for flag in ("--seed", "--save-dir", "--data-dir"):
        if flag in plan["train_args"]:
            sys.exit(f"{flag} is set per run by this script; remove it from --train-args")
    runs.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2))
    print(f"plan written: {plan_path}")
    return plan


def run_dir(runs: Path, name: str, seed: int) -> Path:
    return runs / name / f"seed{seed}"


def is_trained(rd: Path) -> bool:
    return (rd / "best.pt").exists() and (rd / "gourmet_test_metrics.json").exists()


# --------------------------------------------------------------------------- #
# train
# --------------------------------------------------------------------------- #
def stage_train(plan: dict, args):
    runs = Path(args.runs_dir)
    done_now = 0
    failures = []
    for seed in plan["seeds"]:
        for name, data_dir in plan["configs"].items():
            rd = run_dir(runs, name, seed)
            if is_trained(rd):
                continue
            if args.max_runs is not None and done_now >= args.max_runs:
                print(f"--max-runs {args.max_runs} reached; re-run to continue")
                return failures
            rd.mkdir(parents=True, exist_ok=True)
            cmd = [sys.executable, str(HERE / "train_hybrid.py"), "--data-dir", str(Path(data_dir).resolve()),
                   "--save-dir", str(rd.resolve()), "--seed", str(seed)] + plan["train_args"]
            if (rd / "last.pt").exists():
                cmd.append("--resume")
            print(f"\n=== train {name} seed={seed} ===\n{' '.join(shlex.quote(c) for c in cmd)}")
            t0 = time.time()
            with open(rd / "train.log", "a", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                        bufsize=1)
                for line in proc.stdout:
                    print(line, end="")
                    log.write(line)
                rc = proc.wait()
            if rc != 0 or not is_trained(rd):
                failures.append((name, seed, rc))
                print(f"!!! {name} seed={seed} failed (exit {rc}); see {rd / 'train.log'}")
                if args.stop_on_error:
                    sys.exit(1)
            else:
                (rd / "run_info.json").write_text(json.dumps(
                    {"config": name, "seed": seed, "data_dir": data_dir, "cmd": cmd,
                     "minutes": round((time.time() - t0) / 60, 1)}, indent=2))
            done_now += 1
    return failures


# --------------------------------------------------------------------------- #
# evaluate
# --------------------------------------------------------------------------- #
def load_test_sets(plan: dict, args) -> Dict[str, tuple]:
    sets = {}
    if "gourmet" in args.datasets:
        refs_by_cfg = {}
        for name, d in plan["configs"].items():
            refs_by_cfg[name] = hashlib.md5(Path(d, "test.sw").read_bytes()).hexdigest()
        if len(set(refs_by_cfg.values())) > 1:
            sys.exit(f"test.sw differs between configs {refs_by_cfg}: scores would not be comparable")
        d = next(iter(plan["configs"].values()))
        sets[args.test_name] = (read_lines(Path(d, "test.en")), read_lines(Path(d, "test.sw")))
    for name, src_f, ref_f in args.extra_test:
        s, t = read_lines(src_f), read_lines(ref_f)
        if len(s) != len(t):
            sys.exit(f"--extra-test {name}: {len(s)} sources vs {len(t)} references")
        sets[name] = (s, t)
    if "flores" in args.datasets:
        from flores_eval import load_flores
        s, t, prov = load_flores(args.flores_split, flores_dir=args.flores_dir, source=args.flores_source,
                                 hf_token=args.hf_token)
        print(f"FLORES {args.flores_split}: {len(s)} sentences ({prov})")
        sets[f"FLORES-{args.flores_split}"] = (s, t)
    return sets


def stage_evaluate(plan: dict, args):
    import torch
    from hybrid_tokenizer import HybridTokenizer
    from metrics import score_corpus
    from nmt_utils import load_model, translate

    runs = Path(args.runs_dir)
    sets = load_test_sets(plan, args)
    for ds, (_, refs) in sets.items():  # analyze reads references from here
        write_lines(runs / "_refs" / f"{ds}.sw", refs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_beam = _train_arg(plan, "--test-beam", 5)

    def score_and_save(score_path, ds, hyps, srcs, refs):
        scores = json.loads(score_path.read_text()) if score_path.exists() else {}
        if ds not in scores or (args.comet and scores[ds].get("comet") is None) or args.rescore:
            scores[ds] = score_corpus(hyps, refs, srcs=srcs, comet=args.comet)
            score_path.write_text(json.dumps(scores, indent=2))
        return scores[ds]

    # ---- trained runs ----
    for name, data_dir in plan["configs"].items():
        for seed in plan["seeds"]:
            rd = run_dir(runs, name, seed)
            if not is_trained(rd):
                print(f"[skip] {name} seed={seed}: not trained yet")
                continue
            loaded = None
            for ds, (srcs, refs) in sets.items():
                hyp_path = rd / "eval" / f"{ds}.hyp.sw"
                if not hyp_path.exists() or len(read_lines(hyp_path)) != len(srcs) or args.overwrite:
                    reuse = rd / "gourmet_test.hyp.sw"
                    if (ds == args.test_name and train_beam == args.beam and reuse.exists()
                            and len(read_lines(reuse)) == len(srcs) and not args.overwrite):
                        hyps = read_lines(reuse)
                    else:
                        if loaded is None:
                            model, _, _ = load_model(str(rd / "best.pt"), device)
                            loaded = (model, HybridTokenizer.load(data_dir))
                        print(f"[translate] {name} seed={seed} {ds}")
                        hyps = translate(loaded[0], loaded[1], srcs, device, batch_size=args.batch_size,
                                         beam_size=args.beam, progress=True)
                    write_lines(hyp_path, hyps)
                hyps = read_lines(hyp_path)
                m = score_and_save(rd / "eval" / "scores.json", ds, hyps, srcs, refs)
                print(f"{name:12s} seed={seed:<3} {ds:15s} BLEU {m['bleu']:6.2f} chrF++ {m['chrf++']:6.2f} "
                      f"spBLEU {m.get('spbleu')}")
            if loaded is not None:
                del loaded
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # ---- deterministic pretrained baselines (one run each) ----
    if args.baselines:
        from baseline_comparison import translate_hf
        for b in args.baselines:
            bd = runs / "_baselines" / b
            for ds, (srcs, refs) in sets.items():
                hyp_path = bd / f"{ds}.hyp.sw"
                if not hyp_path.exists() or len(read_lines(hyp_path)) != len(srcs) or args.overwrite:
                    print(f"[translate] {b} {ds}")
                    write_lines(hyp_path, translate_hf(b, srcs, args.beam, args.batch_size))
                m = score_and_save(bd / "scores.json", ds, read_lines(hyp_path), srcs, refs)
                print(f"{b:12s} {'':8s} {ds:15s} BLEU {m['bleu']:6.2f} chrF++ {m['chrf++']:6.2f}")
    (runs / "eval_info.json").write_text(json.dumps(
        {"beam": args.beam, "datasets": list(sets), "baselines": args.baselines or []}, indent=2))


def _train_arg(plan, flag, default):
    a = plan["train_args"]
    return int(a[a.index(flag) + 1]) if flag in a else default


# --------------------------------------------------------------------------- #
# analyze
# --------------------------------------------------------------------------- #
def stage_analyze(plan: dict, args):
    from significance import (compare_seed_scores, compare_to_constant, holm, multi_seed_bootstrap,
                              seeds_needed, summarize)

    runs = Path(args.runs_dir)
    out = runs / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    reference = args.reference or plan["reference"]
    info = json.loads((runs / "eval_info.json").read_text()) if (runs / "eval_info.json").exists() else {}
    baselines = [p.name for p in (runs / "_baselines").glob("*") if (p / "scores.json").exists()]

    # ---- gather per-seed scores and hypotheses ----
    scores: Dict[str, Dict[str, Dict[int, dict]]] = {}   # ds -> config -> seed -> metrics
    hyps: Dict[str, Dict[str, Dict[int, List[str]]]] = {}
    rows = []
    for name in plan["configs"]:
        for seed in plan["seeds"]:
            sp = run_dir(runs, name, seed) / "eval" / "scores.json"
            if not sp.exists():
                continue
            for ds, m in json.loads(sp.read_text()).items():
                scores.setdefault(ds, {}).setdefault(name, {})[seed] = m
                hp = run_dir(runs, name, seed) / "eval" / f"{ds}.hyp.sw"
                if hp.exists():
                    hyps.setdefault(ds, {}).setdefault(name, {})[seed] = read_lines(hp)
                rows.append({"dataset": ds, "system": name, "seed": seed,
                             **{k: m.get(k) for k in METRICS}})
    base_scores = {}
    for b in baselines:
        for ds, m in json.loads((runs / "_baselines" / b / "scores.json").read_text()).items():
            base_scores.setdefault(ds, {})[b] = m
            hyps.setdefault(ds, {}).setdefault(b, {})[0] = read_lines(runs / "_baselines" / b / f"{ds}.hyp.sw")
            rows.append({"dataset": ds, "system": b, "seed": "deterministic", **{k: m.get(k) for k in METRICS}})
    if not rows:
        sys.exit("nothing evaluated yet: run the `evaluate` stage first")
    with open(out / "seed_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # references saved by the evaluate stage (older runs: fall back to the data dir / FLORES)
    refs = {p.name[:-3]: read_lines(p) for p in (runs / "_refs").glob("*.sw")}
    if "GoURMET-test" in scores and "GoURMET-test" not in refs:
        refs["GoURMET-test"] = read_lines(Path(next(iter(plan["configs"].values())), "test.sw"))
    for ds in scores:
        if ds.startswith("FLORES") and ds not in refs and args.bootstrap:
            from flores_eval import load_flores
            refs[ds] = load_flores(ds.split("-", 1)[1], flores_dir=args.flores_dir,
                                   source=args.flores_source, hf_token=args.hf_token)[1]

    # ---- summaries and comparisons ----
    report = {"reference": reference, "alpha": args.alpha, "plan": plan, "eval": info,
              "summary": {}, "comparisons": []}
    for ds, by_cfg in scores.items():
        report["summary"][ds] = {}
        for name, by_seed in by_cfg.items():
            report["summary"][ds][name] = {
                met: summarize([m[met] for m in by_seed.values() if m.get(met) is not None])
                for met in METRICS if any(m.get(met) is not None for m in by_seed.values())}
            report["summary"][ds][name]["seeds"] = sorted(by_seed)
        for b, m in base_scores.get(ds, {}).items():
            report["summary"][ds][b] = {met: {"n": 1, "mean": m[met]} for met in METRICS if m.get(met) is not None}
            report["summary"][ds][b]["seeds"] = ["deterministic"]

        if reference not in by_cfg:
            continue
        ref_seeds = by_cfg[reference]
        others = [(n, "trained") for n in by_cfg if n != reference] + \
                 [(b, "fixed") for b in base_scores.get(ds, {})]
        for other, kind in others:
            for met in METRICS:
                a = {s: m[met] for s, m in ref_seeds.items() if m.get(met) is not None}
                if len(a) < 2:
                    continue
                if kind == "trained":
                    b = {s: m[met] for s, m in by_cfg[other].items() if m.get(met) is not None}
                    if len(b) < 2:
                        continue
                    c = compare_seed_scores(a, b)
                    sd = c.get("paired_delta_sd")
                    c["seeds_for_80pct_power"] = seeds_needed(sd, c["delta_mean"], args.alpha, paired=True) \
                        if sd else None
                else:
                    const = base_scores[ds][other].get(met)
                    if const is None:
                        continue
                    c = compare_to_constant(list(a.values()), const)
                comp = {"dataset": ds, "metric": met, "a": reference, "b": other, "kind": kind, **c}
                if args.bootstrap and met in BOOTSTRAP_METRICS and ds in refs:
                    ha = [hyps[ds][reference][s] for s in sorted(a) if s in hyps.get(ds, {}).get(reference, {})]
                    hb = list(hyps.get(ds, {}).get(other, {}).values())
                    if ha and hb:
                        comp["bootstrap"] = multi_seed_bootstrap(ha, hb, refs[ds], met, n_samples=args.bootstrap)
                report["comparisons"].append(comp)

    # ---- Holm correction over the whole family, then verdicts ----
    keys = {f"{c['dataset']}|{c['metric']}|{c['b']}": c.get("p_primary") for c in report["comparisons"]}
    adjusted = holm(keys)
    for c in report["comparisons"]:
        c["p_holm"] = adjusted[f"{c['dataset']}|{c['metric']}|{c['b']}"]
        c["verdict"] = verdict(c, args.alpha)
    (out / "significance.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md = render_markdown(report)
    (out / "significance.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"\nwritten: {out / 'significance.md'}, significance.json, seed_scores.csv")


def verdict(c: dict, alpha: float) -> str:
    p = c.get("p_holm")
    if p is None:
        return "insufficient runs"
    bs = c.get("bootstrap")
    direction = "better" if c["delta_mean"] > 0 else "worse"
    seed_sig = p < alpha
    boot_sig = bs is None or (bs["ci95"][0] > 0 or bs["ci95"][1] < 0)
    if seed_sig and boot_sig:
        return f"{c['a']} significantly {direction}"
    if seed_sig and not boot_sig:
        return "seed-level only (test-set CI includes 0)"
    return "not significant"


def _fmt(x, nd=2):
    if x is None:
        return "–"
    if isinstance(x, bool) or isinstance(x, int):
        return str(x)
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def render_markdown(r: dict) -> str:
    lines = [f"# Multi-seed significance report (reference: `{r['reference']}`)\n",
             f"Seeds planned: {r['plan']['seeds']}. α = {r['alpha']}, Holm-Bonferroni over all "
             f"{len(r['comparisons'])} comparisons. Beam {r['eval'].get('beam', '?')}.\n",
             "**Decision rule:** a difference is called significant only if the Holm-adjusted seed-level "
             "p < α *and* the multi-seed paired-bootstrap 95% CI over test sentences excludes 0.\n"]
    for ds, systems in r["summary"].items():
        lines.append(f"\n## {ds}\n")
        mets = [m for m in METRICS if any(m in s for s in systems.values())]
        lines.append("| System | seeds | " + " | ".join(f"{m} mean ± sd [95% CI]" for m in mets) + " |")
        lines.append("|---|---|" + "---|" * len(mets))
        for name, s in systems.items():
            cells = []
            for m in mets:
                v = s.get(m)
                if not v:
                    cells.append("–")
                elif v["n"] == 1:
                    cells.append(f"{v['mean']:.2f} (single run)")
                else:
                    ci = v.get("ci95") or [None, None]
                    cells.append(f"{v['mean']:.2f} ± {v['sd']:.2f} [{_fmt(ci[0])}, {_fmt(ci[1])}]")
            lines.append(f"| {name} | {len(s['seeds'])} | " + " | ".join(cells) + " |")
        comps = [c for c in r["comparisons"] if c["dataset"] == ds]
        if comps:
            lines.append(f"\n**{r['reference']} vs others** (Δ = {r['reference']} − other)\n")
            lines.append("| vs | metric | Δ mean | Hedges g | test | p | p (Holm) | bootstrap Δ [95% CI] | "
                         "seeds for 80% power | verdict |")
            lines.append("|---|---|---:|---:|---|---:|---:|---|---:|---|")
            for c in comps:
                bs = c.get("bootstrap")
                bstxt = f"{bs['delta']:+.2f} [{bs['ci95'][0]:+.2f}, {bs['ci95'][1]:+.2f}]" if bs else "–"
                lines.append(f"| {c['b']} | {c['metric']} | {c['delta_mean']:+.2f} | {_fmt(c.get('hedges_g'))} | "
                             f"{c.get('primary_test', '–')} | {_fmt(c.get('p_primary'), 4)} | "
                             f"{_fmt(c.get('p_holm'), 4)} | {bstxt} | {_fmt(c.get('seeds_for_80pct_power'))} | "
                             f"{c['verdict']} |")
    lines += ["\n## Notes\n",
              "- Seed variance covers initialisation, dropout and batch order. Preprocessing (Morfessor/BPE "
              "models) and the data split are held fixed, so the test sets are identical across runs.",
              "- Pretrained baselines are deterministic under beam search; they enter as a fixed score "
              "(one-sample t-test of the reference's seeds against it) and as a single 'seed' in the bootstrap.",
              "- With 5 seeds the smallest attainable exact paired-permutation p is 0.0625, so the paired "
              "t-test is the primary seed-level test; permutation p-values are reported in significance.json.",
              "- 'seeds for 80% power' estimates how many matched seeds are needed to detect the observed "
              "Δ at α with a paired t-test, using the observed SD of seed differences."]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["plan", "train", "evaluate", "analyze", "all"])
    ap.add_argument("--runs-dir", default="runs/multiseed")
    ap.add_argument("--config", nargs=2, action="append", metavar=("NAME", "DATA_DIR"),
                    help="configuration to train; the first one is the reference system")
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--train-args", default=None, help="arguments passed to every train_hybrid.py run")
    ap.add_argument("--max-runs", type=int, default=None, help="train at most N runs in this session")
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=["gourmet", "flores"], choices=["gourmet", "flores"])
    ap.add_argument("--test-name", default="GoURMET-test",
                    help="label for the data dirs' test split (e.g. MAFAND-test for the clean corpus)")
    ap.add_argument("--extra-test", nargs=3, action="append", default=[], metavar=("NAME", "SRC", "REF"),
                    help="additional test set (e.g. NTREX / TICO-19 from build_clean_corpus.py)")
    ap.add_argument("--flores-split", default="devtest", choices=["dev", "devtest"])
    ap.add_argument("--flores-dir", default=None)
    ap.add_argument("--flores-source", default="auto", choices=["auto", "local", "flores_plus", "facebook"])
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--baselines", nargs="*", default=[],
                    help="pretrained baselines, e.g. nllb-600M m2m-418M (see baseline_comparison.py)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="re-translate even if hypotheses exist")
    ap.add_argument("--rescore", action="store_true", help="recompute scores from existing hypotheses")
    ap.add_argument("--reference", default=None, help="reference system (default: first --config)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--bootstrap", type=int, default=1000, help="multi-seed bootstrap samples; 0 disables")
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    plan = load_or_create_plan(args)
    if args.stage in ("train", "all"):
        failures = stage_train(plan, args)
        if failures:
            print(f"failed runs: {failures}")
    if args.stage in ("evaluate", "all"):
        stage_evaluate(plan, args)
    if args.stage in ("analyze", "all"):
        stage_analyze(plan, args)


if __name__ == "__main__":
    main()
