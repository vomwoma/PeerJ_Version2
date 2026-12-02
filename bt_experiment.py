#!/usr/bin/env python
"""
Back-translation (BT) fine-tuning of AfriNLLB for English -> Swahili, evaluated on FLORES-200
against off-the-shelf AfriNLLB.  One system, no ablation.

Data (all training / validation text comes from the GoURMET corpus)
    The GoURMET file is split by position 90 / 5 / 5 (train / validation / test regions, the same
    split as every earlier experiment).  GoURMET is largely misaligned, so every pair gets a LaBSE
    similarity score:
      * parallel training data  = train-region pairs with similarity >= --min-sim (aligned pairs)
      * validation              = validation-region pairs passing the same filter (model selection)
      * monolingual Swahili     = the Swahili side of train-region pairs that FAIL the filter.
                                  These are real Swahili sentences whose English partner is wrong,
                                  i.e. exactly the target-side monolingual text BT needs.
    Nothing from the test region or from FLORES is used for training.

Back-translation (Sennrich et al., 2016)
    1. A reverse model (AfriNLLB itself, Swahili -> English, by default) translates the monolingual
       Swahili into English.
    2. Synthetic pairs (synthetic English, real Swahili) are kept if LaBSE(synthetic English,
       Swahili) >= --bt-min-sim and the output is not empty or a copy of the Swahili.
    3. AfriNLLB is fine-tuned English -> Swahili on real + synthetic pairs (at most --bt-ratio
       synthetic pairs per real pair).  The target side is always human-written Swahili.

Evaluation
    Off-the-shelf AfriNLLB vs AfriNLLB + BT, beam 5, on FLORES-200 devtest (primary), FLORES-200 dev
    and the aligned part of GoURMET's held-out test region.  Metrics: BLEU (sacreBLEU), chrF++ and
    METEOR, with a paired bootstrap over test sentences (95% CI of the difference, two-sided p).

Stages (each is resumable; outputs live in --work-dir):
    prepare        LaBSE scores, splits, monolingual pool, FLORES files
    backtranslate  reverse-model check + synthetic English for the monolingual Swahili
    train          build the training set and fine-tune (nllb_train.py sft)
    evaluate       translate the test sets with both systems
    report         scores, significance, report.md / results.json / scores.csv
    all            everything in order
    export         write real + back-translated training data as a folder for nllb_experiments.py
                   (the BPE / Morfessor / RL ablation runs on it)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
BASELINE, SYSTEM = "AfriNLLB (off-the-shelf)", "AfriNLLB + BT"
TESTS = [("FLORES-200 devtest", "flores_devtest"), ("FLORES-200 dev", "flores_dev"),
         ("GoURMET test (aligned)", "gourmet_test")]
METRICS = [("bleu", "BLEU"), ("chrf++", "chrF++"), ("meteor", "METEOR")]


def read_lines(p) -> List[str]:
    return Path(p).read_text(encoding="utf-8").split("\n")[:-1] if Path(p).exists() else []


def write_lines(p, lines: Sequence[str]):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def norm(x: str) -> str:
    return re.sub(r"\s+", " ", x.strip().lower())


# --------------------------------------------------------------------------- #
# data preparation (pure functions, unit-tested without a GPU)
# --------------------------------------------------------------------------- #
def rule_ok(en: str, sw: str, lo: int = 3, hi: int = 100, ratio: float = 2.5) -> bool:
    a, b = len(en.split()), len(sw.split())
    return lo <= a <= hi and lo <= b <= hi and max(a, b) / max(min(a, b), 1) <= ratio


def split_regions(n: int) -> Tuple[range, range, range]:
    """Positional 90 / 5 / 5 split (train, validation, test) used throughout this project."""
    n_tr, n_dv = int(n * 0.90), int(n * 0.05)
    return range(0, n_tr), range(n_tr, n_tr + n_dv), range(n_tr + n_dv, n)


def build_sets(en: Sequence[str], sw: Sequence[str], sims: Sequence[float], min_sim: float,
               mono_max_sim: float, blocked_en=frozenset(), blocked_sw=frozenset()) -> dict:
    """Parallel train / validation / test pairs and the monolingual Swahili pool.

    blocked_* : normalised FLORES sentences that must never enter the training data.
    """
    tr, dv, te = split_regions(len(en))

    def aligned(region):
        seen, out = set(), []
        for i in region:
            key = (norm(en[i]), norm(sw[i]))
            if sims[i] >= min_sim and rule_ok(en[i], sw[i]) and key not in seen:
                seen.add(key)
                out.append((en[i].strip(), sw[i].strip()))
        return out

    val, test = aligned(dv), aligned(te)
    held_sw = {norm(s) for _, s in val + test} | set(blocked_sw)
    held_en = {norm(e) for e, _ in val + test} | set(blocked_en)
    train = [(e, s) for e, s in aligned(tr) if norm(s) not in held_sw and norm(e) not in held_en]
    used_sw = {norm(s) for _, s in train} | held_sw
    mono, seen = [], set()
    for i in tr:
        s = sw[i].strip()
        k = norm(s)
        if sims[i] < mono_max_sim and 5 <= len(s.split()) <= 60 and k not in used_sw and k not in seen:
            seen.add(k)
            mono.append(s)
    return {"train": train, "val": val, "test": test, "mono": mono}


def keep_synthetic(en_syn: Sequence[str], sw: Sequence[str], sims: Sequence[float], min_sim: float,
                   blocked_en=frozenset()) -> List[Tuple[str, str]]:
    """Synthetic pairs worth training on: non-empty, sane length, not a copy, LaBSE >= min_sim."""
    out, seen = [], set()
    for e, s, sim in zip(en_syn, sw, sims):
        e = e.strip()
        if not e or sim < min_sim or not rule_ok(e, s) or norm(e) == norm(s) or norm(e) in blocked_en:
            continue
        if (norm(e), norm(s)) in seen:
            continue
        seen.add((norm(e), norm(s)))
        out.append((e, s))
    return out


def mix_training(real: Sequence[Tuple[str, str]], synth: Sequence[Tuple[str, str]], max_real: int,
                 bt_ratio: float, seed: int) -> Tuple[List[Tuple[str, str]], int, int]:
    rng = random.Random(seed)
    real = list(real)
    if max_real and len(real) > max_real:
        real = rng.sample(real, max_real)
    n_syn = min(len(synth), int(round(bt_ratio * len(real))))
    synth = rng.sample(list(synth), n_syn) if n_syn < len(synth) else list(synth)
    mixed = real + synth
    rng.shuffle(mixed)
    return mixed, len(real), len(synth)


# --------------------------------------------------------------------------- #
# model helpers
# --------------------------------------------------------------------------- #
def labse_scores(en: Sequence[str], sw: Sequence[str], batch_size: int = 256) -> List[float]:
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE", device="cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        model.half()
    kw = dict(batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=len(en) > 5000)
    a = model.encode(list(en), **kw).astype("float32")
    b = model.encode(list(sw), **kw).astype("float32")
    del model
    torch.cuda.empty_cache()
    return np.einsum("ij,ij->i", a, b).astype(float).tolist()


def translate_texts(model, tok, texts: Sequence[str], src_lang: str, tgt_lang: str, beam: int,
                    batch_size: int, device, max_new: int = 200) -> List[str]:
    """Translate in any NLLB direction (used for Swahili -> English back-translation)."""
    import torch
    tok.src_lang = src_lang
    forced = tok.convert_tokens_to_ids(tgt_lang)
    dt = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [""] * len(texts)
    model.eval()
    for k in range(0, len(order), batch_size):
        ids = order[k:k + batch_size]
        enc = tok([texts[i] for i in ids], return_tensors="pt", padding=True, truncation=True, max_length=200).to(device)
        with torch.no_grad(), torch.autocast(device.type, dtype=dt or torch.float32, enabled=dt is not None):
            gen = model.generate(**enc, forced_bos_token_id=forced, num_beams=beam, do_sample=False,
                                 max_new_tokens=min(max_new, int(1.5 * enc["input_ids"].shape[1]) + 10))
        for i, t in zip(ids, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = " ".join(t.split())
    return out


def run_cmd(cmd: List[str], log: Path) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("\n$", " ".join(shlex.quote(c) for c in cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(HERE))
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        return p.wait()


# --------------------------------------------------------------------------- #
# stages
# --------------------------------------------------------------------------- #
def stage_prepare(a):
    import numpy as np
    from flores_eval import load_flores
    W, D = Path(a.work_dir), Path(a.work_dir) / "data"
    if (D / "prep_report.json").exists() and not a.force:
        print("[prepare] already done:", json.loads((D / "prep_report.json").read_text())["counts"])
        return
    en, sw = read_lines(a.gourmet_en), read_lines(a.gourmet_sw)
    if not en or len(en) != len(sw):
        sys.exit(f"GoURMET files missing or of different length: {a.gourmet_en} ({len(en)}), {a.gourmet_sw} ({len(sw)})")
    flores = {}
    for split in ("devtest", "dev"):
        s, t, prov = load_flores(split, flores_dir=a.flores_dir, hf_token=a.hf_token)
        write_lines(D / f"flores_{split}.en", s)
        write_lines(D / f"flores_{split}.sw", t)
        flores[split] = (s, t, prov)
        print(f"[prepare] FLORES {split}: {len(s)} sentences ({prov})")
    cache = W / "labse_gourmet.npy"
    if cache.exists() and len(np.load(cache)) == len(en):
        sims = np.load(cache).tolist()
    else:
        print(f"[prepare] LaBSE similarity for {len(en):,} GoURMET pairs ...")
        sims = labse_scores(en, sw)
        W.mkdir(parents=True, exist_ok=True)
        np.save(cache, np.asarray(sims, dtype="float32"))
    blocked_en = frozenset(norm(x) for s, _, _ in flores.values() for x in s)
    blocked_sw = frozenset(norm(x) for _, t, _ in flores.values() for x in t)
    sets = build_sets(en, sw, sims, a.min_sim, a.min_sim, blocked_en, blocked_sw)
    for name, key in (("train_parallel", "train"), ("dev", "val"), ("gourmet_test", "test")):
        write_lines(D / f"{name}.en", [e for e, _ in sets[key]])
        write_lines(D / f"{name}.sw", [s for _, s in sets[key]])
    write_lines(D / "mono.sw", sets["mono"])
    tr, dv, te = split_regions(len(en))
    q = np.quantile(np.asarray(sims), [0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()
    rep = {"gourmet_pairs": len(en), "min_sim": a.min_sim, "similarity_quantiles_10_25_50_75_90": q,
           "regions": {"train": len(tr), "validation": len(dv), "test": len(te)},
           "counts": {"parallel_train": len(sets["train"]), "validation": len(sets["val"]),
                      "gourmet_test": len(sets["test"]), "monolingual_swahili": len(sets["mono"])},
           "share_aligned_train_region": round(float(np.mean([sims[i] >= a.min_sim for i in tr])), 3),
           "flores": {k: {"sentences": len(v[0]), "source": v[2]} for k, v in flores.items()}}
    (D / "prep_report.json").write_text(json.dumps(rep, indent=2))
    print("[prepare]", json.dumps(rep["counts"]), f"| aligned share of the train region: {rep['share_aligned_train_region']}")
    if len(sets["val"]) < 100:
        print("WARNING: fewer than 100 validation pairs passed the filter; model selection will be noisy")


def stage_backtranslate(a):
    import torch
    from metrics import score_corpus
    from nllb_train import load_system, resolve
    W, D = Path(a.work_dir), Path(a.work_dir) / "data"
    mono = read_lines(D / "mono.sw")
    if not mono:
        sys.exit("run `prepare` first (no monolingual Swahili found)")
    rng = random.Random(a.seed)
    if a.bt_sentences and len(mono) > a.bt_sentences:
        mono = rng.sample(mono, a.bt_sentences)
    out, info_p = D / "bt.en", D / "bt_report.json"
    if read_lines(D / "bt.sw") != mono:   # new or changed selection: earlier back-translations no longer match
        for f in (out, info_p, D / "bt_kept.en", D / "bt_kept.sw"):
            f.unlink(missing_ok=True)
        write_lines(D / "bt.sw", mono)
    done = read_lines(out)
    if len(done) > len(mono):
        done = []
        out.unlink()
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    if len(done) < len(mono) or "reverse_check" not in info:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        rev = a.reverse_model or a.base
        model, tok, _, _ = load_system(resolve(rev), dtype=torch.bfloat16 if device.type == "cuda" else None, device=device)
        if "reverse_check" not in info:   # how good is the reverse model?  (Swahili -> English on GoURMET validation)
            v_en, v_sw = read_lines(D / "dev.en")[:300], read_lines(D / "dev.sw")[:300]
            hyp = translate_texts(model, tok, v_sw, "swh_Latn", "eng_Latn", a.bt_beam, a.batch_size, device)
            sc = score_corpus(hyp, v_en, spbleu=False)
            info["reverse_check"] = {"model": resolve(rev), "sentences": len(v_sw), "bleu": sc["bleu"], "chrf++": sc["chrf++"],
                                     "examples": [{"sw": s, "back_translation": h, "gourmet_en": e}
                                                  for s, h, e in list(zip(v_sw, hyp, v_en))[:3]]}
            info_p.write_text(json.dumps(info, indent=2, ensure_ascii=False))
            print(f"[bt] reverse model {resolve(rev)} Swahili->English on {len(v_sw)} validation pairs: "
                  f"BLEU {sc['bleu']:.2f} chrF++ {sc['chrf++']:.2f}")
            for ex in info["reverse_check"]["examples"]:
                print("   SW:", ex["sw"][:110], "\n   BT:", ex["back_translation"][:110])
            if sc["chrf++"] < 35:
                print("WARNING: the reverse model looks weak in Swahili->English; consider "
                      "--reverse-model nllb-600M (synthetic English quality limits what BT can add)")
        t0 = time.time()
        chunk = 2000   # written chunk by chunk so an interrupted session resumes where it stopped
        with open(out, "a", encoding="utf-8") as f:
            for k in range(len(done), len(mono), chunk):
                part = translate_texts(model, tok, mono[k:k + chunk], "swh_Latn", "eng_Latn", a.bt_beam, a.batch_size, device)
                f.write("\n".join(part) + "\n")
                f.flush()
                n = min(k + chunk, len(mono))
                print(f"[bt] {n:,}/{len(mono):,} back-translated ({(time.time() - t0) / 60:.1f} min)", flush=True)
        del model
        torch.cuda.empty_cache()
    syn = read_lines(out)
    sims = labse_scores(syn, mono)
    blocked = frozenset(norm(x) for s in ("devtest", "dev") for x in read_lines(D / f"flores_{s}.en"))
    kept = keep_synthetic(syn, mono, sims, a.bt_min_sim, blocked)
    write_lines(D / "bt_kept.en", [e for e, _ in kept])
    write_lines(D / "bt_kept.sw", [s for _, s in kept])
    info.update({"back_translated": len(syn), "kept": len(kept), "bt_min_sim": a.bt_min_sim, "beam": a.bt_beam,
                 "mean_similarity": round(sum(sims) / max(len(sims), 1), 3),
                 "examples": [{"sw": s, "synthetic_en": e} for e, s in kept[:5]]})
    info_p.write_text(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"[bt] {len(kept):,} of {len(syn):,} synthetic pairs kept (LaBSE >= {a.bt_min_sim}); "
          f"mean similarity {info['mean_similarity']}")


def stage_train(a):
    W, D, T, M = Path(a.work_dir), Path(a.work_dir) / "data", Path(a.work_dir) / "train_dir", Path(a.work_dir) / "model"
    if (M / "done.json").exists() and not a.force:
        print("[train] already done:", {k: v for k, v in json.loads((M / "done.json").read_text()).items()
                                        if k in ("init_dev_chrf++", "best_dev_chrf++", "best_step")})
        return
    real = list(zip(read_lines(D / "train_parallel.en"), read_lines(D / "train_parallel.sw")))
    synth = list(zip(read_lines(D / "bt_kept.en"), read_lines(D / "bt_kept.sw")))
    if not real or (not synth and a.bt_ratio > 0):
        sys.exit("run `prepare` and `backtranslate` first")
    mixed, n_real, n_syn = mix_training(real, synth, a.max_real, a.bt_ratio, a.seed)
    if T.exists():
        shutil.rmtree(T)   # also drops cached encodings of an earlier training set
    write_lines(T / "train.en", [e for e, _ in mixed])
    write_lines(T / "train.sw", [s for _, s in mixed])
    shutil.copyfile(D / "dev.en", T / "dev.en")
    shutil.copyfile(D / "dev.sw", T / "dev.sw")
    (W / "train_report.json").write_text(json.dumps({"real_pairs": n_real, "synthetic_pairs": n_syn,
                                                     "total": len(mixed), "bt_ratio": a.bt_ratio}, indent=2))
    print(f"[train] training set: {n_real:,} real GoURMET pairs + {n_syn:,} back-translated pairs = {len(mixed):,}")
    cmd = [sys.executable, str(HERE / "nllb_train.py"), "sft", "--base", a.base, "--variant", "bpe", "--train-dir", str(T),
           "--out", str(M), "--seed", str(a.seed)] + shlex.split(a.sft_args)
    if run_cmd(cmd, M / "train.log") != 0:
        sys.exit(f"fine-tuning failed; see {M / 'train.log'}")


def stage_export(a):
    """Write a training folder for nllb_experiments.py (the ablation runner): real + back-translated
    training pairs, the GoURMET validation pairs, and the aligned GoURMET test pairs."""
    W, D = Path(a.work_dir), Path(a.work_dir) / "data"
    E = Path(a.export_dir or (W / "ablation_train_dir"))
    real = list(zip(read_lines(D / "train_parallel.en"), read_lines(D / "train_parallel.sw")))
    synth = list(zip(read_lines(D / "bt_kept.en"), read_lines(D / "bt_kept.sw")))
    if not real or (not synth and a.bt_ratio > 0):
        sys.exit("run `prepare` and `backtranslate` first")
    mixed, n_real, n_syn = mix_training(real, synth, a.max_real, a.bt_ratio, a.seed)
    info = {"real_pairs": n_real, "synthetic_pairs": n_syn, "total": len(mixed), "bt_ratio": a.bt_ratio,
            "validation": len(read_lines(D / "dev.en")), "gourmet_test_filtered": len(read_lines(D / "gourmet_test.en"))}
    old = json.loads((E / "export_report.json").read_text()) if (E / "export_report.json").exists() else None
    if old == info and read_lines(E / "train.en"):
        print(f"[export] {E} already holds this training set: {json.dumps(info)}")
        return
    if (E / "_cache").exists():
        shutil.rmtree(E / "_cache")   # encodings of an earlier training set
    write_lines(E / "train.en", [e for e, _ in mixed])
    write_lines(E / "train.sw", [s for _, s in mixed])
    for f in ("dev.en", "dev.sw"):
        shutil.copyfile(D / f, E / f)
    (E / "eval").mkdir(parents=True, exist_ok=True)
    for ext in ("en", "sw"):
        shutil.copyfile(D / f"gourmet_test.{ext}", E / "eval" / f"gourmet_test_filtered.{ext}")
    (E / "export_report.json").write_text(json.dumps(info, indent=2))
    print(f"[export] {E}: {n_real:,} real + {n_syn:,} back-translated = {len(mixed):,} training pairs; "
          f"{info['validation']:,} validation; {info['gourmet_test_filtered']:,} GoURMET test (aligned)")


def _hyp_path(W: Path, system: str, test: str) -> Path:
    return W / "hyps" / ("baseline" if system == BASELINE else "bt") / f"{test}.sw"


def stage_evaluate(a):
    from nllb_train import resolve
    W, D = Path(a.work_dir), Path(a.work_dir) / "data"
    for system, path in ((BASELINE, resolve(a.base)), (SYSTEM, str(W / "model" / "best"))):
        todo = [(t, D / f"{t}.en") for _, t in TESTS
                if len(read_lines(_hyp_path(W, system, t))) != len(read_lines(D / f"{t}.en"))]
        if not todo:
            print(f"[evaluate] {system}: translations already cached")
            continue
        if system == SYSTEM and not (Path(path) / "model.safetensors").exists() \
                and not list(Path(path).glob("model-*.safetensors")):
            sys.exit(f"{path} has no model weights (incomplete Drive upload?). Re-run the train stage with --force.")
        cmd = [sys.executable, str(HERE / "nllb_train.py"), "translate", "--system", path, "--inputs"] \
            + [str(p) for _, p in todo] + ["--outputs"] + [str(_hyp_path(W, system, t)) for t, _ in todo] \
            + ["--beam", str(a.beam), "--batch-size", str(a.batch_size)]
        if run_cmd(cmd, W / "hyps" / "translate.log") != 0:
            sys.exit(f"translation failed for {system}")


def stage_report(a):
    from metrics import paired_bootstrap, score_corpus
    W, D = Path(a.work_dir), Path(a.work_dir) / "data"
    results, rows = {}, []
    for name, t in TESTS:
        refs, srcs = read_lines(D / f"{t}.sw"), read_lines(D / f"{t}.en")
        hyps = {s: read_lines(_hyp_path(W, s, t)) for s in (BASELINE, SYSTEM)}
        if not refs or any(len(h) != len(refs) for h in hyps.values()):
            print(f"[report] {name}: translations missing; run `evaluate`")
            continue
        sc = {s: score_corpus(h, refs, srcs=srcs, spbleu=False, extra=True) for s, h in hyps.items()}
        bs = paired_bootstrap(hyps, refs, BASELINE, metrics=tuple(m for m, _ in METRICS), n_samples=a.bootstrap)[SYSTEM]
        results[name] = {"sentences": len(refs), "scores": sc, "bootstrap": bs,
                         "examples": [{"en": srcs[i], "reference": refs[i], "afrinllb": hyps[BASELINE][i],
                                       "afrinllb_bt": hyps[SYSTEM][i]} for i in range(0, min(len(refs), 250), 50)]}
        for m, label in METRICS:
            b = bs[m]
            p2 = min(1.0, 2 * b["p_value"])
            sig = p2 < a.alpha and (b["ci95"][0] > 0 or b["ci95"][1] < 0)
            rows.append({"test": name, "sentences": len(refs), "metric": label,
                         "afrinllb": round(sc[BASELINE][m], 2), "afrinllb_bt": round(sc[SYSTEM][m], 2),
                         "delta": b["delta"], "ci95_low": b["ci95"][0], "ci95_high": b["ci95"][1],
                         "p_two_sided": round(p2, 4),
                         "verdict": ("significantly " + ("higher" if b["delta"] > 0 else "lower")) if sig
                         else "no significant difference"})
    if not rows:
        sys.exit("nothing to report yet")
    prep = json.loads((D / "prep_report.json").read_text())
    bt = json.loads((D / "bt_report.json").read_text()) if (D / "bt_report.json").exists() else {}
    tr = json.loads((W / "train_report.json").read_text()) if (W / "train_report.json").exists() else {}
    done = json.loads((W / "model" / "done.json").read_text()) if (W / "model" / "done.json").exists() else {}
    out = {"rows": rows, "results": results, "data": prep, "back_translation": bt, "training_set": tr,
           "training": {k: done.get(k) for k in ("init_dev_chrf++", "best_dev_chrf++", "final_dev_chrf++", "best_step",
                                                 "updates_done", "updates_planned", "beat_init")}}
    (W / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    with open(W / "scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    L = ["# AfriNLLB + back-translation vs AfriNLLB (English→Swahili)\n",
         f"Single run (seed {a.seed}), beam {a.beam}. Δ = AfriNLLB+BT − AfriNLLB; 95% CI and p from a paired bootstrap "
         f"over test sentences ({a.bootstrap} resamples, two-sided). Significant = p < {a.alpha} and the CI excludes 0.\n",
         "| Test set | n | Metric | AfriNLLB | AfriNLLB + BT | Δ | 95% CI | p | Verdict |",
         "|---|---:|---|---:|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['test']} | {r['sentences']} | {r['metric']} | {r['afrinllb']:.2f} | {r['afrinllb_bt']:.2f} | "
                 f"{r['delta']:+.2f} | [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | {r['p_two_sided']:.4f} | {r['verdict']} |")
    c = prep["counts"]
    L += ["\n## Data\n",
          f"- GoURMET: {prep['gourmet_pairs']:,} pairs; {prep['share_aligned_train_region']:.0%} of the training region "
          f"passes the alignment filter (LaBSE ≥ {prep['min_sim']}).",
          f"- Real parallel training pairs: {c['parallel_train']:,}; validation pairs: {c['validation']:,}; "
          f"monolingual Swahili (from misaligned GoURMET pairs): {c['monolingual_swahili']:,}.",
          f"- Training set used: {tr.get('real_pairs', 0):,} real + {tr.get('synthetic_pairs', 0):,} back-translated "
          f"= {tr.get('total', 0):,} pairs."]
    if bt:
        rc = bt.get("reverse_check", {})
        L += ["\n## Back-translation\n",
              f"- Reverse model: {rc.get('model')} (Swahili→English on {rc.get('sentences')} GoURMET validation pairs: "
              f"BLEU {rc.get('bleu', 0):.2f}, chrF++ {rc.get('chrf++', 0):.2f}).",
              f"- {bt.get('back_translated', 0):,} sentences back-translated (beam {bt.get('beam')}); "
              f"{bt.get('kept', 0):,} kept (LaBSE ≥ {bt.get('bt_min_sim')}; mean similarity {bt.get('mean_similarity')})."]
        for ex in bt.get("examples", [])[:3]:
            L.append(f"  - SW: {ex['sw']}\n    synthetic EN: {ex['synthetic_en']}")
    t = out["training"]
    if t.get("best_dev_chrf++") is not None:
        L += ["\n## Fine-tuning\n",
              f"- GoURMET validation chrF++ (greedy): {t['init_dev_chrf++']} before → {t['best_dev_chrf++']} best "
              f"(step {t['best_step']}; {t['updates_done']}/{t['updates_planned']} updates)."
              + ("" if t.get("beat_init") else " The fine-tuned model did not beat the starting model on validation.")]
    fl = results.get("FLORES-200 devtest")
    if fl:
        L.append("\n## Example translations (FLORES-200 devtest)\n")
        for ex in fl["examples"][:4]:
            L += [f"- EN: {ex['en']}", f"  - reference: {ex['reference']}", f"  - AfriNLLB: {ex['afrinllb']}",
                  f"  - AfriNLLB + BT: {ex['afrinllb_bt']}"]
    L += ["\n## Notes\n",
          "- BLEU is sacreBLEU (13a tokenisation); METEOR uses exact matching only (no Swahili stemmer or WordNet).",
          "- This run compares one system with the off-the-shelf model, so the difference is the combined effect of "
          "fine-tuning on GoURMET and of the back-translated data; it does not separate the two.",
          "- GoURMET test (aligned) is in-domain for the fine-tuned model; FLORES-200 is out-of-domain for it and is "
          "the benchmark AfriNLLB was developed against.",
          "- One seed: the bootstrap covers test-sentence variation, not training-run variation."]
    (W / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nwritten: {W / 'report.md'}, {W / 'results.json'}, {W / 'scores.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "backtranslate", "train", "evaluate", "report", "all", "export"])
    ap.add_argument("--work-dir", default="runs/afrinllb_bt")
    ap.add_argument("--gourmet-en", default="cleanGoURMETEng.txt")
    ap.add_argument("--gourmet-sw", default="cleanGoURMETSwa.txt")
    ap.add_argument("--base", default="afrinllb-548M")
    ap.add_argument("--reverse-model", default=None, help="Swahili->English model for BT (default: the base model)")
    ap.add_argument("--min-sim", type=float, default=0.69,
                    help="LaBSE threshold for aligned GoURMET pairs (calibrated earlier on MAFAND dev: 0.69)")
    ap.add_argument("--bt-sentences", type=int, default=30000, help="monolingual Swahili sentences to back-translate")
    ap.add_argument("--bt-beam", type=int, default=4)
    ap.add_argument("--bt-min-sim", type=float, default=0.69, help="LaBSE threshold for synthetic pairs")
    ap.add_argument("--bt-ratio", type=float, default=1.0, help="max synthetic pairs per real pair")
    ap.add_argument("--max-real", type=int, default=30000, help="cap on real parallel pairs (0 = all)")
    ap.add_argument("--sft-args", default="--epochs 1 --lr 2e-5 --eval-every 200 --patience 5 --dev-size 500",
                    help="arguments passed to `nllb_train.py sft`")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--flores-dir", default=None)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--force", action="store_true", help="redo a finished stage")
    ap.add_argument("--export-dir", default=None,
                    help="`export`: folder for the ablation runner (default WORK/ablation_train_dir)")
    a = ap.parse_args()
    need = [f for f in ("nllb_train.py", "nllb_morph_vocab.py", "hybrid_tokenizer.py", "metrics.py", "flores_eval.py",
                        "rl_methods.py") if not (HERE / f).exists()]
    if need:
        sys.exit(f"Missing helper files in {HERE}: {', '.join(need)}")
    stages = ["prepare", "backtranslate", "train", "evaluate", "report"] if a.stage == "all" else [a.stage]
    for s in stages:
        {"prepare": stage_prepare, "backtranslate": stage_backtranslate, "train": stage_train,
         "evaluate": stage_evaluate, "report": stage_report, "export": stage_export}[s](a)


if __name__ == "__main__":
    main()
