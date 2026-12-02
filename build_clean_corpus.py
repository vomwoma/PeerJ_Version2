#!/usr/bin/env python
"""
Build a clean, verifiably aligned English-Swahili corpus to replace the noisy
GoURMET split.

Sources (all public; check each licence before redistribution)
--------------------------------------------------------------
TRAIN
  mafand    MAFAND-MT en-swa train (Global Voices news, 30,782), official
            files from github.com/masakhane-io/lafand-mt             see note
  salt      Sunbird/salt text-all (25k sentences translated into Swahili;
            gated on Hugging Face: accept the terms + log in)              CC BY-SA 4.0
  gourmet   your cleanGoURMET files, kept only where LaBSE says the two
            sides are translations of each other
  opus:*    optional extra OPUS corpora, e.g. --opus Tanzil Tatoeba
            (Tanzil = Quran, verse-aligned; check its terms of use)
EVALUATION (never trained on; training data is de-duplicated against them)
  mafand dev/test   news, aligned and manually verified by Swahili speakers
  ntrex             NTREX-128 newstest2019, 1,997 human-translated sents   CC BY-SA 4.0
  tico19            TICO-19 benchmark test (2,100; dev 971 also excluded)  CC0
  flores            FLORES+ dev/devtest (loaded by flores_eval.py)         CC BY-SA 4.0

Licence note: the lafand-mt GitHub repo is GPL-3.0 while the Hugging Face card for
masakhane/mafand lists CC-BY-4.0; check before redistributing derived data.

Not used: JW300 (its publisher prohibits text and data mining; Masakhane
withdrew it), and raw CCAligned / WikiMatrix / NLLB-mined bitext (web-mined,
the same failure mode as GoURMET).

Filtering applied to every training pair
----------------------------------------
  1. whitespace normalisation, empty / overlong / copied (en == sw) pairs removed
  2. character length-ratio filter
  3. exact de-duplication (pair and English side)
  4. decontamination: any pair whose English or Swahili side occurs in an
     evaluation set is removed
  5. LaBSE cosine similarity >= threshold.  The threshold is *calibrated* on
     MAFAND dev (verified translations) vs the same sentences with shuffled
     targets, so it is chosen from data rather than guessed.

Output (--out-dir), ready for hybrid_preprocessing.py --dev-src/--test-src:
  train.en / train.sw              cleaned, shuffled training pairs
  dev.en / dev.sw                  MAFAND dev
  test.en / test.sw                MAFAND test (primary in-domain test set)
  eval/<name>.en / .sw             NTREX, TICO-19 (extra test sets)
  scores/<source>.tsv              LaBSE score of every candidate pair
  audit_gourmet.tsv                random kept/rejected GoURMET pairs to eyeball
  corpus_report.json               counts at every filtering step, per source

Example (Colab, GPU)
--------------------
python build_clean_corpus.py --out-dir data/clean_en_sw \
    --gourmet-src cleanGoURMETEng.txt --gourmet-tgt cleanGoURMETSwa.txt \
    --sources mafand salt gourmet --eval ntrex tico19
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import unicodedata
import urllib.request
import zipfile
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

Pair = Tuple[str, str]

NTREX_BASE = "https://raw.githubusercontent.com/MicrosoftTranslator/NTREX/main/NTREX-128/"
OPUS_API = "https://opus.nlpl.eu/opusapi/?source=en&target=sw&corpus={corpus}&preprocessing=moses&version=latest"


# --------------------------------------------------------------------------- #
# text helpers
# --------------------------------------------------------------------------- #
def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return " ".join(s.replace(" ", " ").split())


def key(s: str) -> str:
    """Normalisation used for de-duplication / decontamination."""
    return re.sub(r"[\W_]+", " ", norm(s).lower()).strip()


def write_pairs(prefix: Path, pairs: Sequence[Pair]):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{prefix}.en").write_text("\n".join(p[0] for p in pairs) + "\n", encoding="utf-8")
    Path(f"{prefix}.sw").write_text("\n".join(p[1] for p in pairs) + "\n", encoding="utf-8")


def read_parallel(src, tgt) -> List[Pair]:
    a = Path(src).read_text(encoding="utf-8").split("\n")
    b = Path(tgt).read_text(encoding="utf-8").split("\n")
    if len(a) != len(b):
        raise ValueError(f"{src} / {tgt}: {len(a)} vs {len(b)} lines")
    return [(norm(x), norm(y)) for x, y in zip(a, b) if x.strip() and y.strip()]


# --------------------------------------------------------------------------- #
# loaders (network; run in Colab)
# --------------------------------------------------------------------------- #
MAFAND_REPOS = [  # (repo, revision); script-free sources tried in order
    ("masakhane/mafand", None),                      # raw data files next to the old loading script
    ("masakhane/mafand", "refs/convert/parquet"),    # Hugging Face's automatic Parquet export
    ("sbmaruf/forai_ml_masakhane_mafand", None),     # Parquet mirror
]


def _row_pair(row: dict) -> Optional[Pair]:
    """Extract (en, sw) from a MAFAND row in any of its published layouts."""
    tr = row.get("translation")
    if isinstance(tr, str):
        try:
            tr = json.loads(tr)
        except ValueError:
            tr = None
    if isinstance(tr, dict):
        row = {**row, **tr}
    lower = {k.lower(): v for k, v in row.items() if isinstance(v, str)}
    en = next((lower[k] for k in ("en", "eng", "english", "source", "src") if k in lower), None)
    sw = next((lower[k] for k in ("swa", "sw", "swh", "swahili", "target", "tgt") if k in lower), None)
    return (norm(en), norm(sw)) if en and sw else None


def _read_rows(path: str) -> List[dict]:
    if path.endswith(".parquet"):
        import pandas as pd
        return pd.read_parquet(path).to_dict("records")
    text = Path(path).read_text(encoding="utf-8")
    if path.endswith((".tsv", ".csv")):
        import csv as _csv
        return list(_csv.DictReader(io.StringIO(text), delimiter="\t" if path.endswith(".tsv") else ","))
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(l) for l in text.splitlines() if l.strip()]


def _split_of(fname: str) -> Optional[str]:
    """Split name from the file name, else from its folder (HF Parquet export: en-swa/train/0000.parquet)."""
    parts = fname.lower().split("/")
    for part in (parts[-1], parts[-2] if len(parts) > 1 else ""):
        for name, keys in (("train", ("train",)), ("dev", ("dev", "valid")), ("test", ("test",))):
            if any(k in part for k in keys):
                return name
    return None


MAFAND_GITHUB = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/en-swa/{split}.json"
MAFAND_SIZES = {"train": 30782, "dev": 1791, "test": 1835}  # official en-swa split sizes


def load_mafand_github() -> Dict[str, List[Pair]]:
    """Official MAFAND-MT release (the masakhane/mafand HF script downloads these same files)."""
    out = {}
    for split in ("train", "dev", "test"):
        text = _download(MAFAND_GITHUB.format(split=split)).decode("utf-8")
        out[split] = [p for p in (_row_pair(json.loads(l)) for l in text.splitlines() if l.strip()) if p]
        if abs(len(out[split]) - MAFAND_SIZES[split]) > 5:
            raise RuntimeError(f"{split}: {len(out[split])} pairs, expected {MAFAND_SIZES[split]}")
    return out


def load_mafand(token: Optional[str] = None) -> Dict[str, List[Pair]]:
    """Load MAFAND-MT en-swa without the (unsupported) Hugging Face loading script.

    Primary source: the official JSON files in github.com/masakhane-io/lafand-mt.
    Fallback: any script-free copy on the Hugging Face Hub.
    """
    errors = []
    try:
        out = load_mafand_github()
        print(f"[mafand] loaded from github masakhane-io/lafand-mt: { {k: len(v) for k, v in out.items()} }")
        return out
    except Exception as e:  # noqa: BLE001
        errors.append(f"github masakhane-io/lafand-mt: {type(e).__name__}: {str(e)[:200]}")

    from urllib.parse import quote
    from huggingface_hub import hf_hub_download, list_repo_files

    for repo, rev in MAFAND_REPOS:
        rev = quote(rev, safe="") if rev else None  # 'refs/convert/parquet' must be URL-encoded
        try:
            files = list_repo_files(repo, repo_type="dataset", revision=rev, token=token)
            cand = [f for f in files if "en-swa" in f and f.endswith((".json", ".jsonl", ".tsv", ".csv", ".parquet"))]
            out: Dict[str, List[Pair]] = {}
            for f in sorted(cand):
                split = _split_of(f)
                if split is None:
                    continue
                local = hf_hub_download(repo, f, repo_type="dataset", revision=rev, token=token)
                pairs = [p for p in map(_row_pair, _read_rows(local)) if p]
                out.setdefault(split, []).extend(pairs)
            # a repo may hold the same split twice (e.g. a merged file + shards): keep first occurrences
            out = {k: list(dict.fromkeys(v)) for k, v in out.items()}
            if {"train", "dev", "test"} <= set(out) and len(out["train"]) > 20000:
                print(f"[mafand] loaded from {repo}{'@' + rev if rev else ''}: "
                      f"{ {k: len(v) for k, v in out.items()} }")
                return out
            errors.append(f"{repo}@{rev}: en-swa files {cand[:6]} gave splits "
                          f"{ {k: len(v) for k, v in out.items()} }")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{repo}@{rev}: {type(e).__name__}: {str(e)[:200]}")
    raise RuntimeError("could not load MAFAND en-swa:\n  " + "\n  ".join(errors))


def load_salt(token: Optional[str] = None) -> Dict[str, List[Pair]]:
    from datasets import load_dataset

    ds = load_dataset("Sunbird/salt", "text-all", token=token)
    out = {}
    for split in ds:
        cols = ds[split].column_names
        en = next((c for c in cols if c.lower().startswith("eng") and "text" in c.lower()), None)
        sw = next((c for c in cols if c.lower().startswith("swa") and "text" in c.lower()), None)
        if not (en and sw):
            raise ValueError(f"SALT columns not recognised: {cols}")
        out[split] = [(norm(r[en]), norm(r[sw])) for r in ds[split] if r[en] and r[sw]]
    return out


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def load_opus(corpus: str) -> List[Pair]:
    meta = json.loads(_download(OPUS_API.format(corpus=corpus)))
    urls = [c["url"] for c in meta.get("corpora", []) if c.get("url", "").endswith(".zip")]
    if not urls:
        raise RuntimeError(f"OPUS has no en-sw moses download for {corpus}: {meta}")
    zf = zipfile.ZipFile(io.BytesIO(_download(urls[0])))
    en_name = next(n for n in zf.namelist() if n.endswith(".en"))
    sw_name = next(n for n in zf.namelist() if n.endswith(".sw"))
    en = zf.read(en_name).decode("utf-8").split("\n")
    sw = zf.read(sw_name).decode("utf-8").split("\n")
    return [(norm(a), norm(b)) for a, b in zip(en, sw) if a.strip() and b.strip()]


TICO_ZIP = "https://raw.githubusercontent.com/tico-19/tico-19.github.io/master/data/tico19-testset.zip"


def load_tico19() -> Dict[str, List[Pair]]:
    """Official TICO-19 benchmark (dev 971 / test 2,100 en-sw); OPUS copy as fallback."""
    try:
        import csv as _csv
        zf = zipfile.ZipFile(io.BytesIO(_download(TICO_ZIP)))
        out = {}
        for split in ("dev", "test"):
            txt = zf.read(f"tico19-testset/{split}/{split}.en-sw.tsv").decode("utf-8")
            rows = list(_csv.DictReader(io.StringIO(txt), delimiter="\t"))
            out[split] = [(norm(r["sourceString"]), norm(r["targetString"])) for r in rows
                          if r.get("sourceString") and r.get("targetString")]
        return out
    except Exception as e:  # noqa: BLE001
        print(f"[tico19] official GitHub release unavailable ({e}); trying OPUS")
        return {"test": load_opus("tico-19")}


def load_ntrex() -> List[Pair]:
    en = _download(NTREX_BASE + "newstest2019-src.eng.txt").decode("utf-8").split("\n")
    sw = _download(NTREX_BASE + "newstest2019-ref.swa.txt").decode("utf-8").split("\n")
    pairs = [(norm(a), norm(b)) for a, b in zip(en, sw) if a.strip() and b.strip()]
    if len(pairs) < 1900:
        raise RuntimeError(f"NTREX looks incomplete ({len(pairs)} pairs)")
    return pairs


# --------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------- #
def rule_filter(pairs: Sequence[Pair], max_words: int = 150, min_ratio: float = 0.4,
                max_ratio: float = 2.5) -> Tuple[List[Pair], Counter]:
    kept, why = [], Counter()
    for en, sw in pairs:
        if not en or not sw:
            why["empty"] += 1
        elif len(en.split()) > max_words or len(sw.split()) > max_words:
            why["too_long"] += 1
        elif key(en) == key(sw):
            why["copied_source"] += 1
        elif not (min_ratio <= len(sw) / max(len(en), 1) <= max_ratio):
            why["length_ratio"] += 1
        elif not re.search(r"[A-Za-z]", sw):
            why["no_letters"] += 1
        else:
            kept.append((en, sw))
    return kept, why


def dedupe(pairs: Sequence[Pair], seen_en: set) -> Tuple[List[Pair], int]:
    kept, dropped = [], 0
    for en, sw in pairs:
        k = key(en)
        if k in seen_en:
            dropped += 1
            continue
        seen_en.add(k)
        kept.append((en, sw))
    return kept, dropped


def decontaminate(pairs: Sequence[Pair], eval_keys: set) -> Tuple[List[Pair], int]:
    kept = [(e, s) for e, s in pairs if key(e) not in eval_keys and key(s) not in eval_keys]
    return kept, len(pairs) - len(kept)


class LaBSEScorer:
    def __init__(self, model_name="sentence-transformers/LaBSE", batch_size=256):
        from sentence_transformers import SentenceTransformer
        import torch

        self.model = SentenceTransformer(model_name, device="cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

    def __call__(self, pairs: Sequence[Pair]) -> List[float]:
        import numpy as np

        kw = dict(batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True,
                  show_progress_bar=len(pairs) > 5000)
        a = self.model.encode([p[0] for p in pairs], **kw)
        b = self.model.encode([p[1] for p in pairs], **kw)
        return np.einsum("ij,ij->i", a, b).astype(float).tolist()


def calibrate(scorer: Callable, clean: Sequence[Pair], seed: int = 0) -> dict:
    """Pick a similarity threshold from verified pairs vs shuffled (wrong) pairs."""
    import numpy as np

    rng = random.Random(seed)
    tgt = [p[1] for p in clean]
    perm = tgt[:]
    rng.shuffle(perm)
    pos = np.array(scorer(clean))
    neg = np.array(scorer([(p[0], t) for p, t in zip(clean, perm)]))
    pos5, neg99 = float(np.percentile(pos, 5)), float(np.percentile(neg, 99))
    thr = pos5 if pos5 > neg99 else (pos5 + neg99) / 2
    # report the error trade-off of the chosen threshold on the calibration data
    return {"threshold": round(thr, 4), "clean_p5": round(pos5, 4), "clean_median": round(float(np.median(pos)), 4),
            "shuffled_p99": round(neg99, 4), "shuffled_median": round(float(np.median(neg)), 4),
            "clean_kept_pct": round(100 * float(np.mean(pos >= thr)), 2),
            "shuffled_kept_pct": round(100 * float(np.mean(neg >= thr)), 2), "n": len(clean)}


def score_filter(name: str, pairs: Sequence[Pair], scorer: Callable, threshold: float,
                 out: Path) -> Tuple[List[Pair], List[float]]:
    scores = scorer(pairs) if pairs else []
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}.tsv", "w", encoding="utf-8") as f:
        f.write("score\ten\tsw\n")
        for (e, s), sc in zip(pairs, scores):
            f.write(f"{sc:.4f}\t{e}\t{s}\n")
    return [p for p, sc in zip(pairs, scores) if sc >= threshold], scores


# --------------------------------------------------------------------------- #
# main build
# --------------------------------------------------------------------------- #
def build(args, scorer: Optional[Callable] = None, loaders: Optional[dict] = None):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loaders = loaders or {}
    report: Dict = OrderedDict(sources={}, eval={})

    # ---------------- evaluation sets first (needed for decontamination) ----------------
    mafand = loaders.get("mafand", lambda: load_mafand(args.hf_token))() if ("mafand" in args.sources or args.dev_test == "mafand") else {}
    eval_sets: Dict[str, List[Pair]] = {}
    if args.dev_test == "mafand":
        dev = mafand.get("dev") or mafand.get("validation")
        test = mafand["test"]
        write_pairs(out / "dev", dev)
        write_pairs(out / "test", test)
        eval_sets["mafand_dev"], eval_sets["mafand_test"] = dev, test
    for name in args.eval:
        try:
            if name == "ntrex":
                pairs = loaders.get("ntrex", load_ntrex)()
            elif name == "tico19":
                tico = loaders.get("tico19", load_tico19)()
                if isinstance(tico, list):
                    tico = {"test": tico}
                if "dev" in tico:  # not reported, but kept out of the training data
                    eval_sets["tico19_dev"] = tico["dev"]
                pairs = tico["test"]
            else:
                raise ValueError(name)
            write_pairs(out / "eval" / name, pairs)
            eval_sets[name] = pairs
        except Exception as e:  # noqa: BLE001
            print(f"[eval] could not load {name}: {e}")
    # GoURMET: reserve the original test region (same 90/5/5 split as every earlier experiment)
    gourmet_train: Optional[List[Pair]] = None
    gourmet_test: List[Pair] = []
    if "gourmet" in args.sources and args.gourmet_src and args.gourmet_tgt:
        g_all = read_parallel(args.gourmet_src, args.gourmet_tgt)
        if args.gourmet_holdout:
            n_g = len(g_all)
            n_tr, n_dv = int(n_g * 0.9), int(n_g * 0.05)
            gourmet_train = g_all[:n_tr]                 # the old dev region (90-95%) is dropped entirely
            gourmet_test = g_all[n_tr + n_dv:]
            write_pairs(out / "eval" / "gourmet_test_raw", gourmet_test)
            eval_sets["gourmet_test_raw"] = gourmet_test
            eval_sets["gourmet_dev_region"] = g_all[n_tr:n_tr + n_dv]  # never trained on either
        else:
            gourmet_train = g_all
    if args.flores_decontaminate:
        try:
            from flores_eval import load_flores
            for split in ("dev", "devtest"):
                s, t, _ = load_flores(split, hf_token=args.hf_token)
                eval_sets[f"flores_{split}"] = list(zip(s, t))
        except Exception as e:  # noqa: BLE001
            print(f"[eval] FLORES not available for decontamination: {e}")
    eval_keys = {key(x) for pairs in eval_sets.values() for p in pairs for x in p}
    report["eval"] = {k: len(v) for k, v in eval_sets.items()}

    # ---------------- similarity threshold ----------------
    if scorer is None and not args.no_labse:
        scorer = LaBSEScorer(batch_size=args.batch_size)
    if scorer is not None:
        if args.threshold is None:
            calib_set = eval_sets.get("mafand_dev") or eval_sets.get("ntrex")
            if not calib_set:
                raise SystemExit("need MAFAND dev or NTREX to calibrate; or pass --threshold")
            cal = calibrate(scorer, calib_set)
            threshold = cal["threshold"]
            report["calibration"] = cal
            print(f"[calibration] {cal}")
        else:
            threshold = args.threshold
        report["threshold"] = threshold

    # GoURMET test, filtered: the pairs of the held-out region that LaBSE judges to be translations
    if gourmet_test and scorer is not None:
        g_scores = scorer(gourmet_test)
        g_kept = [p for p, sc in zip(gourmet_test, g_scores) if sc >= threshold]
        write_pairs(out / "eval" / "gourmet_test_filtered", g_kept)
        report["gourmet_test"] = {"raw": len(gourmet_test), "filtered": len(g_kept),
                                  "filtered_pct": round(100 * len(g_kept) / max(len(gourmet_test), 1), 1),
                                  "threshold": round(threshold, 4)}
        print(f"[gourmet test] {report['gourmet_test']}")

    # ---------------- training sources ----------------
    raw: Dict[str, List[Pair]] = {}
    for src in args.sources:
        try:
            if src == "mafand":
                raw["mafand"] = mafand["train"]
            elif src == "salt":
                salt = loaders.get("salt", lambda: load_salt(args.hf_token))()
                raw["salt"] = [p for split, ps in salt.items() for p in ps]
                report["salt_splits"] = {k: len(v) for k, v in salt.items()}
            elif src == "gourmet":
                if gourmet_train is None:
                    raise ValueError("--gourmet-src/--gourmet-tgt required")
                raw["gourmet"] = gourmet_train
            else:
                raise ValueError(src)
        except Exception as e:  # noqa: BLE001
            print(f"[source] {src} skipped: {e}")
    for corpus in args.opus:
        try:
            raw[f"opus:{corpus}"] = loaders.get(f"opus:{corpus}", lambda c=corpus: load_opus(c))()
        except Exception as e:  # noqa: BLE001
            print(f"[source] OPUS {corpus} skipped: {e}")

    seen_en: set = set()
    train: List[Pair] = []
    rng = random.Random(args.seed)
    for name, pairs in raw.items():
        st = OrderedDict(raw=len(pairs))
        p, why = rule_filter(pairs, args.max_words)
        st["after_rules"] = len(p)
        st["rule_drops"] = dict(why)
        p, n = decontaminate(p, eval_keys)
        st["dropped_eval_overlap"] = n
        p, n = dedupe(p, seen_en)
        st["dropped_duplicates"] = n
        if scorer is not None:
            thr = threshold if name in args.score_sources else min(threshold, args.curated_threshold)
            before = p
            p, scores = score_filter(name.replace(":", "_"), p, scorer, thr, out / "scores")
            st["similarity_threshold"] = round(thr, 4)
            st["dropped_low_similarity"] = len(before) - len(p)
            if name == "gourmet":
                kept_set = set(p)
                kept_rows = [(sc, e, s) for (e, s), sc in zip(before, scores) if (e, s) in kept_set]
                rej_rows = [(sc, e, s) for (e, s), sc in zip(before, scores) if (e, s) not in kept_set]
                with open(out / "audit_gourmet.tsv", "w", encoding="utf-8") as f:
                    f.write("decision\tscore\ten\tsw\n")
                    for tag, rows in (("KEPT", kept_rows), ("REJECTED", rej_rows)):
                        for sc, e, s in rng.sample(rows, min(100, len(rows))):
                            f.write(f"{tag}\t{sc:.3f}\t{e}\t{s}\n")
                # where in the file the good pairs are (10 blocks)
                blocks = []
                n_all = len(before)
                for b in range(10):
                    seg = scores[int(n_all * b / 10): int(n_all * (b + 1) / 10)]
                    blocks.append(round(100 * sum(sc >= thr for sc in seg) / max(len(seg), 1), 1))
                st["kept_pct_by_file_decile"] = blocks
        st["kept"] = len(p)
        st["kept_pct"] = round(100 * len(p) / max(len(pairs), 1), 1)
        report["sources"][name] = st
        train.extend(p)
        print(f"[{name}] {st}")

    rng.shuffle(train)
    write_pairs(out / "train", train)
    report["train_pairs"] = len(train)
    (out / "corpus_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\ntrain pairs: {len(train):,}  ->  {out.resolve()}")
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sources", nargs="*", default=["mafand", "salt", "gourmet"],
                    choices=["mafand", "salt", "gourmet"])
    ap.add_argument("--opus", nargs="*", default=[], help="extra OPUS en-sw corpora, e.g. Tanzil Tatoeba")
    ap.add_argument("--eval", nargs="*", default=["ntrex", "tico19"], choices=["ntrex", "tico19"])
    ap.add_argument("--dev-test", default="mafand", choices=["mafand", "none"],
                    help="where dev.* / test.* come from")
    ap.add_argument("--gourmet-holdout", action=argparse.BooleanOptionalAction, default=True,
                    help="reserve GoURMET's original test region (last 5%%) as eval/gourmet_test_{raw,filtered} "
                         "and train only on the first 90%% (default: on)")
    ap.add_argument("--gourmet-src")
    ap.add_argument("--gourmet-tgt")
    ap.add_argument("--threshold", type=float, default=None,
                    help="LaBSE cosine threshold; default = calibrated on MAFAND dev")
    ap.add_argument("--score-sources", nargs="*", default=["gourmet", "opus:Tanzil", "opus:Tatoeba"],
                    help="sources filtered at the full threshold (crawled/aligned automatically)")
    ap.add_argument("--curated-threshold", type=float, default=0.5,
                    help="looser threshold for human-made sources (catches only blatant errors)")
    ap.add_argument("--no-labse", action="store_true", help="skip similarity filtering (not recommended)")
    ap.add_argument("--flores-decontaminate", action="store_true",
                    help="also remove training pairs that occur in FLORES dev/devtest (needs HF login)")
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--max-words", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
