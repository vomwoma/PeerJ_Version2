#!/usr/bin/env python
"""
Benchmark the hybrid Morfessor+BPE Transformer against NLLB-200 and M2M-100
on two test sets, English -> Swahili:

  * GoURMET test split  (in-domain for the hybrid model; same split as the
                         BPE-only and Morfessor-only runs)
  * FLORES dev/devtest  (out-of-domain, the standard NLLB/M2M benchmark)

All systems are scored identically on detokenised output vs raw references:
BLEU, spBLEU (FLORES-200 SPM), chrF++, optional COMET, plus a paired bootstrap
test of every system against the hybrid model.

Fairness notes written into the report:
  * NLLB-200 / M2M-100 are massively multilingual models trained on far more
    data; the hybrid model is trained only on ~140k GoURMET pairs.
  * GoURMET is public (OPUS), so it may overlap NLLB/M2M training data, which
    would favour them on the GoURMET test.  FLORES devtest was held out from
    NLLB training.

Example
-------
python baseline_comparison.py \
    --hybrid-checkpoint checkpoints/hybrid_morf_bpe/best.pt \
    --hybrid-tokenizer data/hybrid_morf_bpe \
    --gourmet-dir data/hybrid_morf_bpe \
    --baselines nllb-600M m2m-418M --beam 5 --comet --bootstrap 1000 \
    --out-dir results/comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Dict, List

HF_MODELS = {
    "nllb-600M": ("facebook/nllb-200-distilled-600M", "nllb"),
    "nllb-1.3B": ("facebook/nllb-200-distilled-1.3B", "nllb"),
    "nllb-3.3B": ("facebook/nllb-200-3.3B", "nllb"),
    "m2m-418M": ("facebook/m2m100_418M", "m2m"),
    "m2m-1.2B": ("facebook/m2m100_1.2B", "m2m"),
}
LANG_CODES = {"nllb": ("eng_Latn", "swh_Latn"), "m2m": ("en", "sw")}


def read_lines(p) -> List[str]:
    lines = Path(p).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


# --------------------------------------------------------------------------- #
# Hugging Face baselines
# --------------------------------------------------------------------------- #
def translate_hf(model_key: str, sentences: List[str], beam: int, batch_size: int,
                 max_new_tokens: int = 256) -> List[str]:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    repo, family = HF_MODELS[model_key]
    src_code, tgt_code = LANG_CODES[family]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    import transformers
    from packaging.version import Version

    tok = AutoTokenizer.from_pretrained(repo, src_lang=src_code)
    tok.src_lang = src_code
    # `torch_dtype` was renamed `dtype` in transformers 4.56
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    model = AutoModelForSeq2SeqLM.from_pretrained(repo, **{dtype_kw: dtype})
    model.to(device).eval()
    forced_bos = tok.get_lang_id(tgt_code) if family == "m2m" else tok.convert_tokens_to_ids(tgt_code)

    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]), reverse=True)
    out: List[str] = [""] * len(sentences)
    for start in tqdm(range(0, len(order), batch_size), desc=model_key, leave=False):
        idx = order[start:start + batch_size]
        batch = tok([sentences[i] for i in idx], return_tensors="pt", padding=True,
                    truncation=True, max_length=256).to(device)
        with torch.no_grad():
            gen = model.generate(**batch, forced_bos_token_id=forced_bos, num_beams=beam,
                                 max_new_tokens=max_new_tokens)
        for i, text in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = text.strip()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
# custom Transformer systems (hybrid, BPE-only, ...)
# --------------------------------------------------------------------------- #
class CustomSystem:
    def __init__(self, name, ckpt, tok_spec, n_heads, batch_size):
        self.name, self.ckpt, self.tok_spec = name, ckpt, tok_spec
        self.n_heads, self.batch_size = n_heads, batch_size
        self._loaded = None

    def translate(self, sentences, beam):
        import torch
        from hybrid_tokenizer import HybridTokenizer
        from nmt_utils import load_model, translate

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self._loaded is None:
            model, cfg, meta = load_model(self.ckpt, device, n_heads=self.n_heads)
            spec = self.tok_spec or meta.get("tokenizer")
            if not spec:
                raise ValueError(f"{self.name}: pass a tokenizer dir; none is stored in {self.ckpt}")
            tok = HybridTokenizer.load(spec)
            if (tok.src.vocab_size(), tok.tgt.vocab_size()) != (cfg["src_vocab_size"], cfg["tgt_vocab_size"]):
                raise ValueError(f"{self.name}: tokenizer/checkpoint vocab mismatch")
            if not tok.reversible:
                print(f"WARNING [{self.name}]: irreversible legacy Morfessor segmentation -> "
                      "scores not comparable")
            self._loaded = (model, tok, device)
        model, tok, device = self._loaded
        return translate(model, tok, sentences, device, batch_size=self.batch_size,
                         beam_size=beam, progress=True)

    def unload(self):
        self._loaded = None


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def write_reports(report: dict, out: Path, reference: str):
    rows = []
    for ds, block in report["datasets"].items():
        for sysname, m in block["results"].items():
            sig = block.get("bootstrap", {}).get(sysname, {})
            rows.append({
                "dataset": ds, "system": sysname, "n": m["n"], "BLEU": m["bleu"],
                "spBLEU": m.get("spbleu"), "chrF++": m["chrf++"], "COMET": m.get("comet"),
                "len_ratio": m["len_ratio"], "empty": m["empty_hyps"],
                "dBLEU_vs_ref": sig.get("bleu", {}).get("delta"),
                "BLEU_CI95": sig.get("bleu", {}).get("ci95"),
                "BLEU_p": sig.get("bleu", {}).get("p_value"),
                "dchrF++_vs_ref": sig.get("chrf++", {}).get("delta"),
                "chrF++_CI95": sig.get("chrf++", {}).get("ci95"),
                "chrF++_p": sig.get("chrf++", {}).get("p_value"),
                "seconds": block["timing"].get(sysname),
            })
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md = [f"# English→Swahili: hybrid Morfessor+BPE vs NLLB-200 vs M2M-100\n",
          f"Decoding: beam {report['beam']}. Δ columns = system − `{reference}` "
          "(paired bootstrap, 95% CI, one-sided p).\n"]
    for ds in report["datasets"]:
        md.append(f"\n## {ds}\n")
        md.append("| System | BLEU | spBLEU | chrF++ | COMET | len | ΔBLEU [95% CI] p | ΔchrF++ [95% CI] p |")
        md.append("|---|---:|---:|---:|---:|---:|---|---|")
        for r in (r for r in rows if r["dataset"] == ds):
            def d(k, ci, p):
                if r[k] is None:
                    return "reference" if r["system"] == reference else "–"
                return f"{r[k]:+.2f} [{r[ci][0]:+.2f}, {r[ci][1]:+.2f}] p={r[p]}"
            md.append(f"| {r['system']} | {fmt(r['BLEU'])} | {fmt(r['spBLEU'])} | {fmt(r['chrF++'])} | "
                      f"{fmt(r['COMET'])} | {fmt(r['len_ratio'], 3)} | {d('dBLEU_vs_ref', 'BLEU_CI95', 'BLEU_p')} | "
                      f"{d('dchrF++_vs_ref', 'chrF++_CI95', 'chrF++_p')} |")
    md.append("\n## Caveats\n")
    md += [f"- {c}" for c in report["caveats"]]
    (out / "results.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hybrid-checkpoint", required=True)
    ap.add_argument("--hybrid-tokenizer", default=None,
                    help="hybrid data dir or hybrid_config.json (default: path stored in checkpoint)")
    ap.add_argument("--hybrid-name", default="hybrid-morf+bpe")
    ap.add_argument("--extra-system", nargs=3, action="append", default=[],
                    metavar=("NAME", "CKPT", "TOKENIZER"),
                    help="another model.py checkpoint to include, e.g. the BPE-only parent model")
    ap.add_argument("--n-heads", type=int, default=None)
    ap.add_argument("--baselines", nargs="*", default=["nllb-600M", "m2m-418M"],
                    choices=list(HF_MODELS.keys()))
    ap.add_argument("--datasets", nargs="+", default=["gourmet", "flores"], choices=["gourmet", "flores"])
    ap.add_argument("--gourmet-dir", default=None, help="dir with test.en / test.sw (preprocessing output)")
    ap.add_argument("--test-name", default="GoURMET-test",
                    help="label for the data dir's test split (e.g. MAFAND-test for the clean corpus)")
    ap.add_argument("--extra-test", nargs=3, action="append", default=[], metavar=("NAME", "SRC", "REF"),
                    help="additional test set, e.g. NTREX data/clean_en_sw/eval/ntrex.en data/clean_en_sw/eval/ntrex.sw")
    ap.add_argument("--flores-split", default="devtest", choices=["dev", "devtest"])
    ap.add_argument("--flores-dir", default=None)
    ap.add_argument("--flores-source", default="auto", choices=["auto", "local", "flores_plus", "facebook"])
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--max-sentences", type=int, default=None,
                    help="score only the first N sentences of each set (quick runs)")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--comet", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000, help="0 disables significance testing")
    ap.add_argument("--overwrite", action="store_true", help="re-translate even if cached hyps exist")
    ap.add_argument("--out-dir", default="results/comparison")
    args = ap.parse_args()

    from flores_eval import load_flores
    from metrics import paired_bootstrap, score_corpus

    out = Path(args.out_dir)
    (out / "hyps").mkdir(parents=True, exist_ok=True)

    # ------------------------------ test sets ------------------------------ #
    test_sets: Dict[str, tuple] = {}
    if "gourmet" in args.datasets:
        gdir = Path(args.gourmet_dir or args.hybrid_tokenizer or "")
        if not (gdir / "test.en").exists():
            ap.error("--gourmet-dir must contain test.en and test.sw")
        test_sets[args.test_name] = (read_lines(gdir / "test.en"), read_lines(gdir / "test.sw"))
    for name, src_f, ref_f in args.extra_test:
        s, t = read_lines(src_f), read_lines(ref_f)
        if len(s) != len(t):
            ap.error(f"--extra-test {name}: {len(s)} sources vs {len(t)} references")
        test_sets[name] = (s, t)
    if "flores" in args.datasets:
        s, t, prov = load_flores(args.flores_split, flores_dir=args.flores_dir,
                                 source=args.flores_source, hf_token=args.hf_token)
        print(f"FLORES {args.flores_split}: {len(s)} sentences from {prov}")
        test_sets[f"FLORES-{args.flores_split}"] = (s, t)
    if args.max_sentences:
        test_sets = {k: (s[: args.max_sentences], t[: args.max_sentences]) for k, (s, t) in test_sets.items()}

    # ------------------------------- systems ------------------------------- #
    custom = [CustomSystem(args.hybrid_name, args.hybrid_checkpoint, args.hybrid_tokenizer,
                           args.n_heads, args.batch_size)]
    custom += [CustomSystem(n, c, t, args.n_heads, args.batch_size) for n, c, t in args.extra_system]
    system_names = [c.name for c in custom] + list(args.baselines)

    hyps: Dict[str, Dict[str, List[str]]] = {ds: {} for ds in test_sets}
    timing: Dict[str, Dict[str, float]] = {ds: {} for ds in test_sets}

    def cached(ds, name):
        return out / "hyps" / f"{ds}.{name}.sw"

    # one model in memory at a time: loop systems outer, datasets inner
    for sysname in system_names:
        for ds, (srcs, _) in test_sets.items():
            path = cached(ds, sysname)
            if path.exists() and not args.overwrite:
                h = read_lines(path)
                if len(h) == len(srcs):
                    hyps[ds][sysname] = h
                    print(f"[cache] {ds} / {sysname}")
                    continue
            print(f"\n>>> translating {ds} ({len(srcs)}) with {sysname}")
            t0 = time.time()
            cs = next((c for c in custom if c.name == sysname), None)
            h = cs.translate(srcs, args.beam) if cs else translate_hf(sysname, srcs, args.beam, args.batch_size)
            timing[ds][sysname] = round(time.time() - t0, 1)
            path.write_text("\n".join(x.replace("\n", " ") for x in h) + "\n", encoding="utf-8")
            hyps[ds][sysname] = h
        cs = next((c for c in custom if c.name == sysname), None)
        if cs:
            cs.unload()

    # ------------------------------- scoring ------------------------------- #
    report = {"beam": args.beam, "reference_system": args.hybrid_name, "datasets": {},
              "caveats": [
                  "NLLB-200 and M2M-100 are pretrained multilingual models trained on orders of magnitude "
                  "more data; the hybrid model sees only the GoURMET training split.",
                  "GoURMET is publicly released (OPUS), so NLLB/M2M training data may overlap the GoURMET "
                  "test split, which would inflate their GoURMET scores.",
                  "FLORES is out-of-domain for the hybrid model (GoURMET is news/BBC + religious text).",
                  "spBLEU uses the FLORES-200 SentencePiece model, the metric NLLB reports; BLEU uses the "
                  "13a tokenizer. Compare numbers only within the same metric.",
              ]}
    for ds, (srcs, refs) in test_sets.items():
        res = {}
        for sysname in system_names:
            res[sysname] = score_corpus(hyps[ds][sysname], refs, srcs=srcs, comet=args.comet)
            r = res[sysname]
            print(f"{ds:15s} {sysname:18s} BLEU {r['bleu']:6.2f} spBLEU {fmt(r.get('spbleu')):>6} "
                  f"chrF++ {r['chrf++']:6.2f} COMET {fmt(r.get('comet')):>6} len {r['len_ratio']:.3f}")
        block = {"n": len(refs), "results": res, "timing": timing[ds]}
        if args.bootstrap and len(system_names) > 1:
            block["bootstrap"] = paired_bootstrap(hyps[ds], refs, args.hybrid_name, n_samples=args.bootstrap)
        block["examples"] = [{"src": srcs[i], "ref": refs[i], **{n: hyps[ds][n][i] for n in system_names}}
                             for i in range(min(5, len(srcs)))]
        report["datasets"][ds] = block

    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + write_reports(report, out, args.hybrid_name))
    print(f"\nreports: {out / 'results.md'}, {out / 'results.csv'}, {out / 'results.json'}")


if __name__ == "__main__":
    main()
