#!/usr/bin/env python
"""
FLORES evaluation of the hybrid Morfessor+BPE Transformer (English -> Swahili).

FLORES is an out-of-domain benchmark for a GoURMET-trained model (Wikinews /
Wikivoyage / Wikibooks sentences, professionally translated), so it measures
how well the model generalises beyond its training domain.

Data sources, tried in order (``--source auto``):
  1. ``--flores-dir``  local copy (flores200_dataset/devtest/eng_Latn.devtest or
                       <dir>/<split>/<code>.txt)
  2. openlanguagedata/flores_plus   (Hugging Face, gated: accept the terms on the
                       dataset page and log in with `huggingface-cli login` or HF_TOKEN)
  3. facebook/flores  (original FLORES-200; script-based, needs datasets<4.0)

Examples
--------
# hybrid model only
python flores_eval.py --system hybrid checkpoints/hybrid_morf_bpe/best.pt data/hybrid_morf_bpe \
       --split devtest --beam 5 --out-dir results/flores

# hybrid + earlier BPE-only model, with paired bootstrap between them
python flores_eval.py --system hybrid checkpoints/hybrid_morf_bpe/best.pt data/hybrid_morf_bpe \
       --system bpe_only checkpoints/parent_en_sw_stable_bpe/parent_model.pt data/bpe_fixed_only \
       --n-heads 8 --bootstrap 1000
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

FLORES_SPLITS = ("dev", "devtest")


# --------------------------------------------------------------------------- #
# FLORES loading
# --------------------------------------------------------------------------- #
def _read(p: Path) -> List[str]:
    lines = p.read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def _load_local(root: Path, split: str, code: str) -> Optional[List[str]]:
    for cand in (root / split / f"{code}.{split}", root / split / f"{code}.txt",
                 root / f"{code}.{split}", root / "flores200_dataset" / split / f"{code}.{split}"):
        if cand.exists():
            return _read(cand)
    pq = root / split / f"{code}.parquet"
    if pq.exists():
        import pandas as pd
        df = pd.read_parquet(pq).sort_values("id")
        return df["text"].tolist()
    return None


def _load_flores_plus(split: str, src_code: str, tgt_code: str, token: Optional[str]):
    from datasets import load_dataset

    def side(code):
        ds = load_dataset("openlanguagedata/flores_plus", code, split=split, token=token)
        return {int(r["id"]): r["text"] for r in ds}

    s, t = side(src_code), side(tgt_code)
    ids = sorted(set(s) & set(t))
    return [s[i] for i in ids], [t[i] for i in ids]


def _load_facebook_flores(split: str, src_code: str, tgt_code: str, token: Optional[str]):
    from datasets import load_dataset

    ds = load_dataset("facebook/flores", f"{src_code}-{tgt_code}", split=split,
                      trust_remote_code=True, token=token)
    return list(ds[f"sentence_{src_code}"]), list(ds[f"sentence_{tgt_code}"])


def load_flores(split: str = "devtest", src_code: str = "eng_Latn", tgt_code: str = "swh_Latn",
                flores_dir: Optional[str] = None, source: str = "auto",
                hf_token: Optional[str] = None) -> Tuple[List[str], List[str], str]:
    """Return (source sentences, reference sentences, provenance string)."""
    if split not in FLORES_SPLITS:
        raise ValueError(f"split must be one of {FLORES_SPLITS}")
    hf_token = hf_token or os.environ.get("HF_TOKEN")
    errors = []
    if flores_dir and source in ("auto", "local"):
        s = _load_local(Path(flores_dir), split, src_code)
        t = _load_local(Path(flores_dir), split, tgt_code)
        if s and t:
            assert len(s) == len(t), "local FLORES files differ in length"
            return s, t, f"local:{flores_dir}"
        errors.append(f"local: files for {src_code}/{tgt_code} not found under {flores_dir}")
    loaders = []
    if source in ("auto", "flores_plus"):
        loaders.append(("openlanguagedata/flores_plus", _load_flores_plus))
    if source in ("auto", "facebook"):
        loaders.append(("facebook/flores", _load_facebook_flores))
    for name, fn in loaders:
        try:
            s, t = fn(split, src_code, tgt_code, hf_token)
            if s:
                return s, t, f"hf:{name}"
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:300]}")
    raise RuntimeError("Could not load FLORES.\n  " + "\n  ".join(errors) +
                       "\nFor flores_plus: accept the terms at https://huggingface.co/datasets/"
                       "openlanguagedata/flores_plus and run `huggingface-cli login` (or set HF_TOKEN).")


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def run_custom_system(name, ckpt, tok_spec, srcs, device, beam, batch_size, n_heads):
    from hybrid_tokenizer import HybridTokenizer
    from nmt_utils import load_model, translate

    model, cfg, meta = load_model(ckpt, device, n_heads=n_heads)
    tok_spec = tok_spec or meta.get("tokenizer")
    if not tok_spec:
        raise ValueError(f"{name}: no tokenizer given and none stored in the checkpoint")
    tok = HybridTokenizer.load(tok_spec)
    if tok.tgt.vocab_size() != cfg["tgt_vocab_size"] or tok.src.vocab_size() != cfg["src_vocab_size"]:
        raise ValueError(f"{name}: tokenizer vocab ({tok.src.vocab_size()}/{tok.tgt.vocab_size()}) "
                         f"does not match checkpoint ({cfg['src_vocab_size']}/{cfg['tgt_vocab_size']})")
    if not tok.reversible:
        print(f"WARNING [{name}]: legacy Morfessor-only segmentation is not reversible; its output "
              "keeps morph-internal spaces, so its scores are not comparable to the others.")
    print(f"[{name}] {cfg}")
    hyps = translate(model, tok, srcs, device, batch_size=batch_size, beam_size=beam, progress=True)
    del model
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    return hyps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", nargs="+", action="append", metavar=("NAME CKPT", "TOKENIZER"),
                    required=True, help="NAME CHECKPOINT [TOKENIZER_DIR_OR_hybrid_config.json]; repeatable")
    ap.add_argument("--split", default="devtest", choices=FLORES_SPLITS)
    ap.add_argument("--src-code", default="eng_Latn")
    ap.add_argument("--tgt-code", default="swh_Latn")
    ap.add_argument("--flores-dir", default=None)
    ap.add_argument("--source", default="auto", choices=["auto", "local", "flores_plus", "facebook"])
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--n-heads", type=int, default=None,
                    help="attention heads, needed only if a checkpoint does not record it")
    ap.add_argument("--comet", action="store_true", help="also compute COMET (Unbabel/wmt22-comet-da)")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="paired bootstrap samples between systems (first system = reference)")
    ap.add_argument("--out-dir", default="results/flores")
    args = ap.parse_args()

    import torch
    from metrics import paired_bootstrap, score_corpus

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    srcs, refs, prov = load_flores(args.split, args.src_code, args.tgt_code, args.flores_dir,
                                   args.source, args.hf_token)
    print(f"FLORES {args.split}: {len(srcs)} sentences ({prov})")

    systems, results = {}, {}
    for spec in args.system:
        if len(spec) not in (2, 3):
            ap.error("--system takes NAME CHECKPOINT [TOKENIZER]")
        name, ckpt = spec[0], spec[1]
        tok_spec = spec[2] if len(spec) == 3 else None
        hyps = run_custom_system(name, ckpt, tok_spec, srcs, device, args.beam, args.batch_size, args.n_heads)
        (out / f"flores_{args.split}.{name}.hyp.sw").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        results[name] = score_corpus(hyps, refs, srcs=srcs, comet=args.comet)
        systems[name] = hyps
        r = results[name]
        print(f"[{name}] BLEU {r['bleu']} | spBLEU {r.get('spbleu')} | chrF++ {r['chrf++']} "
              f"| COMET {r.get('comet')} | len {r['len_ratio']} | empty {r['empty_hyps']}")

    report = {"dataset": f"FLORES {args.split} {args.src_code}->{args.tgt_code}", "provenance": prov,
              "n": len(srcs), "beam": args.beam, "results": results}
    if args.bootstrap and len(systems) > 1:
        base = args.system[0][0]
        report["paired_bootstrap_vs_" + base] = paired_bootstrap(systems, refs, base, n_samples=args.bootstrap)
    (out / f"flores_{args.split}_metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for i in range(min(3, len(srcs))):
        print(f"\nSRC: {srcs[i]}\nREF: {refs[i]}")
        for n, h in systems.items():
            print(f"{n.upper():>4}: {h[i]}")
    print(f"\nwritten to {out.resolve()}")


if __name__ == "__main__":
    main()
