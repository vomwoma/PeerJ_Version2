#!/usr/bin/env python
"""
Hybrid Morfessor + BPE preprocessing for English -> Swahili (GoURMET).

Produces the same file layout as bpe_preprocessing.py / morfessor_preprocessing.py
(train/dev/test .en/.sw raw text, *.bpe piece files, bpe.en.model, bpe.sw.model,
metadata.json), so the existing dataset.py / training scripts can consume it,
plus:

    morfessor_sw.pkl          Morfessor model + protected-word list
    train.sw.morf ...         morph-segmented text with the ⁐ joiner
    hybrid_config.json        everything HybridTokenizer needs at inference time
    segmentation_stats.json   how aggressively words were split, pieces/sentence

The split is identical to the BPE-only and Morfessor-only runs (first 90% train,
next 5% dev, last 5% test, no shuffling), so test-set scores are comparable.

Usage
-----
python hybrid_preprocessing.py --src cleanGoURMETEng.txt --tgt cleanGoURMETSwa.txt \
       --output data/hybrid_morf_bpe --src-vocab-size 16000 --tgt-vocab-size 16000

Diagnostic for an existing Morfessor model (e.g. the Morfessor-only run):
python hybrid_preprocessing.py --inspect-morfessor data/morfessor_fixed_only/morfessor_sw.pkl \
       --inspect-text data/morfessor_fixed_only/dev.sw
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import statistics
from collections import Counter
from pathlib import Path

from hybrid_tokenizer import (BOS, EOS, MARKER, PAD, UNK, HybridTokenizer,
                              LangProcessor, MorphSegmenter, segmentable_core)

LANGS = {"src": "en", "tgt": "sw"}


def read_parallel(src_file, tgt_file):
    src = Path(src_file).read_text(encoding="utf-8").split("\n")
    tgt = Path(tgt_file).read_text(encoding="utf-8").split("\n")
    if len(src) != len(tgt):
        raise ValueError(f"line count mismatch: {len(src)} vs {len(tgt)}")
    # filter *pairs* jointly so a blank line on one side can never misalign the corpus
    pairs = [(s.strip(), t.strip()) for s, t in zip(src, tgt) if s.strip() and t.strip()]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def train_sentencepiece(corpus: Path, prefix: Path, vocab_size: int, threads: int):
    from sentencepiece import SentencePieceTrainer

    print(f"[spm] training BPE ({vocab_size}) on {corpus.name} -> {prefix.name}.model")
    SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(prefix), vocab_size=vocab_size,
        model_type="bpe", character_coverage=0.9995,
        pad_id=PAD, unk_id=UNK, bos_id=BOS, eos_id=EOS,
        num_threads=threads, input_sentence_size=3_000_000, shuffle_input_sentence=True,
        max_sentence_length=16384,
    )


def word_counts_for_morfessor(lines, min_len):
    counts = Counter()
    for line in lines:
        for tok in line.split():
            core = segmentable_core(tok, min_len)
            if core:
                counts[core] += 1
    return counts


def segmentation_stats(seg: MorphSegmenter, lines, n_examples=25, seed=0):
    tokens = split_tokens = morphs = 0
    split_types = {}
    for line in lines:
        for tok in line.split():
            pieces = seg.segment_token(tok)
            tokens += 1
            morphs += len(pieces)
            if len(pieces) > 1:
                split_tokens += 1
                split_types[tok] = " + ".join(p.replace(MARKER, "") for p in pieces)
    rng = random.Random(seed)
    examples = rng.sample(sorted(split_types.items()), min(n_examples, len(split_types)))
    return {
        "tokens": tokens,
        "tokens_split_pct": round(100 * split_tokens / max(tokens, 1), 2),
        "morphs_per_token": round(morphs / max(tokens, 1), 3),
        "examples": dict(examples),
    }


def inspect_morfessor(pkl_path, text_path, n_lines=2000):
    """Show how an existing Morfessor model segments real text.

    Compares string input with tuple-of-characters input: if the model was
    trained on tuples (as in morfessor_preprocessing.py) the string path finds no
    known morphs and leaves almost every word whole.
    """
    with open(pkl_path, "rb") as f:
        obj = pickle.load(f)
    model = obj["model"] if isinstance(obj, dict) else obj
    lines = Path(text_path).read_text(encoding="utf-8").split("\n")[:n_lines]
    words = [w for l in lines for w in l.split()]
    types = list(dict.fromkeys(words))[:5000]

    def rate(convert):
        split, ex = 0, []
        for w in types:
            segs, _ = model.viterbi_segment(convert(w))
            if len(segs) > 1:
                split += 1
                if len(ex) < 12:
                    ex.append(" + ".join("".join(s) if not isinstance(s, str) else s for s in segs))
        return 100 * split / max(len(types), 1), ex

    lex = list(model.get_constructions())[:5] if hasattr(model, "get_constructions") else []
    print(f"Lexicon sample (key types reveal how it was trained): {lex}")
    for name, conv in (("str input  ", lambda w: w), ("tuple input", lambda w: tuple(w))):
        try:
            pct, ex = rate(conv)
            print(f"{name}: {pct:5.1f}% of {len(types)} word types split. e.g. {ex}")
        except Exception as e:  # noqa: BLE001
            print(f"{name}: failed ({e})")


def prepare(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    src, tgt = read_parallel(args.src, args.tgt)
    if args.dev_src or args.test_src:
        # explicit held-out sets (e.g. from build_clean_corpus.py): all of --src/--tgt is training data
        if not (args.dev_src and args.dev_tgt and args.test_src and args.test_tgt):
            raise SystemExit("--dev-src/--dev-tgt/--test-src/--test-tgt must be given together")
        ds, dt = read_parallel(args.dev_src, args.dev_tgt)
        ts, tt = read_parallel(args.test_src, args.test_tgt)
        n_train = len(src)
        src, tgt = src + ds + ts, tgt + dt + tt
        idx = {"train": list(range(n_train)), "dev": list(range(n_train, n_train + len(ds))),
               "test": list(range(n_train + len(ds), len(src)))}
    else:
        n = len(src)
        order = list(range(n))
        if args.shuffle:
            random.Random(args.seed).shuffle(order)
        n_train, n_dev = int(n * args.train_split), int(n * args.dev_split)
        idx = {"train": order[:n_train], "dev": order[n_train:n_train + n_dev],
               "test": order[n_train + n_dev:]}
    for name, ids in idx.items():
        (out / f"{name}.en").write_text("\n".join(src[i] for i in ids) + "\n", encoding="utf-8")
        (out / f"{name}.sw").write_text("\n".join(tgt[i] for i in ids) + "\n", encoding="utf-8")
        print(f"{name:5s}: {len(ids):,}")

    morph_sides = {"tgt": {"tgt"}, "src": {"src"}, "both": {"src", "tgt"}, "none": set()}[args.morph_langs]
    config = {
        "segmentation": "hybrid_morfessor_bpe" if morph_sides else "bpe_only",
        "marker": MARKER,
        "src_lang": "en", "tgt_lang": "sw",
        "morph_langs": sorted(morph_sides),
        "protect_top_k": args.protect_top_k, "min_len": args.min_len,
        "dampening": args.dampening, "corpusweight": args.corpusweight,
        "src_vocab_size": args.src_vocab_size, "tgt_vocab_size": args.tgt_vocab_size,
    }
    stats = {}
    segmenters = {}

    for side, lang in LANGS.items():
        train_lines = [src[i] if side == "src" else tgt[i] for i in idx["train"]]
        sp_input = out / f"train.{lang}"
        if side in morph_sides:
            counts = word_counts_for_morfessor(train_lines, args.min_len)
            seg = MorphSegmenter.train(
                counts, protect_top_k=args.protect_top_k, min_len=args.min_len,
                dampening=args.dampening, corpusweight=args.corpusweight,
                max_types=args.morf_max_types, max_epochs=args.morf_max_epochs)
            seg.save(out / f"morfessor_{lang}.pkl")
            segmenters[side] = seg
            for name in idx:
                lines = (out / f"{name}.{lang}").read_text(encoding="utf-8").split("\n")[:-1]
                (out / f"{name}.{lang}.morf").write_text(
                    "\n".join(seg.segment_line(l) for l in lines) + "\n", encoding="utf-8")
            sp_input = out / f"train.{lang}.morf"
            stats[f"{lang}_morfessor"] = segmentation_stats(seg, train_lines[:20000])
            config[f"{side}_morfessor"] = f"morfessor_{lang}.pkl"
            print(f"[morfessor:{lang}] {stats[f'{lang}_morfessor']['tokens_split_pct']}% tokens split, "
                  f"{stats[f'{lang}_morfessor']['morphs_per_token']} morphs/token")
        else:
            config[f"{side}_morfessor"] = None

        vocab = args.src_vocab_size if side == "src" else args.tgt_vocab_size
        train_sentencepiece(sp_input, out / f"bpe.{lang}", vocab, args.threads)
        config[f"{side}_sp_model"] = f"bpe.{lang}.model"

    (out / "hybrid_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                            encoding="utf-8")
    tok = HybridTokenizer.from_config(out / "hybrid_config.json")

    # piece files in the format dataset.py expects (space-separated SentencePiece pieces)
    for side, lang in LANGS.items():
        proc: LangProcessor = tok.src if side == "src" else tok.tgt
        for name in idx:
            lines = (out / f"{name}.{lang}").read_text(encoding="utf-8").split("\n")[:-1]
            encoded = [" ".join(proc.encode_pieces(l)) for l in lines]
            (out / f"{name}.{lang}.bpe").write_text("\n".join(encoded) + "\n", encoding="utf-8")
            if name == "train":
                lens = [len(e.split()) for e in encoded]
                stats[f"{lang}_pieces_per_sentence"] = {
                    "mean": round(statistics.mean(lens), 2),
                    "p95": sorted(lens)[int(0.95 * len(lens))], "max": max(lens),
                    "pct_over_128": round(100 * sum(l > 126 for l in lens) / len(lens), 2)}

    # round-trip check: decode(encode(x)) must reproduce x (modulo whitespace)
    bad = 0
    sample = (out / "dev.sw").read_text(encoding="utf-8").split("\n")[:2000]
    for line in sample:
        if tok.tgt.decode(tok.tgt.encode(line)) != " ".join(line.split()):
            bad += 1
    stats["sw_roundtrip_mismatch_pct"] = round(100 * bad / max(len(sample), 1), 2)
    print(f"[check] Swahili detokenisation round-trip mismatches: {stats['sw_roundtrip_mismatch_pct']}% "
          "(non-zero only from SentencePiece NFKC normalisation / unknown characters)")

    (out / "segmentation_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False),
                                                 encoding="utf-8")
    meta = {
        "n_train": len(idx["train"]), "n_dev": len(idx["dev"]), "n_test": len(idx["test"]),
        "use_morfessor": bool(morph_sides), "segmentation": config["segmentation"],
        "bpe_vocab_size": args.tgt_vocab_size,
        "morfessor_model": str(out / "morfessor_sw.pkl") if "tgt" in morph_sides else None,
        "bpe_en_model": str(out / "bpe.en.model"), "bpe_sw_model": str(out / "bpe.sw.model"),
        "hybrid_config": str(out / "hybrid_config.json"),
        "special_tokens": {"pad": PAD, "unk": UNK, "bos": BOS, "eos": EOS},
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2))
    summary = {k: ({kk: vv for kk, vv in v.items() if kk != "examples"} if isinstance(v, dict) else v)
               for k, v in stats.items()}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Hybrid Morfessor+BPE data ready -> {out.resolve()}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src")
    p.add_argument("--tgt")
    p.add_argument("--output")
    p.add_argument("--src-vocab-size", type=int, default=16000)
    p.add_argument("--tgt-vocab-size", type=int, default=16000)
    p.add_argument("--morph-langs", choices=["tgt", "src", "both", "none"], default="tgt",
                   help="which side(s) get Morfessor before BPE (default: Swahili target only; "
                        "'none' = plain BPE control with identical splits and code)")
    p.add_argument("--protect-top-k", type=int, default=1000,
                   help="the K most frequent words are never split")
    p.add_argument("--min-len", type=int, default=4, help="words shorter than this are never split")
    p.add_argument("--dampening", choices=["log", "ones", "none"], default="log",
                   help="Morfessor frequency dampening (log = Morfessor CLI default for large corpora)")
    p.add_argument("--corpusweight", type=float, default=1.0,
                   help="Morfessor alpha: higher -> fewer, longer morphs")
    p.add_argument("--morf-max-types", type=int, default=None,
                   help="train Morfessor on only the N most frequent types (faster)")
    p.add_argument("--morf-max-epochs", type=int, default=None)
    p.add_argument("--train-split", type=float, default=0.9)
    p.add_argument("--dev-split", type=float, default=0.05)
    p.add_argument("--dev-src", help="explicit dev set (English); disables the percentage split")
    p.add_argument("--dev-tgt")
    p.add_argument("--test-src", help="explicit test set (English)")
    p.add_argument("--test-tgt")
    p.add_argument("--shuffle", action="store_true",
                   help="shuffle before splitting (OFF by default to match the BPE/Morfessor runs)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--inspect-morfessor", help="diagnose an existing Morfessor .pkl and exit")
    p.add_argument("--inspect-text", help="text file used with --inspect-morfessor")
    args = p.parse_args()

    if args.inspect_morfessor:
        inspect_morfessor(args.inspect_morfessor, args.inspect_text)
        return
    if not (args.src and args.tgt and args.output):
        p.error("--src, --tgt and --output are required")
    prepare(args)


if __name__ == "__main__":
    main()
