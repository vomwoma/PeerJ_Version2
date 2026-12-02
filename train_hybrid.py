#!/usr/bin/env python
"""
Train the English->Swahili Transformer (model.py) on hybrid Morfessor+BPE data.

Works on any directory produced by hybrid_preprocessing.py (and, for a like-for-
like re-run, on bpe_preprocessing.py output too).  Key differences from
train-parent-model.py / evaluate.py:

  * the saved ``model_config`` is the configuration actually trained
  * over-long pairs are dropped instead of truncated (truncation + EOS teaches
    the model to stop mid-sentence); default limit 128 pieces because Morfessor
    splitting makes Swahili sequences longer than plain BPE
  * length-bucketed batches, warmup + inverse-sqrt LR, label smoothing,
    bf16 autocast when available
  * model selection on dev chrF++ computed on *detokenised* output against the
    raw reference with all sentences kept (see metrics.py)
  * at the end the best checkpoint is evaluated on the GoURMET test split with
    beam search and the hypotheses are written next to the checkpoint

Example
-------
python train_hybrid.py --data-dir data/hybrid_morf_bpe --save-dir checkpoints/hybrid_morf_bpe \
       --epochs 40 --batch-size 128 --d-model 512 --n-layers 6 --n-heads 8 --d-ff 2048
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

from hybrid_tokenizer import BOS, EOS, PAD, HybridTokenizer
from metrics import score_corpus
from model import Transformer
from nmt_utils import autocast_dtype, translate


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
class PieceDataset(Dataset):
    """Reads the *.bpe piece files written by the preprocessing scripts."""

    def __init__(self, src_file, tgt_file, tokenizer: HybridTokenizer, max_len: int):
        src_lines = Path(src_file).read_text(encoding="utf-8").split("\n")
        tgt_lines = Path(tgt_file).read_text(encoding="utf-8").split("\n")
        if src_lines and src_lines[-1] == "":
            src_lines, tgt_lines = src_lines[:-1], tgt_lines[:-1]
        assert len(src_lines) == len(tgt_lines), "piece files are misaligned"
        self.pairs, dropped = [], 0
        for s, t in zip(src_lines, tgt_lines):
            si = tokenizer.src.pieces_to_ids(s.split())
            ti = tokenizer.tgt.pieces_to_ids(t.split())
            if not si or not ti or len(si) + 2 > max_len or len(ti) + 2 > max_len:
                dropped += 1
                continue
            self.pairs.append(([BOS] + si + [EOS], [BOS] + ti + [EOS]))
        self.dropped = dropped

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        return self.pairs[i]


class BucketBatchSampler(Sampler):
    """Shuffle, then sort within large pools by length to minimise padding."""

    def __init__(self, lengths, batch_size, pool_factor=100, seed=0):
        self.lengths, self.batch_size, self.pool = lengths, batch_size, batch_size * pool_factor
        self.seed, self.epoch = seed, 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        idx = list(range(len(self.lengths)))
        rng.shuffle(idx)
        batches = []
        for p in range(0, len(idx), self.pool):
            pool = sorted(idx[p:p + self.pool], key=lambda i: self.lengths[i])
            batches += [pool[b:b + self.batch_size] for b in range(0, len(pool), self.batch_size)]
        rng.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)


def collate(batch):
    srcs, tgts = zip(*batch)
    S, T = max(map(len, srcs)), max(map(len, tgts))
    src = torch.full((len(batch), S), PAD, dtype=torch.long)
    tgt = torch.full((len(batch), T), PAD, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src[i, : len(s)] = torch.tensor(s)
        tgt[i, : len(t)] = torch.tensor(t)
    return src, tgt


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def lr_lambda(warmup):
    def f(step):
        step = max(step, 1)
        return min(step / warmup, math.sqrt(warmup / step))
    return f


@torch.no_grad()
def dev_loss(model, loader, criterion, device, amp_dtype):
    model.eval()
    tot, n = 0.0, 0
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
            out = model(src, tgt[:, :-1])
        loss = criterion(out.float().reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
        tot += loss.item()
        n += 1
    return tot / max(n, 1)


def read_lines(p):
    lines = Path(p).read_text(encoding="utf-8").split("\n")
    return lines[:-1] if lines and lines[-1] == "" else lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4, help="peak learning rate")
    ap.add_argument("--warmup-steps", type=int, default=4000)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--max-len", type=int, default=128, help="max pieces incl. BOS/EOS")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--select-metric", choices=["chrf++", "bleu"], default="chrf++")
    ap.add_argument("--dev-eval-size", type=int, default=1500,
                    help="dev sentences decoded each epoch (greedy) for model selection")
    ap.add_argument("--test-beam", type=int, default=5)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="continue from save-dir/last.pt")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = autocast_dtype(device)
    data, save = Path(args.data_dir), Path(args.save_dir)
    save.mkdir(parents=True, exist_ok=True)

    tok = HybridTokenizer.load(data)
    if not tok.reversible:
        print("WARNING: this data dir uses the legacy (irreversible) Morfessor-only segmentation; "
              "dev/test scores will be on morph-split text.")
    train_set = PieceDataset(data / "train.en.bpe", data / "train.sw.bpe", tok, args.max_len)
    dev_set = PieceDataset(data / "dev.en.bpe", data / "dev.sw.bpe", tok, args.max_len)
    print(f"train pairs {len(train_set):,} (dropped {train_set.dropped:,} > {args.max_len} pieces) | "
          f"dev pairs {len(dev_set):,}")

    lengths = [max(len(s), len(t)) for s, t in train_set.pairs]
    train_loader = DataLoader(train_set, batch_sampler=BucketBatchSampler(lengths, args.batch_size, seed=args.seed),
                              collate_fn=collate, num_workers=args.num_workers, pin_memory=True)
    dev_loader = DataLoader(dev_set, batch_size=64, shuffle=False, collate_fn=collate)

    dev_src = read_lines(data / "dev.en")[: args.dev_eval_size]
    dev_ref = read_lines(data / "dev.sw")[: args.dev_eval_size]

    model_config = dict(src_vocab_size=tok.src.vocab_size(), tgt_vocab_size=tok.tgt.vocab_size(),
                        d_model=args.d_model, n_heads=args.n_heads, n_encoder_layers=args.n_layers,
                        n_decoder_layers=args.n_layers, d_ff=args.d_ff, dropout=args.dropout,
                        pad_idx=PAD, use_positional_encoding=True, ablate_cross_attention=False)
    model = Transformer(**model_config).to(device)
    print(f"device={device} amp={amp_dtype} params={sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"config={model_config}")

    optim = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda(args.warmup_steps))
    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=args.label_smoothing)

    start_epoch, best, bad, history = 1, -1.0, 0, []
    if args.resume and (save / "last.pt").exists():
        ck = torch.load(save / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optim.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        start_epoch, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad_epochs"], ck["history"]
        print(f"resumed from epoch {ck['epoch']} (best {args.select_metric} {best:.2f})")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0, tot, steps = time.time(), 0.0, 0
        for src, tgt in train_loader:
            src, tgt = src.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
                out = model(src, tgt[:, :-1])
            loss = criterion(out.float().reshape(-1, out.size(-1)), tgt[:, 1:].reshape(-1))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()
            tot += loss.item()
            steps += 1

        vloss = dev_loss(model, dev_loader, criterion, device, amp_dtype)
        hyps = translate(model, tok, dev_src, device, batch_size=128, beam_size=1)
        m = score_corpus(hyps, dev_ref, spbleu=False)
        rec = {"epoch": epoch, "train_loss": round(tot / max(steps, 1), 4), "dev_loss": round(vloss, 4),
               "dev_bleu": m["bleu"], "dev_chrf++": m["chrf++"], "dev_len_ratio": m["len_ratio"],
               "dev_empty": m["empty_hyps"], "lr": optim.param_groups[0]["lr"],
               "minutes": round((time.time() - t0) / 60, 1)}
        history.append(rec)
        score = m[args.select_metric]
        improved = score > best
        print(f"Epoch {epoch:02d} | train {rec['train_loss']:.3f} | dev loss {vloss:.3f} | BLEU {m['bleu']:.2f} "
              f"| chrF++ {m['chrf++']:.2f} | len {m['len_ratio']:.2f} | empty {m['empty_hyps']} "
              f"| {rec['minutes']} min" + (" * best" if improved else ""))
        print(f"   e.g. {hyps[0][:160]!r}")

        if improved:
            best, bad = score, 0
            torch.save({"model_state_dict": model.state_dict(), "model_config": model_config,
                        "epoch": epoch, "dev_metrics": m, "tokenizer": str(data.resolve()),
                        "training_args": vars(args)}, save / "best.pt")
        else:
            bad += 1
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optim.state_dict(),
                    "scheduler_state_dict": sched.state_dict(), "model_config": model_config,
                    "epoch": epoch, "best": best, "bad_epochs": bad, "history": history},
                   save / "last.pt")
        (save / "history.json").write_text(json.dumps(history, indent=2))
        if bad >= args.patience:
            print(f"early stopping: no {args.select_metric} improvement for {bad} epochs")
            break

    # ---------------- final GoURMET test evaluation with beam search ---------------- #
    ck = torch.load(save / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    test_src, test_ref = read_lines(data / "test.en"), read_lines(data / "test.sw")
    hyps = translate(model, tok, test_src, device, batch_size=64, beam_size=args.test_beam, progress=True)
    (save / "gourmet_test.hyp.sw").write_text("\n".join(hyps) + "\n", encoding="utf-8")
    m = score_corpus(hyps, test_ref, srcs=test_src)
    m.update({"best_epoch": ck["epoch"], "beam": args.test_beam})
    (save / "gourmet_test_metrics.json").write_text(json.dumps(m, indent=2))
    print(f"\nGoURMET test (best epoch {ck['epoch']}, beam {args.test_beam}): "
          f"BLEU {m['bleu']} | chrF++ {m['chrf++']} | spBLEU {m.get('spbleu')} | len {m['len_ratio']}")
    print(f"checkpoint: {save / 'best.pt'}")


if __name__ == "__main__":
    main()
