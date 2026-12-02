import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sentencepiece import SentencePieceProcessor

from dataset import TranslationDataset, collate_fn
from evaluate import evaluate_model
from model import Transformer


def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0

    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        optimizer.zero_grad()

        output = model(src, tgt[:, :-1])
        loss = criterion(
            output.reshape(-1, output.size(-1)),
            tgt[:, 1:].reshape(-1),
        )

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def build_model(
    ablation: str,
    src_vocab_size: int,
    tgt_vocab_size: int,
    device: torch.device,
) -> Transformer:
    common = dict(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        d_model=256,
        n_heads=4,
        n_encoder_layers=3,
        n_decoder_layers=3,
        d_ff=1024,
        dropout=0.2,
        pad_idx=0,
        use_positional_encoding=True,
        ablate_cross_attention=False,
    )

    if ablation == "full":
        pass
    elif ablation == "no_pe":
        common["use_positional_encoding"] = False
    elif ablation == "no_cross_attn":
        common["ablate_cross_attention"] = True
    elif ablation == "shallow":
        common["n_encoder_layers"] = 1
        common["n_decoder_layers"] = 1
    elif ablation == "single_head":
        common["n_heads"] = 1
    else:
        raise ValueError(
            f"Unknown --ablation {ablation!r}. "
            "Choose from: full, no_pe, no_cross_attn, shallow, single_head."
        )

    return Transformer(**common).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["full", "no_pe", "no_cross_attn", "shallow", "single_head"],
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model.pt",
        help="Where to save the best dev-BLEU checkpoint for this run.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(Path(args.data_dir) / "metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    src_tokenizer = SentencePieceProcessor()
    src_tokenizer.load(metadata["bpe_en_model"])

    tgt_tokenizer = SentencePieceProcessor()
    tgt_tokenizer.load(metadata["bpe_sw_model"])

    train_set = TranslationDataset(
        Path(args.data_dir) / "train.en.bpe",
        Path(args.data_dir) / "train.sw.bpe",
        src_tokenizer,
        tgt_tokenizer,
        max_len=80,
    )

    dev_set = TranslationDataset(
        Path(args.data_dir) / "dev.en.bpe",
        Path(args.data_dir) / "dev.sw.bpe",
        src_tokenizer,
        tgt_tokenizer,
        max_len=80,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )

    dev_loader = DataLoader(
        dev_set,
        batch_size=32,
        shuffle=False,
        collate_fn=collate_fn,
    )

    src_vocab_size = src_tokenizer.get_piece_size()
    tgt_vocab_size = tgt_tokenizer.get_piece_size()

    model = build_model(
        args.ablation,
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        device=device,
    )

    optimizer = optim.Adam(model.parameters(), lr=3e-4, betas=(0.9, 0.98))
    criterion = nn.CrossEntropyLoss(
        ignore_index=0,
        label_smoothing=0.1,
    )

    best_bleu = -math.inf
    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_record = None

    print(f"Ablation={args.ablation} | device={device} | save_to={ckpt_path.resolve()}")

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, criterion, device)
        metrics, _, _ = evaluate_model(
            model,
            dev_loader,
            device,
            src_tokenizer,
            tgt_tokenizer,
            include_comet=False,
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Loss {loss:.3f} | "
            f"BLEU {metrics['bleu']:.2f} | "
            f"chrF {metrics['chrf']:.2f}"
        )

        if metrics["bleu"] > best_bleu:
            best_bleu = metrics["bleu"]
            torch.save(model.state_dict(), ckpt_path)
            best_record = {
                "epoch": epoch,
                "loss": loss,
                "bleu": float(metrics["bleu"]),
                "chrf": float(metrics["chrf"]),
                "n_samples": int(metrics.get("n_samples", 0)),
            }

    metrics_path = ckpt_path.with_suffix(".metrics.json")
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"ablation": args.ablation, "best": best_record},
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
