"""
FLORES Benchmark Evaluation (CSV-based, Hugging Face)
English → Swahili

CSV format:
    column 0: Swahili (reference)
    column 1: English (source)
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sacrebleu.metrics import BLEU, CHRF

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------
class FloresCSVDataset(Dataset):
    def __init__(self, csv_path, skip_header=False):
        self.sources = []
        self.references = []

        with open(csv_path, encoding="utf-8") as f:
            reader = csv.reader(f)
            if skip_header:
                next(reader)

            for row in reader:
                if len(row) < 2:
                    continue
                sw, en = row[0].strip(), row[1].strip()
                if sw and en:
                    self.sources.append(en)
                    self.references.append(sw)

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, idx):
        return self.sources[idx], self.references[idx]


def collate_fn(batch):
    sources, refs = zip(*batch)
    return list(sources), list(refs)


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
@torch.no_grad()
def evaluate_flores(
    model,
    tokenizer,
    dataloader,
    device,
    max_gen_len=128,
    num_beams=5,
):
    model.eval()

    hypotheses = []
    references = []

    for sources, refs in tqdm(dataloader, desc="Evaluating FLORES CSV"):
        inputs = tokenizer(
            sources,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_gen_len,
        ).to(device)

        generated = model.generate(
            **inputs,
            max_length=max_gen_len,
            num_beams=num_beams,
            early_stopping=True,
        )

        decoded = tokenizer.batch_decode(
            generated,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        hypotheses.extend(decoded)
        references.extend([[r] for r in refs])

    bleu = BLEU()
    chrf = CHRF()

    return {
        "bleu": bleu.corpus_score(hypotheses, references).score,
        "chrf": chrf.corpus_score(hypotheses, references).score,
        "n_samples": len(hypotheses),
    }


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser("FLORES CSV Evaluation (Hugging Face)")
    parser.add_argument("--csv", required=True, help="FLORES CSV file")
    parser.add_argument("--model-path", required=True, help="HF checkpoint directory")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--num-beams", type=int, default=5)
    parser.add_argument("--skip-header", action="store_true")
    parser.add_argument("--device", default="cuda")

    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Dataset
    dataset = FloresCSVDataset(args.csv, skip_header=args.skip_header)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # Hugging Face model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    #model = AutoModelForSeq2SeqLM.from_pretrained(args.model_path).to(device)
    model = AutoModelForSeq2SeqLM.from_pretrained(
    args.model_path,
    use_safetensors=True
    ).to(device)
    metrics = evaluate_flores(
        model=model,
        tokenizer=tokenizer,
        dataloader=loader,
        device=device,
        max_gen_len=args.max_len,
        num_beams=args.num_beams,
    )

    print("\n" + "=" * 60)
    print("FLORES CSV Benchmark (English → Swahili)")
    print("=" * 60)
    print(f"BLEU : {metrics['bleu']:.2f}")
    print(f"chrF : {metrics['chrf']:.2f}")
    print(f"Samples: {metrics['n_samples']}")
    print("=" * 60)


if __name__ == "__main__":
    main()
