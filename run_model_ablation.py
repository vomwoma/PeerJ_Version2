"""
Prepare first N lines of parallel Gourmet data, run preprocessing once,
then train several model variants (architecture ablations only).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def write_first_n_lines(src: Path, tgt: Path, n: int, out_src: Path, out_tgt: Path) -> None:
    with (
        src.open(encoding="utf-8") as f_src,
        tgt.open(encoding="utf-8") as f_tgt,
        out_src.open("w", encoding="utf-8") as o_src,
        out_tgt.open("w", encoding="utf-8") as o_tgt,
    ):
        for i, (ls, lt) in enumerate(zip(f_src, f_tgt)):
            if i >= n:
                break
            o_src.write(ls.rstrip("\n") + "\n")
            o_tgt.write(lt.rstrip("\n") + "\n")


def run(cmd: list[str], cwd: Path) -> None:
    print("RUN:", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(cwd))
    if r.returncode != 0:
        sys.exit(r.returncode)


def main() -> None:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        type=Path,
        default=root / "cleanGoURMETEng.txt",
        help="English parallel file",
    )
    parser.add_argument(
        "--tgt",
        type=Path,
        default=root / "cleanGoURMETSwa.txt",
        help="Swahili parallel file",
    )
    parser.add_argument("--lines", type=int, default=1000)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=root / "ablation_data" / "gourmet_1k_processed",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Reuse existing processed dir (must contain metadata.json)",
    )
    args = parser.parse_args()

    raw_dir = root / "ablation_data" / "gourmet_1k_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    subset_src = raw_dir / "gourmet_1k.en"
    subset_tgt = raw_dir / "gourmet_1k.sw"

    write_first_n_lines(args.src, args.tgt, args.lines,  subset_src, subset_tgt)

    if not args.skip_preprocess:
        args.processed_dir.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable,
                str(root / "preprocess.py"),
                "--src",
                str(subset_src),
                "--tgt",
                str(subset_tgt),
                "--output",
                str(args.processed_dir),
                "--train-split",
                "0.9",
                "--dev-split",
                "0.05",
                "--bpe-vocab-size",
                "8000",
            ],
            cwd=root,
        )

    ablations = [
        "full",
        "no_pe",
        "no_cross_attn",
        "shallow",
        "single_head",
    ]

    results: dict[str, dict] = {}

    for name in ablations:
        ckpt = root / "ablation_runs" / f"best_{name}.pt"
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        run(
            [
                sys.executable,
                str(root / "train.py"),
                "--data-dir",
                str(args.processed_dir),
                "--epochs",
                str(args.epochs),
                "--batch-size",
                str(args.batch_size),
                "--ablation",
                name,
                "--checkpoint",
                str(ckpt),
            ],
            cwd=root,
        )
        metrics_path = ckpt.with_suffix(".metrics.json")
        rec: dict = {"checkpoint": str(ckpt)}
        if metrics_path.is_file():
            rec["metrics_file"] = str(metrics_path)
            with metrics_path.open(encoding="utf-8") as mf:
                rec["metrics"] = json.load(mf)
        results[name] = rec

    out_summary = root / "ablation_runs" / "model_ablation_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "lines_used": args.lines,
                "processed_dir": str(args.processed_dir),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "variants": results,
            },
            f,
            indent=2,
        )
    print(f"Summary written to {out_summary}")


if __name__ == "__main__":
    main()
