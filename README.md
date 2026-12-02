# AfriNLLB English→Swahili Back-Translation Ablation

This repository contains the runnable pipeline used by [`AfriNLLB_BT_Ablation_Small.ipynb`](AfriNLLB_BT_Ablation_Small.ipynb) and [`AfriNLLB_BT_Ablation_Full.ipynb`](AfriNLLB_BT_Ablation_Full.ipynb). The notebooks compare AfriNLLB-548M systems trained on GoURMET English–Swahili pairs plus filtered back-translated data.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18518238.svg)](https://doi.org/10.5281/zenodo.18518238)

## Experiment overview

The notebooks run the same five-seed ablation at two data scales:

| System | Target tokenization / training |
|---|---|
| Off-the-shelf | AfriNLLB-548M, unchanged reference model |
| `FT-BPE` | Supervised fine-tuning with AfriNLLB's SentencePiece vocabulary |
| `FT-MorfOnly` | Supervised fine-tuning with a Morfessor-only target vocabulary |
| `FT-Morph` | Supervised fine-tuning with the hybrid Morfessor+BPE vocabulary |
| `FT-Morph+CPO` | `FT-Morph` followed by contrastive preference optimisation (CPO) |

Both experiments evaluate on aligned GoURMET test data and FLORES-200 devtest. The small run samples 10,000 real pairs and up to 10,000 Swahili sentences for back-translation. The full run uses all aligned GoURMET training pairs and the available monolingual Swahili pool. Each notebook uses seeds 1–5. Runs are resumable: completed work is cached under `runs/` and skipped on subsequent invocations.

## Pipeline scripts used by the notebooks

Only the scripts invoked or required by the two ablation notebooks are listed here:

- `bt_experiment.py` — prepares the GoURMET splits and monolingual pool, back-translates Swahili, filters synthetic pairs, and exports the experiment training directory.
- `nllb_experiments.py` — plans and prepares the multi-seed ablation, runs the off-the-shelf and trained systems, and writes the analysis.
- `nllb_train.py` — supervised fine-tuning, CPO training, and translation commands called by the experiment runner.
- `nllb_morph_vocab.py`, `hybrid_tokenizer.py` — Morfessor/hybrid target-vocabulary construction and encoding.
- `rl_methods.py`, `rewards.py` — CPO method and reward implementation.
- `metrics.py`, `significance.py` — corpus metrics, bootstrap tests, seed-level tests, and multiple-comparison correction.
- `flores_eval.py` — FLORES+ data loading used by the pipeline.
- `cograd.py`, `ga_optimize.py` — helper modules required by the experiment runner; the notebooks use CPO rather than CoGrad or a genetic-algorithm method.

## GPU setup

The notebooks were run on an NVIDIA L4; an A100-class GPU is also suitable. Use a CUDA-enabled PyTorch build compatible with the host's NVIDIA driver. A GPU is strongly recommended: the full five-seed run is a long-running experiment, while the small run is substantially faster.

### 1. Clone the experiment branch and create an environment

```bash
git clone --branch BackTranslation-AfriNLLB-Baseline --single-branch \
  https://github.com/vomwoma/PeerJ_Version2.git
cd PeerJ_Version2

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the Python packages used by the notebook pipeline:

```bash
python -m pip install "transformers>=4.44" sentencepiece sacrebleu nltk \
  sentence-transformers datasets accelerate scipy morfessor
```

Confirm that PyTorch can see the GPU:

```bash
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available(), "CUDA GPU not available"; print(torch.cuda.get_device_name(0), "| bf16:", torch.cuda.is_bf16_supported())'
```

The first run downloads AfriNLLB, LaBSE, and FLORES/model assets; allow several GB of free disk space, plus room for run checkpoints and cached data. Keep `runs/` on persistent storage if work must survive a machine or session restart.

### 2. Supply GoURMET data and Hugging Face access

The scripts expect line-aligned English and Swahili GoURMET files. The repository includes `cleanGoURMETEng.txt` and `cleanGoURMETSwa.txt`; if using other copies, set the paths below to those files. Do not commit access tokens or private data.

FLORES+ access is gated. Accept the dataset terms at [openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus), then authenticate. For a server, set a token in the environment rather than putting it in a command or notebook:

```bash
export HF_TOKEN="<your Hugging Face token>"
export GOURMET_EN="$PWD/cleanGoURMETEng.txt"
export GOURMET_SW="$PWD/cleanGoURMETSwa.txt"
```

If interactive login is preferred, run `huggingface-cli login` and follow the prompt.

### 3. Build the back-translation training data

Choose **one** dataset scale. Preparation, back-translation, and export are separate resumable stages.

**Small-subset run:**

```bash
export BT_WORK="runs/afrinllb_bt_quick"
BT_ARGS=(--work-dir "$BT_WORK" --gourmet-en "$GOURMET_EN" --gourmet-sw "$GOURMET_SW"
  --base afrinllb-548M --max-real 10000 --bt-sentences 10000 --bt-ratio 1.0 --seed 1)

python bt_experiment.py prepare "${BT_ARGS[@]}"
python bt_experiment.py backtranslate "${BT_ARGS[@]}"
python bt_experiment.py export "${BT_ARGS[@]}"
```

**Full-dataset run:**

```bash
export BT_WORK="runs/afrinllb_bt"
BT_ARGS=(--work-dir "$BT_WORK" --gourmet-en "$GOURMET_EN" --gourmet-sw "$GOURMET_SW"
  --base afrinllb-548M --max-real 0 --bt-sentences 40000 --bt-ratio 1.0 --seed 1)

python bt_experiment.py prepare "${BT_ARGS[@]}"
python bt_experiment.py backtranslate "${BT_ARGS[@]}"
python bt_experiment.py export "${BT_ARGS[@]}"
```

The exported training directory is `$BT_WORK/ablation_train_dir`. Check `export_report.json` there for the number of real, synthetic, validation, and GoURMET test pairs exported.

### 4. Plan and prepare the ablation

Use the run directory and training directory matching the selected data scale. These settings reproduce the notebook design: one AfriNLLB base, three SFT variants, five seeds, and CPO on the hybrid `morph` variant.

```bash
# Small-subset configuration:
export RUNS="runs/bt_ablation_small"
export TRAIN_DIR="runs/afrinllb_bt_quick/ablation_train_dir"
SFT_ARGS="--epochs 1 --lr 2e-5 --eval-every 100 --patience 5 --dev-size 500 --morph-warmup-updates 300 --morph-warmup-lr 1e-3"
RL_ARGS="--updates 150 --eval-every 25 --rl-pairs 5000 --dev-size 400"

# For the full-data notebook, instead set:
# export RUNS="runs/bt_ablation_full"
# export TRAIN_DIR="runs/afrinllb_bt/ablation_train_dir"
# SFT_ARGS="--epochs 1 --lr 2e-5 --eval-every 250 --patience 6 --dev-size 500 --morph-warmup-updates 500 --morph-warmup-lr 1e-3"
# RL_ARGS="--updates 300 --eval-every 50 --rl-pairs 20000 --dev-size 400"

python nllb_experiments.py plan \
  --runs-dir "$RUNS" --train-dir "$TRAIN_DIR" \
  --bases afrinllb-548M --variants bpe morphonly morph \
  --seeds 1 2 3 4 5 \
  --tests GoURMET-test-filtered FLORES-devtest --max-test-sentences 1100 \
  --sft-args="$SFT_ARGS" --rl-args="$RL_ARGS" \
  --rl-grid '{"afrinllb-548M:morph": ["cpo"]}' --primary-rl cpo

python nllb_experiments.py prepare --runs-dir "$RUNS"
```

Preparing the run writes the test files and Morfessor vocabulary assets.

### 5. Smoke-test, run, and analyze

Before committing to the five-seed experiment, use the small notebook's smoke-test pattern to verify the hybrid/morph pipeline, CPO, and decoding on a tiny sample:

```bash
SMOKE="runs/smoke_bt"
ASSETS_DIR=$(python -c 'import json,sys; p=json.load(open(sys.argv[1])); print(p["assets_only"]["afrinllb-548M"])' "$RUNS/plan.json")

python nllb_train.py sft --base afrinllb-548M --variant morph \
  --assets-dir "$ASSETS_DIR" --train-dir "$TRAIN_DIR" --out "$SMOKE/sft" \
  --max-train-pairs 256 --epochs 1 --eval-every 4 --dev-size 16 --warmup 2 \
  --morph-warmup-updates 4 --min-updates-frac 0
python nllb_train.py rl --init "$SMOKE/sft/best" --train-dir "$TRAIN_DIR" \
  --out "$SMOKE/rl" --method cpo --updates 2 --eval-every 2 --dev-size 8 \
  --rl-pairs 32 --batch-sources 2 --grad-accum 1 --min-updates-frac 0
head -3 "$RUNS/tests/FLORES-devtest.en" > "$SMOKE/in.en"
python nllb_train.py translate --system "$SMOKE/rl/best" \
  --inputs "$SMOKE/in.en" --outputs "$SMOKE/out.sw"
paste -d '\n' "$SMOKE/in.en" "$SMOKE/out.sw"
```

Run the ablation stages. `--max-hours` is an optional per-session limit; re-run the `run` stage to continue unfinished work because completed runs are detected and skipped.

```bash
python nllb_experiments.py offshelf --runs-dir "$RUNS"
python nllb_experiments.py run --runs-dir "$RUNS" --max-hours 10
# Repeat as needed until the planned runs are complete.
python nllb_experiments.py analyze --runs-dir "$RUNS"
```

The reports and detailed results are written under `$RUNS/analysis/` (including `report.md`, `results.json`, `summary.csv`, and comparison CSVs). Training logs, translations, and checkpoints are stored under `$RUNS/`.

## Notebooks

- [`AfriNLLB_BT_Ablation_Small.ipynb`](AfriNLLB_BT_Ablation_Small.ipynb) — five-seed ablation on the small data subset.
- [`AfriNLLB_BT_Ablation_Full.ipynb`](AfriNLLB_BT_Ablation_Full.ipynb) — five-seed confirmation ablation using the full available data.

The notebooks contain the full configuration, progress checks, and statistical interpretation. GPU availability, disk capacity, package/model versions, and gated dataset access can affect whether results reproduce exactly.

## DOI

Vincent Omwoma, ClearDrop Consultants. (2026). *Morfessor-Backed Language Translation*. Zenodo. [https://doi.org/10.5281/zenodo.18518238](https://doi.org/10.5281/zenodo.18518238)
