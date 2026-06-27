# English ==> Swahili NMT (DL Pipeline)

This folder contains a lightweight Transformer-based neural machine translation pipeline with preprocessing, training, and evaluation utilities. The workflow targets English→Swahili translation with subword tokenization and optional morphological segmentation.

## What this codebase does
- Preprocesses parallel text with train/dev/test splits, optional Morfessor segmentation, and SentencePiece BPE.
- Trains a compact Transformer encoder–decoder for small-data NMT.
- Evaluates with BLEU/chrF/COMET and provides a FLORES CSV evaluation path using Hugging Face models.
- Includes utilities for OOV analysis and an exploratory notebook.

## Hyperparameter selection (grid-search validation)
Model parameters used in the scripts are assumed to be selected via grid-search validation on the dev split. The training/evaluation entry points expect you to run grid-search externally, pick the best configuration (e.g., by BLEU/chrF/COMET), and then pass those fixed parameters to the scripts here.

## Repository layout
- `preprocess.py`: End-to-end preprocessing (split, Morfessor, BPE, metadata).
- `dataset.py`: Dataset and padding collate for tokenized sentence pairs.
- `model.py`: Lightweight Transformer encoder–decoder.
- `train.py`: Training loop, dev-set evaluation, and checkpointing.
- `evaluate.py`: BLEU/chrF/COMET evaluation for the local Transformer.
- `evaluate_orig.py`: Alternate evaluation including METEOR.
- `evaluate_flores_csv.py`: FLORES CSV benchmark evaluation using Hugging Face models.
- `oov_utils.py`: OOV ratio computation utilities.
- `English__SwahiliTranslation.ipynb`: Exploratory experimentation notebook.

## GitHub setup (local or server)
The notebook `English__SwahiliTranslation.ipynb` shows a full Colab run (pip installs, Google Drive paths, and end-to-end commands). For GitHub deployment, replace Colab paths like `/content/drive/MyDrive/ReinforcementLearning_Approach` with local paths in your clone and run the same steps from a terminal.

### 0) Clone the repository
```bash
git clone git@github.com:cleardroptech/MorfessorLanguageTranslation.git
cd MorfessorLanguageTranslation
```

### 1) Create a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
```

### 2) Install dependencies
```bash
pip install torch transformers sacrebleu morfessor sentencepiece numpy pandas tqdm tensorboard datasets accelerate
pip install -U transformers safetensors evaluate
pip install unbabel-comet nltk
```

## Quickstart
### 1) Preprocess data
```bash
python preprocess.py \
  --src /path/to/train.en \
  --tgt /path/to/train.sw \
  --output /path/to/processed \
  --train-split 0.9 \
  --dev-split 0.05 \
  --bpe-vocab-size 16000
```
Outputs tokenized files plus `metadata.json` in the output directory.

### 2) Train the Transformer
```bash
python train.py \
  --data-dir /path/to/processed \
  --epochs 30 \
  --batch-size 64
```
The best dev BLEU checkpoint is saved as `best_model.pt`.

### 3) Evaluate
```bash
python evaluate.py \
  --data-dir /path/to/processed \
  --model-path /path/to/best_model.pt \
  --split test
```

### 4) FLORES CSV evaluation (HF models)
```bash
python evaluate_flores_csv.py \
  --csv /path/to/flores.csv \
  --model-path /path/to/hf_checkpoint \
  --batch-size 16
```

## Colab reference
The notebook `English__SwahiliTranslation.ipynb` demonstrates:
- Installing dependencies with pip.
- Switching into a Google Drive workspace.
- Running preprocessing, training, and evaluation.
- Loading FLORES CSV data and computing metrics.

For GitHub usage, run the same commands from the repo root and point `--src`, `--tgt`, and `--data-dir` to local paths.

## Dependencies
Core dependencies implied by the scripts:
- Python 3.9+
- PyTorch
- sentencepiece
- sacrebleu
- morfessor
- comet (for COMET scoring)
- transformers (for FLORES HF evaluation)

## Additional references
- MIT License: `https://opensource.org/licenses/MIT`
- PyTorch docs: `https://pytorch.org/docs/`
- SentencePiece docs: `https://github.com/google/sentencepiece`
- SacreBLEU docs: `https://github.com/mjpost/sacrebleu`
- COMET: `https://github.com/Unbabel/COMET`
- Hugging Face Transformers: `https://github.com/huggingface/transformers`

## Notes
- The preprocessing pipeline writes `metadata.json` and BPE models to the output directory; training/evaluation scripts load from this metadata.
- Default model sizes in `model.py` are intentionally small; use grid-search on the dev set to justify any change and to select the final configuration.

## Credits
Research and Development team at Clear Drop Consultants.

## DOI Information
ClearDrop Consultants. (2026). Morfessor-Backed Language Translation. Zenodo. https://doi.org/10.5281/zenodo.18518238
