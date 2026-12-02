# Hybrid Morfessor + BPE pipeline (English → Swahili)

New files, placed next to the existing `model.py`:

| File | Purpose |
|---|---|
| `hybrid_tokenizer.py` | Runtime hybrid tokenizer: Morfessor segmentation → SentencePiece BPE, reversible via the `⁐` joiner |
| `hybrid_preprocessing.py` | Builds `data/hybrid_morf_bpe` (same split and file layout as the BPE/Morfessor scripts) and diagnoses old Morfessor models (`--inspect-morfessor`) |
| `train_hybrid.py` | Trains the `model.py` Transformer and selects the model on dev chrF++. Saves the real config and evaluates the GoURMET test set with beam search |
| `nmt_utils.py` | Greedy/beam decoding that stops correctly at EOS, checkpoint loading (infers the architecture from the weights), `translate()` |
| `metrics.py` | BLEU, spBLEU, chrF++, COMET (optional), paired bootstrap significance |
| `flores_eval.py` | FLORES dev/devtest loader (FLORES+ on HF, `facebook/flores`, or local files) plus model evaluation |
| `baseline_comparison.py` | Hybrid vs NLLB-200 vs M2M-100 (plus optional extra checkpoints) on the GoURMET test set and FLORES, writing a Markdown/CSV/JSON report |
| `multi_seed_runs.py` | Multiple independent runs: trains every config × seed (resumable), evaluates each run on GoURMET and FLORES, and writes a significance report |
| `significance.py` | Seed-level statistics: mean/sd/t-CI, paired and Welch t, exact permutation tests, Hedges' g, multi-seed bootstrap, Holm correction, seeds needed for 80% power |
| `Hybrid_MorfessorBPE_Transformer.ipynb` | Colab notebook that runs everything end to end |

## How the hybrid segmentation works

Illustrative; the actual splits depend on the trained Morfessor model.

```
raw      : Walikuwa wanakuja kwa kasi.
Morfessor: Wali ⁐kuwa wana ⁐kuja kwa kasi.      (frequent/short words are never split)
BPE      : ▁Wali ▁⁐kuwa ▁wana ▁⁐ku ja ▁kwa ▁kasi .
decode   : Walikuwa wanakuja kwa kasi.          (joiner and spaces around it removed)
```

SentencePiece never merges across whitespace, so every BPE piece stays inside one morpheme. Morfessor supplies linguistically motivated boundaries. BPE keeps the vocabulary bounded and handles rare or unseen morphs. Because the output is plain text, it is scored against the same raw references as NLLB-200 and M2M-100.

Main settings: `--morph-langs` (default: Swahili only), `--protect-top-k` (1000), `--min-len` (4), `--dampening` (log), `--corpusweight` (1.0, higher gives fewer splits), and `--tgt-vocab-size` (16000).

## Problems found in the existing pipeline

1. **`evaluate.py` drops sentences whose output is empty**, so BLEU is computed on a subset that excludes the hardest items. This is the most likely reason the logs show BLEU above chrF (BPE: BLEU 69.4 / chrF 12.6 at epoch 2, with loss still 8.2). The new `metrics.py` scores every sentence and reports `empty_hyps`.
2. **`model.generate()` keeps decoding finished rows, and `evaluate.py` keeps tokens after EOS.** `nmt_utils.py` stops each sentence at its own EOS.
3. **Morfessor-only scores are computed on morph-split text.** Word boundaries are lost, so those scores can't be compared with BPE-only or NLLB.
4. **Likely: the Morfessor-only model barely segments anything.** It was trained on `tuple(word)` but segmented with `str`, so the lexicon lookups probably miss. Verify with `python hybrid_preprocessing.py --inspect-morfessor <pkl> --inspect-text <dev.sw>`.
5. The Morfessor notebook preprocessed into `data/morfessor_fixed_only` but trained on `data/morfessor_only`.
6. `train-parent-model.py` saves `model_config` = 512/16 heads/9 layers but trains 256/4/3. `nmt_utils.load_model` infers the real shapes from the weights.

The earlier BPE-only and Morfessor-only numbers should therefore be regenerated before claiming the hybrid helps. The notebook includes a BPE-only control trained and scored by the same `train_hybrid.py`.

## Clean English–Swahili corpus (`build_clean_corpus.py`)

The GoURMET dev/test region is largely not parallel: NLLB-200 gets 3.2 BLEU on it vs 32.0 on FLORES. Train and evaluate on verified data instead:

| Source | Use | Size | Why it's trustworthy | Licence |
|---|---|---|---|---|
| MAFAND-MT en-swa (official files from github.com/masakhane-io/lafand-mt; the HF `masakhane/mafand` script no longer loads) | train / **dev / test** | 30,782 / 1,791 / 1,835 | news; dev/test aligned and manually verified by Swahili speakers | GitHub repo GPL-3.0; HF card CC-BY-4.0 |
| SALT `Sunbird/salt` text-all | train | 25k | sentences deliberately translated into Swahili (KenCorpus, Maseno) | CC BY-SA 4.0 (gated) |
| GoURMET (yours) | train | the subset that passes LaBSE | kept only if LaBSE similarity ≥ calibrated threshold | — |
| NTREX-128 | extra test | 1,997 | human-translated WMT19 news test | CC BY-SA 4.0 |
| TICO-19 (official release, github.com/tico-19) | extra test | 2,100 (dev 971 also excluded from training) | professionally translated COVID-19 benchmark | CC0 |
| FLORES+ | extra test | 1,012 | professional translation | CC BY-SA 4.0 |

Not used: **JW300** (its publisher prohibits text and data mining, and Masakhane withdrew it), and raw **CCAligned / WikiMatrix / NLLB-mined** bitext (web-mined, the same failure mode as GoURMET). Optional: `--opus Tanzil Tatoeba` (verse- or sentence-aligned, but narrow domains).

The builder applies rule filters, exact de-duplication, removal of any pair that appears in an evaluation set (`--flores-decontaminate` adds FLORES), and LaBSE similarity filtering. The threshold is calibrated on MAFAND dev against shuffled pairs. Check `corpus_report.json` and `audit_gourmet.tsv` before training.

Then preprocess with explicit splits (`--dev-src/--test-src`). Use `--morph-langs tgt` for the hybrid and `--morph-langs none` for the BPE-only control, and evaluate with `--test-name MAFAND-test --extra-test NTREX ...`.

## Significance across multiple runs

```bash
python multi_seed_runs.py train --runs-dir runs/multiseed \
    --config hybrid data/hybrid_morf_bpe --config bpe_only data/bpe_fixed_only \
    --seeds 1 2 3 4 5 --train-args "--epochs 40 --batch-size 128 ... --test-beam 5" --max-runs 3
python multi_seed_runs.py evaluate --runs-dir runs/multiseed --baselines nllb-600M m2m-418M
python multi_seed_runs.py analyze  --runs-dir runs/multiseed
```

- **What varies between runs:** the training seed (initialisation, dropout, batch order). Data split, Morfessor and BPE models stay fixed, so every run sees identical test sets.
- **Seed-level test:** a paired t-test over matched seeds (Welch's t if the seed sets differ). NLLB/M2M are deterministic, so the reference system's seeds are tested against their single score.
- **Test-set level:** a multi-seed paired bootstrap over sentences. Each resample is scored with every seed and the scores are averaged per system (Clark et al., 2011).
- **Decision rule:** a result is "significant" only if the Holm-adjusted seed-level p < 0.05 *and* the bootstrap 95% CI excludes 0.
- **Power:** in simulation, 5 seeds detect a 1-BLEU gain about 83% of the time but a 0.5-BLEU gain only about 33%. The report estimates the seeds needed from the observed variance. Add seeds later with `--seeds 6 7 8`; the training settings are locked in `plan.json`.

## Reading the comparison

- NLLB-200 and M2M-100 are pretrained multilingual models; the hybrid model sees about 140k GoURMET pairs. Expect NLLB to lead on FLORES. The more interesting questions are how close the hybrid gets on in-domain GoURMET, and whether it beats BPE-only.
- GoURMET is public, so NLLB/M2M training data may overlap the GoURMET test set.
- Compare spBLEU with published NLLB numbers, and use BLEU/chrF++ for within-table comparisons.

## Transfer learning + morphology-aware vocabulary + RL (NLLB-200 / AfriNLLB)

Notebook: `NLLB_Morph_RL_Experiments.ipynb` (Colab L4). Code: `nllb_experiments.py` (orchestrator and statistics), `nllb_train.py` (SFT / MRT / translate), and `nllb_morph_vocab.py` (vocabulary extension).

| System (per base model) | Description |
|---|---|
| off-the-shelf | `facebook/nllb-200-distilled-600M`, `AfriNLP/AfriNLLB-12enc-8dec-iterative-548m-ft` |
| FT-BPE | fine-tuned, Swahili targets in NLLB's own SentencePiece subwords |
| FT-Morph | fine-tuned with Morfessor morphs added to the vocabulary (embeddings initialised from subword means) |
| +RL | minimum risk training: K=4 samples + greedy, sentence chrF++ reward, MLE anchor 0.2 |

- **Test sets:** GoURMET test (raw = the original split; filtered = its LaBSE-aligned subset) and FLORES+ devtest; optionally MAFAND, NTREX and TICO-19.
- **Metrics:** sacreBLEU, NLTK BLEU, chrF++, METEOR (exact match), spBLEU.
- **Statistics:** mean, SD and 95% t-CI over seeds. Paired t-tests over matched seeds, a one-sample t-test against each deterministic off-the-shelf score, a multi-seed paired bootstrap over sentences, and Holm correction.
- **Leakage:** `build_clean_corpus.py` holds out GoURMET's original test region (`--gourmet-holdout`, on by default), so it is never trained on.

### v3: RL ablation, morph-token adoption, self-interpreting report
**Morph-token adoption.** In v2 the model never generated the added tokens (0% vs 5% in the references). v3 changes five things:
- **Initialisation:** new embedding rows are norm-matched (`--morph-init mean-norm`), so their logits start out competitive with the subwords they replace.
- **Warm-up:** 300–500 updates at lr 1e-3, training the new input rows and, if the head is untied, the new output rows.
- **Loss weight:** target positions holding a new token get `--new-token-weight 2.0`.
- **Model selection:** only trained checkpoints are eligible (`--no-select-init`), so FT-* is always a fine-tuned model.
- **Adoption logging:** the generated/reference new-token share plus teacher-forced top-1 accuracy on new tokens.

**RL methods** (`rl_methods.py`, `nllb_train.py rl --method SPEC`):

| Methods | Family |
|---|---|
| `mrt` | minimum risk training |
| `scst`, `rloo` | REINFORCE with a baseline |
| `grpo`, `drgrpo`, `dapo` | group-relative policy gradient |
| `dpo` (online), `cpo` | preference optimisation |
| `mbr`, `raft` | self-distillation on MBR / best-of-K samples |

- **Options:** a spec takes `key=value` options, e.g. `grpo:kl=0`, `dpo:beta=0.2`, `grpo:reward=0.5*chrf+0.5*labse`.
- **Rewards** (`rewards.py`): `chrf`, `bleu`, `labse` (reference-free), and `comet`/`kiwi` (optional, need `unbabel-comet`).
- **Memory:** frozen shared embeddings; the gradient is computed one source at a time in chunks of `--seq-chunk` sequences; an out-of-memory source is skipped and counted.

**Orchestration** (`nllb_experiments.py`):
- **RL grid:** `--rl-grid` (JSON) chooses which methods run on which `base:variant`, and `--primary-rl` sets the method used in the main comparisons. The other methods form the ablation family (each vs FT, and each vs MRT).
- **Resuming:** `--max-hours` stops a session cleanly. Methods can be added to an existing plan; keep SFT checkpoints with `--no-prune` when you do.

**Report** (`analysis/report.md`):
- **Interpretation:** a written answer per question, with the per-cell verdict and validity warnings (identical outputs, unused morph tokens, FT below its start).
- **RL ablation table:** methods ranked by ΔsacreBLEU vs SFT.
- **Runs completed:** the seeds that actually finished.
- **Diagnostics:** separate SFT and RL tables.
- **Plots:** `plot_ablation_*.png`.

**Statistics:**
- **Single run per system:** the two-sided paired bootstrap is the test, labelled "test-set level only".
- **Identical per-seed differences:** these no longer give a spurious p = 0.
- **Bootstrap verdict:** "not significant across seeds (bootstrap CI excludes 0)" separates an underpowered seed test from no effect.

Notebook modes:
- `QUICK`: 1 seed, GRPO. Check morph adoption first.
- `ABLATION`: NLLB-600M, 3 seeds, all methods plus a reward ablation.
- `FULL`: both bases, 3 seeds, the chosen method plus MRT.

### GA vs RL (`ga_optimize.py`, notebook mode `GA_VS_RL`)
The GA is the gradient-free counterpart of the RL stage. It runs on the same SFT checkpoint per seed, for both base models, with the same test sets, metrics and statistics.

**Genomes:**
- **`ga-tv`:** layer-wise scales α_l of the fine-tuning delta, θ = θ_base + α_l(θ_SFT − θ_base). About 26 genes; α = 1 reproduces the SFT model.
- **`ga-ln`:** offsets to all LayerNorm gains and biases, about 10⁵ genes.

**Algorithm:**
- **Population:** tournament selection, elitism, crossover (BLX-α blend or block-uniform), and Gaussian mutation with a decaying scale.
- **Fitness:** corpus-level 0.5·BLEU + 0.5·chrF++ of greedy output, measured on a new mini-batch every generation.
- **Final model:** the hall-of-fame genome scoring best on a separate selection slice.

**Kept separate from RL:**
- the GA uses no gradients and no training data;
- its fitness and selection slices are `dev[max(500, N):]`, never RL's `dev[0:N]`;
- it uses its own random-number stream;
- neither stage reads the other's outputs.

**Outputs:**
- results are written to `<unit>/ga/<method>/`;
- comparison family `ga-vs-rl` covers each GA against FT and against the primary RL method;
- the report has a "GA vs RL, side by side" section, and the same data is in `analysis/ga_vs_rl.csv`.

### Round-trip RL pilot (`rtgrpo`, notebook mode `RT_PILOT`)
- **Method:** GRPO with reward 0.5·round-trip + 0.25·LaBSE + 0.25·chrF++, a KL penalty to the SFT model, and dynamic sampling.
  - **Round-trip term (`rt`):** the hypothesis is translated back to English by a frozen off-the-shelf NLLB-600M, then scored with chrF++ against the source.
  - **Monolingual sources:** half of every batch is English with no reference (`--mono-src`, built from decontaminated English Wikipedia). These sentences get only the reference-free terms.
  - **Copy guard:** the reward is zeroed for outputs that stay in English.
- **Design:** AfriNLLB-548M, BPE only (`--variants bpe`), 5 matched seeds, and data subsets (10k SFT pairs, 5k RL pairs plus 20k monolingual sentences).
- **Test sets:** GoURMET-filtered, FLORES devtest, MAFAND test and NTREX, plus their concatenation (`POOLED`).
- **Pre-registered primary analysis:** RT-GRPO vs SFT and GRPO vs SFT, on chrF++ on POOLED.
  - **Correction:** Holm over just these two comparisons.
  - **Equivalence:** TOST with a ±0.5 margin.
  - **Secondary:** RT-GRPO vs GRPO, in the ablation family.
- **Analysis options:** `--pool/--no-pool`, `--primary-metric`, `--primary-test` and `--equivalence-margin`.

### CoGrad multi-task fine-tuning (`cograd.py`, notebook `AfriNLLB_CoGrad_POC.ipynb`)
Based on Yang et al. 2023 (Alibaba, arXiv:2303.05847).

**Tasks.** Fine-tuning becomes multi-task learning over three tasks that share the whole model:
- `mt`: English→Swahili (the target task);
- `rev`: Swahili→English;
- `dae`: noised Swahili → clean Swahili, tokenised like the mt targets.

**Update rule** (shown in Unicode only for readability):
- Each task's gradient on the transformer body is replaced by ĝᵢ = gᵢ − γ Σⱼ λᵢ gᵢ⊙gᵢ⊙gⱼ (Eq. 10–11).
- The update uses Σ wᵢ ĝᵢ. Embeddings get the plain weighted sum.
- λᵢ = 1/mean(gᵢ²) per tensor; the paper's λ = 1 makes the correction ~1e-7 of the gradient.
- γ = 0 is the plain multi-task control.

**Variants.** `bpe-cg` and `morph-cg` are variants of the experiment runner; `--cograd-args` holds the task, weight and γ settings.

**Comparisons:**
- "CoGrad effect (BPE/Morph)": the `-cg` variant vs plain fine-tuning, with and without RL;
- morphology-aware vocabulary within the CoGrad variants;
- the usual RL and fine-tuning effects.

**Target check.** `--target-gain 5` adds a table: is the whole 95% CI of the gain over off-the-shelf above +5 for sacreBLEU, chrF++ and METEOR?

**Other runner changes.**
- `nllb_train.py sft`: new `--max-updates`, `--cograd-tasks`, `--cograd-weights`, `--cograd-gamma`, `--cograd-norm` and `--aux-pairs`. Training logs report each task's loss and the gradient cosine between mt and each auxiliary task.
- POC notebook: about 15 minutes per seed on an L4. It runs FT-BPE, FT-BPE-CoGrad (±RT-GRPO) and FT-Morph-CoGrad (±RT-GRPO) for 3 seeds on data subsets. Set `POC = False` for the full four-variant, 5-seed ablation.

### Back-translation run (`bt_experiment.py`, notebook `AfriNLLB_BackTranslation.ipynb`)
One system, no ablation: AfriNLLB fine-tuned English→Swahili on real GoURMET pairs plus back-translated pairs, compared with off-the-shelf AfriNLLB.

**Data.** GoURMET is split 90/5/5 by position, and every pair gets a LaBSE score (aligned at ≥ 0.69).
- **Real parallel pairs:** aligned training-region pairs.
- **Validation:** aligned validation-region pairs.
- **Monolingual Swahili:** the Swahili side of *misaligned* training-region pairs.
- **Decontamination:** FLORES sentences and the held-out regions are excluded from training.

**Back-translation.**
- AfriNLLB translates the monolingual Swahili to English (`--reverse-model` to change the model). Its Swahili→English quality on validation is reported first.
- Synthetic pairs are kept if LaBSE ≥ 0.69.
- The training mix has at most `--bt-ratio` synthetic pairs per real pair.

**Evaluation.**
- **Test sets:** FLORES-200 devtest (primary), FLORES-200 dev, and GoURMET test (aligned).
- **Scores:** BLEU, chrF++ and METEOR for both systems, with the paired-bootstrap Δ, 95% CI and two-sided p.
- **Outputs:** `report.md`, `results.json` and `scores.csv` in the work folder.

**Stages:** `prepare`, `backtranslate` (resumable in chunks), `train`, `evaluate`, `report`.

### Back-translation ablation: preprocessing × RL (`AfriNLLB_BT_Ablation_Small.ipynb`, `AfriNLLB_BT_Ablation_Full.ipynb`)
AfriNLLB fine-tuned on real + back-translated GoURMET data, 5 seeds.

**Systems:**
- `FT-BPE`: BPE only.
- `FT-MorfOnly`: Morfessor only (variant `morphonly`).
- `FT-Morph`: Morfessor + BPE.
- `FT-Morph+CPO`: Morfessor + BPE with RL. CPO ranked best in the earlier RL ablation.

**Morfessor-only vocabulary** (`nllb_morph_vocab.py`, mode `only`):
- no protected words;
- one token per morph, and an unsplit word is one token;
- a token is added for every morph or word seen at least twice (up to 60k new rows);
- NLLB pieces are used only as a fallback;
- `vocab_stats.json` reports `words_all_morph_tokens_pct`;
- assets are stored per runs folder under `assets_only/`.

**Data:** `bt_experiment.py export` writes the training folder (real + back-translated pairs, validation, aligned GoURMET test) for `nllb_experiments.py`.

**Sizes:**
- Small: 10k real + 10k back-translated pairs.
- Full: all aligned pairs + all kept back-translations.

**Analysis:**
- `--primary-questions` selects the pre-registered comparisons.
- The comparisons are each system vs off-the-shelf, the three vocabulary contrasts, and RL vs no RL.
- They are tested on chrF++ on GoURMET test (`--no-pool --primary-test GoURMET-test-filtered`).
- The Full notebook ends with a table showing which Small-run verdicts are reproduced.
