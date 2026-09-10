# RuIntent-3k — Two-Stage Hybrid Intent Router

CNN-BiLSTM + LLM-fallback two-stage intent router for Russian dialogue agents,
evaluated on RuIntent-3k and a banking domain (RuBanking-400), with OOS
detection, calibration, conformal prediction, and cross-domain transfer
studies.

## Requirements

- Python 3.10+
- Ollama running locally with at least one model (used as the Stage-2 LLM fallback)
- GPU recommended (NVIDIA A100/RTX) but CPU / Apple Silicon (MPS) also work

```bash
pip install -r requirements.txt
```

Some supplementary scripts pull public datasets/models from HuggingFace on
first run (`transformers`, `datasets`) — an internet connection is needed the
first time you run them.

## Step 0 — Verify Ollama

```bash
ollama serve          # start if not running
ollama list           # check available models
# e.g. qwen3, llama3/llama3.2, mistral/mixtral
```

## Step 1 — Dataset

The scripts in this repo expect the dataset to already exist under `data/`
(`data/train.json`, `data/val.json`, `data/test.json`, plus per-class files
under `data/train/`, `data/val/`, `data/test/`), and, for the cross-domain
transfer experiment, `data/banking/` in the same layout.

## Step 2 — Train CNN-BiLSTM + All Baselines

Downloads ruBERT and all baseline models from HuggingFace (first run only).

```bash
# Train everything (takes 2–4 hours on GPU, longer on CPU)
python train.py --all

# Or train individually:
python train.py --model cnn_bilstm   # main model (5 seeds)
python train.py --model mbert
python train.py --model xlmr
python train.py --model distilbert
python train.py --model minilm
python train.py --model rubert
```

Results saved to: `saved_models/` and `results/training_results.json`.

For a multi-seed mean ± std report on every baseline in one pass:

```bash
python run_multiseed_baselines.py                    # all 6 baselines, 5 seeds
python run_multiseed_baselines.py --model rubert      # single model
python run_multiseed_baselines.py --seeds 42 7 13     # custom seeds
python run_multiseed_baselines.py --skip_trained      # resume an interrupted run
```

Output: `results/multiseed_results.json`.

## Step 3 — Run Router + Threshold Sweep

```bash
# Threshold sweep (Table VIII)
python router.py --sweep --stage2_model qwen3:14b

# Compare all available LLMs (Table XII)
python router.py --compare_llms --stage2_model qwen3:14b

# Zero-shot LLM baselines
python router.py --zero_shot

# Single run at T=0.75
python router.py --threshold 0.75 --stage2_model qwen3:14b
```

`run_threshold_sweep.py` is a standalone variant of the same sweep that takes
an explicit model/data path and a `tau` (logit-margin) threshold instead of a
softmax-confidence threshold, and can run Stage-1-only (no Ollama calls):

```bash
python run_threshold_sweep.py \
    --model_path ./rubert_linear_head \
    --test_data  ./data/ruintent3k_test.json \
    --tau        1.3 \
    --stage2     ollama \
    --ollama_model qwen3:14b
```

## Step 4 — Stage-2 Prompt Ablation (Table XI)

Runs the full validation set through four prompt variants (full / no-hints /
no-system / zero-shot) to measure the contribution of each component of the
Stage-2 prompting strategy.

```bash
python ablation_stage2.py --stage2_model qwen3:14b
```

Output: `results/ablation_results.json`.

## Run the Core Pipeline at Once

```bash
python run_all.py --stage2_model qwen3:14b
```

To skip already-completed steps:

```bash
python run_all.py --skip_train --stage2_model qwen3:14b
```

Output: `results/tables.txt` (paste-ready for LaTeX), plus the individual
JSON result files above.

## Supplementary Experiments

Six additional studies live under `results/extra/`. `run_extra_experiments.py`
runs most of them (items 1–6 below) in a single pass and can skip any that
have already finished:

```bash
python run_extra_experiments.py --stage2_model qwen3:14b

# Resume, skipping finished experiments:
python run_extra_experiments.py --stage2_model qwen3:14b \
    --skip_learning_curve --skip_arch_ablation
```

| # | Script | What it does | Output |
|---|--------|---------------|--------|
| 1 | `run_extra_experiments.py` | Confusion matrix (from existing `router_results.json`, no training) | `results/extra/confusion_matrix.{json,png}` |
| 2 | `run_extra_experiments.py` | Escalation curve (from existing `router_results.json`, no training) | `results/extra/escalation_curve.png` |
| 3 | `run_calibration.py` | Temperature scaling + ECE + reliability diagrams for ruBERT, LaBSE, mBERT, XLM-R, and CNN-BiLSTM (seed 42) | `results/extra/calibration_per_model.json`, `results/extra/calibration_ece.json`, `results/extra/reliability_diagrams.png`, `results/extra/calibration_plot.png` |
| 4 | `run_extra_experiments.py` | Learning curve — trains CNN-BiLSTM on 4 data fractions | `results/extra/learning_curve.{json,png}` |
| 5 | `run_extra_experiments.py` | Architecture ablation — CNN-only / BiLSTM-only / full model | `results/extra/arch_ablation.{json,png}` |
| 6 | `run_extra_experiments.py` | Stage-2 prompt ablation re-run with a fixed parser | `results/extra/ablation_fixed.json` |

Independent supplementary studies (not covered by `run_extra_experiments.py`):

```bash
# OOS detection across generated / reddit / adversarial subsets + threshold sweep
python run_oos_analysis.py
python run_oos_analysis.py --model_path saved_models/rubert_stage1_seed42.pt
python run_oos_analysis.py --threshold 0.2   # single threshold
python run_oos_analysis.py --sweep           # threshold sweep
# -> results/extra/oos_subtype_analysis.json

# Cascade OOS recovery: how well Stage-1 + Stage-2 recovers OOS slip-throughs
python run_cascade_oos.py
python run_cascade_oos.py --model qwen3:14b --threshold 0.20
# -> results/extra/cascade_oos_recovery.json

# Split conformal prediction over the cascade (coverage guarantees)
python run_conformal_cascade.py
# -> results/extra/conformal_cascade.json

# Confidence-inversion study (Section 5.7): trains/evaluates 3 models in-process
python run_confidence_inversion_study.py
# -> results/extra/confidence_inversion_comparison.json

# External zero-shot validation on the MASSIVE (ru-RU) dataset
pip install datasets   # beyond requirements.txt
python run_massive_validation.py
# -> results/extra/massive_validation.json (+ per-model massive_*_seed7.json)

# Cross-domain transfer: RuIntent-3k checkpoint vs. from-scratch, on RuBanking-400
# (expects data/banking/ to already exist)
python run_cross_domain_transfer.py
# -> results/extra/cross_domain_transfer.json

# Re-runs the cascade experiments using LaBSE instead of ruBERT as Stage-1
python run_reproducible_cascade.py
python run_reproducible_cascade.py --dry_run   # print selected seed only, no LLM calls
# -> results/escalation_curve.json, results/extra/cascade_oos_recovery.json,
#    results/extra/massive_validation.json
```

## File Structure

```
.
├── config.py                         # all hyperparameters and paths
├── dataset.py                        # dataset loader
├── model.py                          # CNN-BiLSTM + baseline model definitions
├── train.py                          # training (Stage 1 + baselines)
├── run_multiseed_baselines.py        # multi-seed baseline training
├── stage2_llm.py                     # Ollama LLM fallback (Stage 2)
├── router.py                         # two-stage router + evaluation
├── run_threshold_sweep.py            # standalone threshold sweep (tau-based)
├── ablation_stage2.py                # Stage-2 prompt ablation (Table XI)
├── run_all.py                        # master runner → core result tables
├── run_extra_experiments.py          # supplementary experiments 1-6
├── run_calibration.py                # per-model calibration + reliability diagrams
├── run_oos_analysis.py               # OOS detection by subtype + threshold sweep
├── run_cascade_oos.py                # cascade OOS recovery
├── run_conformal_cascade.py          # split conformal prediction
├── run_confidence_inversion_study.py # confidence-inversion hypothesis (Section 5.7)
├── run_massive_validation.py         # external validation on MASSIVE (ru-RU)
├── run_cross_domain_transfer.py      # transfer vs. from-scratch on RuBanking-400
├── run_reproducible_cascade.py       # re-run cascade experiments with LaBSE
├── requirements.txt
├── data/                             # dataset (gitignored — provide separately)
├── saved_models/                     # trained model checkpoints (gitignored, regenerate via Step 2)
└── results/                          # JSON results + tables
    └── extra/                        # supplementary-experiment outputs
```

`data/` and `saved_models/` are not tracked in the repository. `saved_models/`
is regenerated locally via Step 2; `data/` must be provided separately in the
layout described in Step 1. The `results/` and `results/extra/`
JSON/PNG files in this repo are the outputs produced by the original run and
are kept as a reference; scripts overwrite them in place when re-run.

## Produced Tables

| Table | Script | Description |
|-------|--------|-------------|
| VI    | `train.py` | Classification results (all models) |
| VII   | `router.py` | OOS detection metrics |
| VIII  | `router.py --sweep` | Threshold sweep |
| XI    | `ablation_stage2.py` | Stage-2 prompt ablation |
| XII   | `router.py --compare_llms` | LLM fallback comparison (qwen3/llama3/mistral) |

## Notes on Stage-2 Models (vs. paper)

The paper uses Claude 3.5 Sonnet (API). This codebase uses Ollama:

| Paper model         | Ollama equivalent       |
|---------------------|-------------------------|
| Claude 3.5 Sonnet   | qwen3:14b               |
| Claude Haiku 3.5    | qwen3:1.7b / llama3.2   |
| Qwen3-1.7B          | qwen3:1.7b              |
| GigaChat-Max        | mistral / mixtral       |

## License

MIT — see [LICENSE](LICENSE).
