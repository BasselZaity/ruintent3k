# RuIntent-3k

**A Russian intent routing benchmark with hybrid LLM cascading**

[![License: Proprietary](https://img.shields.io/badge/License-Proprietary-red.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)

RuIntent-3k is a Russian dataset for intent classification and out-of-scope (OOS) detection, with code for a two-stage router. A small classifier answers the requests it is confident about, and a local large language model (LLM) handles the rest.

This repository contains the data, code, and stored outputs for two papers:

| Paper | Location |
|---|---|
| *RuIntent-3k: A Russian Intent Routing Benchmark with Hybrid LLM Cascading* | Repository root |
| *Auditing the Gate: Estimating Errors in Intent Cascades with LLM Audits and Simulated Labels* | [`gate_audit/`](gate_audit/) |

## Contents

- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Results](#results)
- [Training and evaluation](#training-and-evaluation)
- [Repository structure](#repository-structure)
- [Known issues and corrections](#known-issues-and-corrections)
- [Citation](#citation)

## Quick start

The classifier logits and LLM answers are stored in the repository, so the end-to-end results can be rebuilt without a GPU and without calling an LLM.

```bash
git clone https://github.com/BasselZaity/ruintent3k
cd ruintent3k
pip install numpy
python run_e2e_all_seeds.py --llm qwen3:14b --api openai --workers 8
python run_e2e_all_seeds.py --llm qwen2.5:32b --workers 8
```

The summaries are written to `results/e2e/summary_*.json`.

To train models or query an LLM, install all dependencies and start [Ollama](https://ollama.com):

```bash
pip install -r requirements.txt
ollama pull qwen3:14b
```

A GPU is recommended for training. CPU and Apple Silicon (MPS) also work. Pretrained models are downloaded from Hugging Face on first use.

## Dataset

RuIntent-3k contains 3,720 utterances in eight in-scope intents and one OOS class.

| Split | File | Utterances |
|---|---|---:|
| Train | `data/train.json` | 2,520 |
| Validation | `data/val.json` | 540 |
| Test | `data/test.json` | 540 (480 in-scope, 60 OOS-Gen) |
| OOS-Reddit | `data/test/OOS_reddit.json` | 60 |
| OOS-Adv | `data/test/OOS_adversarial.json` | 60 |

**In-scope intents:** `BookOrOrder`, `SetReminder`, `GetInformation`, `SmartHomeControl`, `Navigation`, `PlayMedia`, `CheckStatus`, `Communication`.

**OOS subsets:**

- **OOS-Gen:** generated together with the in-scope data.
- **OOS-Reddit:** written in the format of informal Reddit posts.
- **OOS-Adv:** written to resemble in-scope requests.

Each record has a `text` and a `label`:

```json
{"text": "Не отменён ли рейс?", "label": "CheckStatus"}
```

The in-scope and OOS-Gen utterances were expanded from 10 handwritten seeds per class with a local Qwen-family model.

The transfer experiments use a second dataset in `data/banking/`, with 1,280 banking and e-commerce utterances in eight classes.

## Results

### Classification

Mean ± standard deviation over five seeds on the 540 test requests (`results/multiseed_results.json`):

| Model | Weighted F1 (%) | OOS F1 (%) |
|---|---:|---:|
| **LaBSE** | **98.29 ± 0.36** | **95.66 ± 0.96** |
| XLM-R | 97.85 ± 0.28 | 95.04 ± 0.50 |
| MiniLM | 97.76 ± 0.12 | 95.21 ± 0.62 |
| ruBERT | 97.43 ± 0.36 | 94.83 ± 0.85 |
| mBERT | 97.40 ± 0.26 | 93.75 ± 1.13 |
| DistilBERT | 97.10 ± 0.28 | 94.10 ± 1.57 |

### End-to-end cascade

LaBSE with qwen3:14b as the second stage, mean over five seeds in percent (`results/e2e/summary_labse_qwen3_14b.json`):

| Configuration | In-scope accuracy | In-scope escalated | OOS-Gen recall | OOS-Reddit recall | OOS-Adv recall |
|---|---:|---:|---:|---:|---:|
| Classifier only | 98.62 | 0.00 | 95.67 | 73.00 | 35.67 |
| Fixed gate, τ = 0.9 | 98.21 | 2.83 | 94.67 | 89.67 | 63.33 |
| Calibrated gate, α = 0.05 | 98.00 | 3.84 | 93.66 | 92.67 | 66.33 |
| LLM only | 92.50 | 100.00 | 93.66 | 95.67 | 80.00 |

The LaBSE models in this evaluation were retrained, so their per-seed values differ from those in the classification table. Standard deviations in `results/e2e/` use *n* − 1.

## Training and evaluation

Scripts overwrite the stored files in `results/` when they are run again.

### Train the classifiers

```bash
python run_multiseed_baselines.py
python run_multiseed_baselines.py --model labse
python train.py --model cnn_bilstm
python train.py --all
```

The first command trains all six pretrained baselines with five seeds. `train.py --all` trains the CNN-BiLSTM model and one run of each baseline. Add `--skip_trained` to resume an interrupted run. Checkpoints are saved in `saved_models/`, which is not tracked by Git.

### Evaluate the router

```bash
python router.py --sweep --stage2_model qwen3:14b
python router.py --compare_llms --stage2_model qwen3:14b
python router.py --zero_shot
python router.py --threshold 0.75 --stage2_model qwen3:14b
```

### Run the core pipeline

```bash
python run_all.py --stage2_model qwen3:14b
python run_all.py --skip_train --stage2_model qwen3:14b
```

### Additional experiments

| Script | Purpose | Output in `results/` |
|---|---|---|
| `ablation_stage2.py` | Ablation of the LLM prompt | `ablation_results.json` |
| `run_extra_experiments.py` | Confusion matrix, escalation curve, learning curve, architecture and prompt ablations | `extra/` |
| `run_calibration.py` | Temperature scaling and calibration error | `extra/calibration_*.json` |
| `run_oos_analysis.py` | OOS detection by subset | `extra/oos_subtype_analysis.json` |
| `run_cascade_oos.py` | OOS recovery by the cascade | `extra/cascade_oos_recovery.json` |
| `run_conformal_cascade.py` | Split conformal prediction | `extra/conformal_cascade.json` |
| `run_cross_domain_transfer.py` | Few-shot transfer to the banking data | `extra/cross_domain_transfer.json` |
| `run_reproducible_cascade.py` | Cascade experiments with LaBSE as the first stage | `escalation_curve.json`, `extra/` |
| `run_revision4_experiments.py` | Retrained models and gates by OOS subset | `revision4/` |
| `run_review_audit.py` | Overlap between training and test data, bootstrap intervals | `extra/revision_results.json` |
| `run_massive_validation.py` | External validation on MASSIVE (ru-RU); see [corrections](#known-issues-and-corrections) | `extra/massive_validation.json` |

## Repository structure

```text
.
├── data/            RuIntent-3k and the banking dataset
├── gate_audit/      Code and results for "Auditing the Gate"
├── results/         Stored outputs
│   ├── e2e/         End-to-end cascade: LLM answers and summaries
│   ├── extra/       Additional experiments
│   └── revision4/   Classifier logits and gate results
├── config.py        Hyperparameters and paths
├── dataset.py       Dataset loader
├── model.py         Model definitions
├── train.py         Classifier training
├── stage2_llm.py    LLM client for the second stage
├── router.py        Two-stage router
└── run_*.py         Experiment scripts
```

## Known issues and corrections

**Conflicting labels.** Four test requests also occur in the training or validation data with a different label:

| Test index | Text | Test label | Other label | Other split |
|---:|---|---|---|---|
| 7 | Кто создал первый компьютер? | `GetInformation` | `OOS` | Validation |
| 49 | Почему звезды светят? | `OOS` | `GetInformation` | Train |
| 207 | Что такое искусственный интеллект? | `GetInformation` | `OOS` | Train |
| 344 | Напиши письмо другу | `OOS` | `Communication` | Train |

The published files keep all 660 test requests. `test_exclusion_label_conflicts.json` lists the three conflicts with the training data. The experiments in `gate_audit/` exclude all four requests and use 656.

**December 2026 corrections:**

- **MASSIVE results withdrawn.** An earlier version of `data/ru-RU.jsonl` had wrong intent labels, because integer labels were decoded in the wrong order. All values computed from it are invalid, including the weighted F1 of 9.80% and the confidence-inversion study. The labels and the script are fixed, but the evaluation has not been rerun.
- **Transfer results** now cover five seeds instead of two.
- **Prompt ablation:** the outdated `results/ablation_results.json` was removed. The reported values are in `results/extra/ablation_fixed.json`.
- **End-to-end evaluation:** data and scripts were added.

## Citation

If you use the dataset or the code, please cite:

```bibtex
@article{zaity2027ruintent3k,
  author  = {Zaity, B. and Drobintsev, P. and Chernoruckiy, I.},
  title   = {{RuIntent-3k}: A {Russian} Intent Routing Benchmark with Hybrid {LLM} Cascading},
  journal = {International Journal of Open Information Technologies},
  volume  = {15},
  number  = {1},
  year    = {2027}
}
```

## License

Proprietary. All rights reserved. Use requires prior written permission; see [LICENSE](LICENSE).

## Contact

Bassel Zaity, Peter the Great St. Petersburg Polytechnic University. For questions and bug reports, please open an [issue](https://github.com/BasselZaity/ruintent3k/issues).
