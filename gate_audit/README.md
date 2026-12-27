# Auditing the Gate

Code and results for the paper *Auditing the Gate: Estimating Errors in Intent Cascades with LLM Audits and Simulated Labels*.

An intent cascade accepts the confident predictions of a small classifier and sends the other requests to a large language model (LLM). These experiments test whether auditing a random share of the accepted predictions with an LLM can detect and measure errors when the traffic changes.

The experiments replay the classifier logits and LLM answers stored in this repository. They need no GPU and no LLM calls.

> **No person labeled the audited requests.** In the code and result files, `human_only` and `judge_plus_human` use *simulated* labels copied from the reference labels. Real annotators only reviewed the 80 requests in `relabel/`.

## Installation

From the root of the repository:

```bash
cd gate_audit
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Check the installation (under a minute):

```bash
python run_experiments.py --repo .. --out results/quick --quick
```

`bootstrap_detection.py` also needs `gcc`, because it compiles `detection_kernel.c`.

## Where to find each result

Files are in `results/`. `<auditor>` is `deepseek`, `qwen2.5`, or `qwen3`. `<labels>` is `original` or `corrected`.

| Paper | Content | Script | Result file |
|---|---|---|---|
| Table II | Baseline gates | `run_experiments.py` | `qwen3_fixed/exp1_gates.csv` |
| Table III | Shift detection | `bootstrap_detection.py` | `intervals/detection_intervals_original.csv` |
| Section V-B | Constructed test | `deployable_alarms.py` | `intervals/deployable_<auditor>_<labels>.csv` |
| Section V-B | Error-free auditor, matching at 10% | `matched_alarms.py` | `intervals/matched_<auditor>_<labels>.csv` |
| Table IV | Errors flagged by each auditor | `run_experiments.py` | `<auditor>_fixed/auditor_quality.csv`, `<auditor>_fixed_corrected/auditor_quality.csv` |
| Tables V, VI, VII | Error estimation | `bootstrap_intervals.py` | `intervals/intervals_<auditor>_<labels>.csv` |
| Fig. 2 | Bias and coverage | `plot_estimation.py` | `intervals/fig_estimation_simulated.png` |
| Section V-D | Stratified auditing | `stratified_estimation.py` | `intervals/strat400_<auditor>_<labels>.csv` |
| Table VIII | Label noise and its correction | `noise_correction.py` | `intervals/correction_<auditor>_<labels>.csv` |
| Section V-E | Error rates of the annotators | `annotator_error_rates.py` | Printed to the terminal |
| Section V-E | Effect of clipping | `clipping_check.py` | `intervals/clipping_check.csv` |
| Table IX | Stricter gate after an alarm | `second_stage_test.py` | `intervals/second_stage_test.csv` |

`human_noise.py` studies label noise without the correction. Its results are in `intervals/noise400_<auditor>_<labels>.csv`.

## Reproducing the experiments

The examples use the DeepSeek auditor. Select another auditor or label set with these options:

| Setting | Option |
|---|---|
| DeepSeek | `--auditor-file auditor_deepseek.jsonl` |
| qwen3:14b | Default |
| qwen2.5:32b | `--auditor qwen2_5_32b` |
| Corrected labels | `--corrected-labels relabel/corrected_labels.csv` |

### Main experiments

About 5 minutes per run.

```bash
python run_experiments.py --repo .. --out results/qwen3_fixed --splits 20
python run_experiments.py --repo .. --out results/qwen2.5_fixed --auditor qwen2_5_32b --stage2 qwen3_14b --splits 20
python run_experiments.py --repo .. --out results/deepseek_fixed --auditor-file auditor_deepseek.jsonl --splits 20
python run_experiments.py --repo .. --out results/qwen3_conformal --gate conformal_0.05 --strict conformal_0.20 --splits 20
```

### Shift detection

| Script | Approximate time |
|---|---|
| `bootstrap_detection.py` | 25 minutes on two cores |
| `deployable_alarms.py` | 4 to 10 minutes per run |
| `matched_alarms.py` | 5 to 10 minutes per run |

```bash
python bootstrap_detection.py --repo .. --out results/intervals/detection_intervals_original.csv
python deployable_alarms.py --repo .. --auditor-file auditor_deepseek.jsonl --no-free --out results/intervals/deployable_deepseek_original.csv
python matched_alarms.py --repo .. --auditor-file auditor_deepseek.jsonl --out results/intervals/matched_deepseek_original.csv
```

`--no-free` skips confidence and the predicted OOS rate, which do not depend on the auditor. Run qwen3:14b without this option.

### Error estimation

About 3 to 4 minutes per run.

```bash
python bootstrap_intervals.py --repo .. --auditor-file auditor_deepseek.jsonl --out results/intervals/intervals_deepseek_original.csv
python stratified_estimation.py --repo .. --auditor-file auditor_deepseek.jsonl --out results/intervals/strat400_deepseek_original.csv
python plot_estimation.py --intervals results/intervals/intervals_deepseek_original.csv --out results/intervals/fig_estimation_simulated.png
```

### Label noise

About 4 minutes per run for the first two scripts, and a few seconds for the others.

```bash
python noise_correction.py --repo .. --auditor-file auditor_deepseek.jsonl --out results/intervals/correction_deepseek_original.csv
python human_noise.py --repo .. --auditor-file auditor_deepseek.jsonl --sizes 400 --out results/intervals/noise400_deepseek_original.csv
python annotator_error_rates.py --repo ..
python clipping_check.py --out results/intervals/clipping_check.csv
```

### Stricter gate

Under a minute.

```bash
python second_stage_test.py --repo .. --extra-file auditor_deepseek.jsonl --corrected-labels relabel/corrected_labels.csv --out results/intervals/second_stage_test.csv
```

### Adding another auditor

`collect_auditor.py` sends the 660 test requests to any OpenAI-compatible server, such as vLLM, LiteLLM, or Ollama. An interrupted run continues where it stopped.

```bash
export AUDITOR_API_KEY=your-key
python collect_auditor.py --repo .. --model MODEL_NAME --url http://localhost:8000/v1 --out auditor_new.jsonl
python run_experiments.py --repo .. --auditor-file auditor_new.jsonl --out results/new_fixed --splits 20
```

Add `--no-think` for vLLM models with a thinking mode.

## Reading the result files

### Alarm thresholds

| Name in the files | Set on | Use |
|---|---|---|
| `deployable`, `nested` | Calibration half, with separate parts for fitting and testing | Available to an operator |
| `retrospective`, `matched_per_split` | Held-out traffic | Comparison of signals only |
| `in_sample` | Calibration half, same requests for fitting and testing | Shows that the 5% target is missed |

`exp2_detection.csv` uses in-sample thresholds, so its false-alarm rates exceed 5%.

### Estimators

| Name in the files | Name in the paper |
|---|---|
| `raw_judge` | Raw LLM flags |
| `sesp_inscope_calib` | Se/Sp, in-scope |
| `sesp_mixed_calib` | Se/Sp, OOS |
| `human_only` | Simulated labels |
| `judge_plus_human` | LLM + simulated labels |

### Terms

- **Risk:** the error rate of the classifier among accepted requests.
- **Stream:** 5,000 in-scope requests, then 15,000 requests with 30% shifted traffic, drawn with replacement.
- **Split:** the test requests are divided at random. One half is used for calibration, the other for the streams.
- **Median delay:** requests from the shift to the alarm, over streams without an earlier alarm. `inf` means that fewer than half of these streams raised an alarm.
- **Constructed tests:** `silent`, `benign_lowconf`, and `benign_oos` are built from the reference labels and do not represent natural shifts.

`config.json` records the settings of each main run.

## Data and labels

- **Exclusions:** four test and three validation requests are removed, because the same text has a different label in another split. This leaves 656 test and 537 validation requests.
- **Label review:** four annotators independently reviewed 80 test requests. Their anonymous votes (`A1` to `A4`) are in `relabel/annotation_votes.csv`.
- **Corrected labels:** `relabel/corrected_labels.csv` lists the 29 labels changed by at least three annotators. The published dataset is not modified.

## Limitations

- All streams replay the same 656 test requests. More streams reduce the simulation noise but add no evidence about new requests.
- Each half contains about 240 in-scope requests and 30 requests from each OOS subset.
- The two Qwen auditors saw the three most likely classes of the classifier. DeepSeek saw only the request.

## License

Proprietary. All rights reserved. Use requires prior written permission; see [LICENSE](../LICENSE).
