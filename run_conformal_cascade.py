"""
run_conformal_cascade.py
========================
Split conformal prediction for the RuIntent-3k cascade.

Calibration set : val.json  (540 samples, 9 classes including OOS)
Test set        : test.json (540 samples)
OOS sets        : data/test/OOS_combined.json (generated/reddit/adversarial)

Nonconformity score: s_i = 1 - f_{y_i}(x_i)  (probability at true class)
Conformal threshold: q_hat = quantile((1-alpha)(1 + 1/n_cal)) of calibration scores

Prediction set: C(x) = {y : f_y(x) >= 1 - q_hat}
Coverage guarantee: P(y_true in C(x)) >= 1 - alpha  (on same distribution)

Cascade escalation rule:
  - Escalate   : |C(x)| > 1  OR  OOS in C(x)   (uncertain or possibly OOS)
  - Direct      : C(x) = {single in-scope class}

Usage:
    cd experiments/
    python3 run_conformal_cascade.py

Output:
    results/extra/conformal_cascade.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import INTENT_CLASSES, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import get_datasets, load_oos_combined, IntentDataset
from model import TransformerClassifier

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
OOS_ID   = LABEL2ID["OOS"]
ALPHAS   = [0.05, 0.10, 0.15, 0.20]
CHECKPOINT = Path(MODELS_DIR) / "labse_seed7.pt"
OUT_DIR    = Path(RESULTS_DIR) / "extra"


def load_model():
    ckpt     = torch.load(str(CHECKPOINT), map_location=DEVICE, weights_only=False)
    model_id = ckpt.get("model_id", "sentence-transformers/LaBSE")
    model    = TransformerClassifier(model_id).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    return model, tok


def get_probs_and_labels(model, loader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            p    = model.predict_proba(ids, mask).cpu().numpy()
            all_probs.append(p)
            all_labels.extend(batch["label"].tolist())
    return np.concatenate(all_probs), np.array(all_labels)


def get_probs_only(model, records, tok):
    """Inference on a list of records (no label needed)."""
    ds     = IntentDataset(records, tok, max_len=64)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            p    = model.predict_proba(ids, mask).cpu().numpy()
            all_probs.append(p)
    return np.concatenate(all_probs)


def conformal_qhat(cal_probs, cal_labels, alpha):
    n      = len(cal_labels)
    scores = 1.0 - cal_probs[np.arange(n), cal_labels]
    level  = np.ceil((1 - alpha) * (n + 1)) / n
    level  = min(level, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def prediction_sets(probs, q_hat):
    """Boolean mask (n x num_classes): True = class is in prediction set."""
    return probs >= (1.0 - q_hat)


def evaluate_indistrib(test_probs, test_labels, q_hat, alpha):
    """Metrics on in-distribution test set."""
    n        = len(test_labels)
    sets     = prediction_sets(test_probs, q_hat)
    set_size = sets.sum(axis=1)

    in_set   = sets[np.arange(n), test_labels]
    coverage = float(in_set.mean() * 100)

    oos_in_set       = sets[:, OOS_ID]
    direct_classify  = (set_size == 1) & ~oos_in_set   # certain singleton non-OOS
    escalate         = ~direct_classify
    esc_rate         = float(escalate.mean() * 100)
    avg_set_size     = float(set_size.mean())
    empty_set_rate   = float((set_size == 0).mean() * 100)
    multi_class_rate = float(((set_size > 1) & ~oos_in_set).mean() * 100)

    argmax_preds = test_probs.argmax(axis=1)
    non_esc      = ~escalate
    f1_all = f1_score(test_labels, argmax_preds, average="weighted", zero_division=0) * 100
    f1_non_esc = (
        f1_score(test_labels[non_esc], argmax_preds[non_esc],
                 average="weighted", zero_division=0) * 100
        if non_esc.sum() > 0 else float("nan")
    )

    return {
        "alpha":                  alpha,
        "nominal_coverage_%":     round((1 - alpha) * 100, 1),
        "empirical_coverage_%":   round(coverage, 2),
        "q_hat":                  round(q_hat, 4),
        "tau_equiv":              round(1.0 - q_hat, 4),
        "avg_prediction_set_size": round(avg_set_size, 3),
        "escalation_rate_%":      round(esc_rate, 2),
        "escalation_empty_set_%": round(empty_set_rate, 2),
        "escalation_multi_%":     round(multi_class_rate, 2),
        "escalation_oos_in_set_%":round(float(oos_in_set.mean() * 100), 2),
        "f1_all_weighted_%":      round(f1_all, 2),
        "f1_direct_weighted_%":   round(f1_non_esc, 2),
    }


def evaluate_oos_sets(oos_probs_dict, q_hat):
    results = {}
    for source, probs in oos_probs_dict.items():
        sets        = prediction_sets(probs, q_hat)
        set_size       = sets.sum(axis=1)
        oos_in_set     = sets[:, OOS_ID]
        direct         = (set_size == 1) & ~oos_in_set
        escalate       = ~direct
        n              = len(probs)
        results[source] = {
            "n":                  n,
            "escalated":          int(escalate.sum()),
            "escalation_rate_%":  round(float(escalate.mean() * 100), 1),
            "oos_in_set_%":       round(float(oos_in_set.mean() * 100), 1),
            "empty_set_%":        round(float((set_size == 0).mean() * 100), 1),
            "multi_class_%":      round(float(((set_size > 1) & ~oos_in_set).mean() * 100), 1),
        }
    return results


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device: {DEVICE}")
    print("Loading LaBSE seed 7 …")
    model, tok = load_model()

    train_ds, val_ds, test_ds = get_datasets(tok, max_len=64, data_dir=DATA_DIR)
    cal_loader  = DataLoader(val_ds,  batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    print("Calibration set inference …")
    cal_probs, cal_labels = get_probs_and_labels(model, cal_loader)
    print(f"  n_cal = {len(cal_labels)}  classes: {sorted(set(cal_labels.tolist()))}")

    print("Test set inference …")
    test_probs, test_labels = get_probs_and_labels(model, test_loader)
    print(f"  n_test = {len(test_labels)}")

    print("OOS sets inference …")
    oos_groups = load_oos_combined(DATA_DIR)
    oos_probs_dict = {}
    for source, records in oos_groups.items():
        probs = get_probs_only(model, records, tok)
        oos_probs_dict[source] = probs
        print(f"  {source}: n={len(probs)}")

    print("\n" + "=" * 88)
    print("CONFORMAL CASCADE RESULTS  (calibration n=540, test n=540)")
    print("Escalate rule: |C(x)| ≠ 1  OR  OOS ∈ C(x)  [also escalates empty sets]")
    print("=" * 88)
    header = (f"{'α':<5}  {'1-α%':<7}  {'q_hat':<7}  {'τ_eq':<6}  "
              f"{'SetSz':<7}  {'Cov%':<7}  {'Esc%':<7}  "
              f"{'Gen%':<7}  {'Reddit%':<9}  {'Adv%'}")
    print(header)
    print("-" * len(header))

    all_rows = []
    for alpha in ALPHAS:
        q_hat = conformal_qhat(cal_probs, cal_labels, alpha)
        row   = evaluate_indistrib(test_probs, test_labels, q_hat, alpha)
        oos_r = evaluate_oos_sets(oos_probs_dict, q_hat)
        row["oos_recovery"] = oos_r

        gen = oos_r.get("generated", {}).get("escalation_rate_%", 0)
        red = oos_r.get("reddit",    {}).get("escalation_rate_%", 0)
        adv = oos_r.get("adversarial", {}).get("escalation_rate_%", 0)

        print(f"{alpha:<5.2f}  {row['nominal_coverage_%']:<7.1f}  "
              f"{q_hat:<7.4f}  {row['tau_equiv']:<6.4f}  "
              f"{row['avg_prediction_set_size']:<7.3f}  "
              f"{row['empirical_coverage_%']:<7.2f}  "
              f"{row['escalation_rate_%']:<7.2f}  "
              f"{gen:<7.1f}  {red:<9.1f}  {adv:.1f}")
        all_rows.append(row)

    out = OUT_DIR / "conformal_cascade.json"
    with open(out, "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved → {out}")

    print("\nNonconformity score distribution (calibration):")
    n      = len(cal_labels)
    scores = 1.0 - cal_probs[np.arange(n), cal_labels]
    for p in [25, 50, 75, 90, 95, 99]:
        print(f"  p{p:>2}: {np.percentile(scores, p):.4f}")


if __name__ == "__main__":
    main()
