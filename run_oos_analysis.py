"""
run_oos_analysis.py
===================
Evaluates Stage-1 OOS detection across three subsets:
  • generated   — LLM-generated OOS (original test set)
  • reddit      — author-written informal queries imitating forum and Reddit style
  • adversarial — phrases that mimic in-scope intents

Also sweeps thresholds to find the operating point where OOS recall
starts degrading vs. in-scope false-positive rate.

Usage:
    python run_oos_analysis.py
    python run_oos_analysis.py --model_path saved_models/rubert_stage1_seed42.pt
    python run_oos_analysis.py --threshold 0.2   # single threshold
    python run_oos_analysis.py --sweep           # threshold sweep

Outputs → results/extra/oos_subtype_analysis.json
"""

import argparse
import json
import os
import sys
from pathlib import Path
from collections import Counter

import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import INTENT_CLASSES, IN_SCOPE_CLASSES, STAGE1, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import IntentDataset, load_split, load_oos_combined
from model import CNNBiLSTMClassifier, TransformerClassifier

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
ID2LABEL = {i: c for c, i in LABEL2ID.items()}
OOS_ID   = LABEL2ID["OOS"]

SWEEP_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.70, 0.75, 0.80]


def load_model(model_path: str):
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    state = ckpt["state_dict"]
    model_id = ckpt.get("model_id")

    is_cnn_bilstm = any(k.startswith("convs.") or k.startswith("bilstm.") or k.startswith("head.")
                        for k in state.keys())

    if is_cnn_bilstm:
        model = CNNBiLSTMClassifier().to(DEVICE)
        bert_name = STAGE1["bert_model"]
    else:
        bert_name = model_id or STAGE1["bert_model"]
        model = TransformerClassifier(bert_name).to(DEVICE)

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [warn] {len(missing)} missing keys: {missing[:3]}...")
    if unexpected:
        print(f"  [warn] {len(unexpected)} unexpected keys: {unexpected[:3]}...")

    tau = ckpt.get("temperature", 1.0)
    model.temperature.data = torch.tensor([tau])
    model.eval()

    arch = "CNNBiLSTM" if is_cnn_bilstm else f"Transformer({bert_name})"
    print(f"  Architecture : {arch}")
    print(f"  Temperature τ: {tau:.4f}")

    tokenizer = AutoTokenizer.from_pretrained(bert_name)
    return model, tokenizer, tau


def get_probs(model, tokenizer, records):
    dataset = IntentDataset(records, tokenizer, STAGE1["max_len"])
    loader  = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask).cpu().numpy()
            all_probs.extend(probs)
    return np.array(all_probs)


def threshold_preds(probs, threshold):
    max_probs = probs.max(axis=1)
    argmax    = probs.argmax(axis=1)
    return [OOS_ID if max_probs[i] < threshold else int(argmax[i])
            for i in range(len(probs))]


def conf_stats(probs):
    max_probs = probs.max(axis=1)
    oos_probs = probs[:, OOS_ID]
    return {
        "avg_max_conf_%":  round(float(max_probs.mean()) * 100, 2),
        "p25_max_conf_%":  round(float(np.percentile(max_probs, 25)) * 100, 2),
        "p75_max_conf_%":  round(float(np.percentile(max_probs, 75)) * 100, 2),
        "max_max_conf_%":  round(float(max_probs.max()) * 100, 2),
        "avg_oos_logit_%": round(float(oos_probs.mean()) * 100, 2),
    }


def oos_recall_at(probs, threshold):
    preds = threshold_preds(probs, threshold)
    return round(sum(p == OOS_ID for p in preds) / len(preds) * 100, 1)


def inscope_fpr_at(probs, threshold):
    """False positive rate: in-scope samples incorrectly flagged as OOS."""
    preds = threshold_preds(probs, threshold)
    return round(sum(p == OOS_ID for p in preds) / len(preds) * 100, 1)


def evaluate_at_threshold(probs_oos, probs_inscope, threshold):
    recall_gen  = oos_recall_at(probs_oos["generated"],   threshold)
    recall_red  = oos_recall_at(probs_oos["reddit"],      threshold)
    recall_adv  = oos_recall_at(probs_oos["adversarial"], threshold)
    fpr         = inscope_fpr_at(probs_inscope,           threshold)
    return {
        "threshold":        threshold,
        "oos_recall_generated_%":   recall_gen,
        "oos_recall_reddit_%":      recall_red,
        "oos_recall_adversarial_%": recall_adv,
        "inscope_fpr_%":            fpr,
    }


def analyse_adversarial_by_intent(model, tokenizer, records, threshold):
    by_mimics = {}
    for rec in records:
        m = rec.get("mimics", "unknown")
        by_mimics.setdefault(m, []).append(rec)

    results = {}
    for intent, subset in sorted(by_mimics.items()):
        probs = get_probs(model, tokenizer, subset)
        preds = threshold_preds(probs, threshold)
        missed = [subset[i]["text"] for i, p in enumerate(preds) if p != OOS_ID]
        results[intent] = {
            "n":            len(subset),
            "oos_recall_%": round(sum(p == OOS_ID for p in preds) / len(preds) * 100, 1),
            "missed":       len(missed),
            "avg_max_conf_%": round(float(probs.max(axis=1).mean()) * 100, 2),
            "missed_examples": missed[:3],
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Single threshold. If omitted, runs sweep.")
    parser.add_argument("--sweep", action="store_true",
                        help="Run full threshold sweep (default if no --threshold given).")
    parser.add_argument("--data_dir", default=DATA_DIR)
    args = parser.parse_args()

    os.chdir(str(SCRIPT_DIR))

    model_path = args.model_path
    if model_path is None:
        for pattern in ["rubert_stage1_seed42.pt", "cnn_bilstm_seed42.pt", "*.pt"]:
            candidates = sorted(Path(MODELS_DIR).glob(pattern))
            if candidates:
                model_path = str(candidates[0])
                break
    if model_path is None:
        print("No saved model found. Run train.py first.")
        sys.exit(1)

    print(f"Model  : {model_path}")
    print(f"Device : {DEVICE}")

    model, tokenizer, tau = load_model(model_path)
    print(f"Temp τ : {tau:.4f}\n")

    oos_groups    = load_oos_combined(args.data_dir)
    inscope_recs  = [r for r in load_split("test", args.data_dir) if r["label"] != "OOS"]
    print(f"In-scope test samples: {len(inscope_recs)}")
    for src, recs in oos_groups.items():
        print(f"OOS [{src}]: {len(recs)}")
    print()

    print("Running inference...")
    probs_oos = {src: get_probs(model, tokenizer, recs) for src, recs in oos_groups.items()}
    probs_ins = get_probs(model, tokenizer, inscope_recs)

    print("\n--- Confidence statistics ---")
    print(f"{'Source':<14} {'AvgMax%':>8} {'P25Max%':>8} {'P75Max%':>8} {'MaxMax%':>8}")
    print("-" * 52)
    for src, probs in probs_oos.items():
        s = conf_stats(probs)
        print(f"{src:<14} {s['avg_max_conf_%']:>8.1f} {s['p25_max_conf_%']:>8.1f} "
              f"{s['p75_max_conf_%']:>8.1f} {s['max_max_conf_%']:>8.1f}")
    s = conf_stats(probs_ins)
    print(f"{'in-scope':<14} {s['avg_max_conf_%']:>8.1f} {s['p25_max_conf_%']:>8.1f} "
          f"{s['p75_max_conf_%']:>8.1f} {s['max_max_conf_%']:>8.1f}")

    do_sweep = args.sweep or (args.threshold is None)
    thresholds = SWEEP_THRESHOLDS if do_sweep else [args.threshold]

    sweep_results = []
    print(f"\n--- Threshold sweep ---")
    print(f"{'T':>6}  {'Gen%':>6}  {'Red%':>6}  {'Adv%':>6}  {'FPR%':>6}")
    print("-" * 40)
    for t in thresholds:
        row = evaluate_at_threshold(probs_oos, probs_ins, t)
        sweep_results.append(row)
        print(f"{t:>6.2f}  {row['oos_recall_generated_%']:>6.1f}  "
              f"{row['oos_recall_reddit_%']:>6.1f}  "
              f"{row['oos_recall_adversarial_%']:>6.1f}  "
              f"{row['inscope_fpr_%']:>6.1f}")

    best_t = args.threshold if args.threshold else 0.20
    print(f"\n--- Adversarial breakdown at threshold={best_t} ---")
    adv_breakdown = analyse_adversarial_by_intent(
        model, tokenizer, list(oos_groups["adversarial"]), best_t
    )
    print(f"  {'Intent':<22} {'N':>3} {'Recall%':>8} {'Missed':>7} {'AvgConf%':>9}")
    print("  " + "-" * 55)
    for intent, r in adv_breakdown.items():
        print(f"  {intent:<22} {r['n']:>3} {r['oos_recall_%']:>8.1f} "
              f"{r['missed']:>7} {r['avg_max_conf_%']:>9.1f}")
        for ex in r["missed_examples"]:
            print(f"    slip-through: \"{ex}\"")

    out_path = Path(RESULTS_DIR) / "extra" / "oos_subtype_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_path":      model_path,
            "confidence_stats": {
                src: conf_stats(probs_oos[src]) for src in probs_oos
            } | {"in_scope": conf_stats(probs_ins)},
            "threshold_sweep": sweep_results,
            "adversarial_by_intent_t": best_t,
            "adversarial_by_intent":   adv_breakdown,
        }, f, indent=2, ensure_ascii=False)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
