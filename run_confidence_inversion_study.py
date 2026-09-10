"""
run_confidence_inversion_study.py
==================================
Validates the confidence-inversion hypothesis from §5.7.
Downloads MASSIVE ONCE, then runs all three models in-process.

Usage:
    python3 run_confidence_inversion_study.py

Output:
    results/extra/confidence_inversion_comparison.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from config import INTENT_CLASSES, MODELS_DIR
from model import TransformerClassifier
from run_massive_validation import (
    _load_massive_ru,
    MASSIVEDataset,
    MASSIVE_TO_RUINTENT,
    THRESHOLDS,
    run_inference,
)
from transformers import AutoTokenizer

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent / "results" / "extra"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "LaBSE (contrastive)":    Path(MODELS_DIR) / "labse_seed7.pt",
    "MiniLM (contrastive)":   Path(MODELS_DIR) / "minilm_seed7.pt",
    "ruBERT (cross-entropy)": Path(MODELS_DIR) / "rubert_seed7.pt",
}

LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
ID2LABEL  = {i: c for c, i in LABEL2ID.items()}
BATCH     = 64


def load_checkpoint(ckpt_path: Path):
    ckpt     = torch.load(str(ckpt_path), map_location=DEVICE, weights_only=False)
    model_id = ckpt.get("model_id", "DeepPavlov/rubert-base-cased")
    print(f"    backbone: {model_id}")
    model    = TransformerClassifier(model_id).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    tok = AutoTokenizer.from_pretrained(model_id)
    return model, tok


def evaluate_on_massive(model, tok, texts_is, gold_is, texts_oos):
    ds_is  = MASSIVEDataset(texts_is,  tok)
    ds_oos = MASSIVEDataset(texts_oos, tok)
    p_is,  pred_is,  _ = run_inference(model, DataLoader(ds_is,  batch_size=BATCH))
    p_oos, _,        _ = run_inference(model, DataLoader(ds_oos, batch_size=BATCH))

    gold    = np.array(gold_is)
    f1w     = f1_score(gold, pred_is, average="weighted", zero_division=0)
    conf_is = p_is.max(axis=1)
    conf_oos= p_oos.max(axis=1)

    oos_id      = LABEL2ID["OOS"]
    oos_scores  = np.concatenate([p_is[:, oos_id], p_oos[:, oos_id]])
    oos_labels  = np.concatenate([np.zeros(len(p_is)), np.ones(len(p_oos))])
    auroc       = roc_auc_score(oos_labels, oos_scores)

    sweep = []
    for tau in THRESHOLDS:
        esc_is  = float((conf_is  < tau).mean() * 100)
        esc_oos = float((conf_oos < tau).mean() * 100)
        sweep.append({
            "threshold":        tau,
            "inscope_esc_rate": round(esc_is,  2),
            "oos_esc_rate":     round(esc_oos, 2),
        })

    return {"f1_weighted": round(f1w * 100, 2), "auroc": round(auroc, 4), "sweep": sweep}


def gap_at(sweep, tau):
    for row in sweep:
        if abs(row["threshold"] - tau) < 1e-6:
            return round(row["oos_esc_rate"] - row["inscope_esc_rate"], 2)
    return float("nan")


def main():
    print("Loading MASSIVE ru-RU (once) …")
    samples = _load_massive_ru()

    texts_is, gold_is, texts_oos = [], [], []
    for row in samples:
        mapped = MASSIVE_TO_RUINTENT.get(row["intent_str"], "UNKNOWN")
        if mapped is None:
            texts_oos.append(row["utt"])
        elif mapped != "UNKNOWN":
            texts_is.append(row["utt"])
            gold_is.append(LABEL2ID[mapped])

    print(f"  In-scope: {len(texts_is)}  OOS: {len(texts_oos)}\n")

    all_results = {}
    for label, ckpt in MODELS.items():
        if not ckpt.exists():
            print(f"SKIP {label} — checkpoint not found: {ckpt}")
            continue
        cached = RESULTS_DIR / f"massive_{ckpt.stem}.json"
        if cached.exists():
            print(f"[{label}] Using cached result: {cached}")
            with open(cached) as f:
                d = json.load(f)
            sweep = d["threshold_sweep"]
            res = {
                "f1_weighted": d["zero_shot"]["f1_weighted"],
                "auroc":       d["oos_detection"]["auroc"],
                "sweep":       sweep,
            }
        else:
            print(f"[{label}] Running inference …")
            model, tok = load_checkpoint(ckpt)
            res = evaluate_on_massive(model, tok, texts_is, gold_is, texts_oos)
            with open(cached, "w") as f:
                json.dump({
                    "model": str(ckpt),
                    "zero_shot": {"f1_weighted": res["f1_weighted"]},
                    "oos_detection": {"auroc": res["auroc"]},
                    "threshold_sweep": res["sweep"],
                }, f, indent=2)
            print(f"  Saved → {cached}")
        all_results[label] = res

    print("\n" + "=" * 80)
    print("CONFIDENCE INVERSION COMPARISON")
    print("Escalation gap = OOS esc.% − in-scope esc.%   (negative = inversion)")
    print("=" * 80)
    hdr = f"{'Model':<28}" + "".join(f"  τ={t}" for t in THRESHOLDS) + "  AUROC   F1%"
    print(hdr)
    print("-" * len(hdr))

    comparison = {}
    for label, res in all_results.items():
        gaps = {t: gap_at(res["sweep"], t) for t in THRESHOLDS}
        comparison[label] = {
            "gaps":  gaps,
            "auroc": res["auroc"],
            "f1":    res["f1_weighted"],
        }
        gap_str = "".join(f"  {gaps[t]:+6.2f}" for t in THRESHOLDS)
        print(f"{label:<28}{gap_str}  {res['auroc']:.4f}  {res['f1_weighted']:.2f}%")

    out = RESULTS_DIR / "confidence_inversion_comparison.json"
    with open(out, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nComparison saved → {out}")

    print("\nHypothesis:")
    for label, v in comparison.items():
        g = v["gaps"].get(0.8, 0)
        direction = "NEGATIVE (inversion)" if g < 0 else "POSITIVE (normal)"
        print(f"  {label:<28}  gap@0.8={g:+.2f}  → {direction}")


if __name__ == "__main__":
    main()
