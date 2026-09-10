"""
Two-stage hybrid intent router.
Stage 1: CNN-BiLSTM with calibrated confidence.
Stage 2: Ollama LLM fallback when confidence < threshold.
"""

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from config import INTENT_CLASSES, NUM_CLASSES, STAGE1, STAGE2, ROUTER, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import get_datasets
from model import CNNBiLSTMClassifier, TransformerClassifier
from stage2_llm import route_utterance, evaluate_stage2_zero_shot, list_ollama_models

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
ID2LABEL = {i: c for c, i in LABEL2ID.items()}
OOS_ID   = LABEL2ID["OOS"]


def load_stage1(model_path: str, model_id_override: str = None):
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    tau = checkpoint.get("temperature", 1.0)
    model_id = model_id_override or checkpoint.get("model_id")
    if model_id:
        print(f"  Loading TransformerClassifier ({model_id})")
        model = TransformerClassifier(model_id).to(DEVICE)
    else:
        print(f"  Loading CNNBiLSTMClassifier")
        model = CNNBiLSTMClassifier().to(DEVICE)
    model.load_state_dict(checkpoint["state_dict"], strict=False)
    model.temperature.data = torch.tensor([tau])
    model.eval()
    return model


def get_stage1_probs(model, loader: DataLoader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask).cpu()
            all_probs.append(probs)
            all_labels.extend(batch["label"].tolist())
    return torch.cat(all_probs).numpy(), np.array(all_labels)


def run_router(
    stage1_model: CNNBiLSTMClassifier,
    test_records: list[dict],
    test_loader: DataLoader,
    threshold: float,
    stage2_model_name: str,
    verbose: bool = False,
) -> dict:
    stage1_probs, labels = get_stage1_probs(stage1_model, test_loader)
    stage1_preds = stage1_probs.argmax(axis=1)
    stage1_conf  = stage1_probs.max(axis=1)

    preds = []
    stage2_count = 0
    latencies = []

    S1_LATENCY_MS = 9.7  # pre-measured median single-sample Stage-1 latency (training_results.json)
    for i, (rec, prob_row, conf) in enumerate(zip(test_records, stage1_probs, stage1_conf)):
        if conf >= threshold:
            preds.append(stage1_preds[i])
            latencies.append(S1_LATENCY_MS)
        else:
            top3_idx = prob_row.argsort()[-3:][::-1]
            top3_cls = [ID2LABEL[j] for j in top3_idx]
            top3_pr  = [float(prob_row[j]) for j in top3_idx]
            try:
                pred_str, lat = route_utterance(rec["text"], top3_cls, top3_pr, stage2_model_name)
                pred_id = LABEL2ID.get(pred_str, OOS_ID)
                latencies.append(lat)
            except Exception as e:
                pred_id = int(stage1_preds[i])
                latencies.append(S1_LATENCY_MS)
                if verbose:
                    print(f"  Stage2 error: {e}")
            preds.append(pred_id)
            stage2_count += 1

        if verbose and (i + 1) % 50 == 0:
            print(f"  [{threshold}] {i+1}/{len(test_records)}  stage2_rate={stage2_count/(i+1):.1%}")

    preds = np.array(preds)
    labels = np.array(labels)
    stage2_rate = stage2_count / len(test_records)

    oos_labels_bin = (labels == OOS_ID).astype(int)
    oos_preds_bin  = (preds  == OOS_ID).astype(int)

    try:
        auroc = roc_auc_score(oos_labels_bin, stage1_probs[:, OOS_ID])
    except Exception:
        auroc = float("nan")

    oos_fp = int(((preds == OOS_ID) & (labels != OOS_ID)).sum())
    n_in_scope = int((labels != OOS_ID).sum())
    fpr = oos_fp / n_in_scope if n_in_scope else 0.0

    avg_latency = np.mean(latencies)

    return {
        "threshold":    threshold,
        "stage2_model": stage2_model_name,
        "f1_weighted":  round(f1_score(labels, preds, average="weighted", zero_division=0) * 100, 2),
        "f1_macro":     round(f1_score(labels, preds, average="macro",    zero_division=0) * 100, 2),
        "accuracy":     round(accuracy_score(labels, preds) * 100, 2),
        "oos_f1":       round(f1_score(oos_labels_bin, oos_preds_bin, zero_division=0) * 100, 2),
        "oos_auroc":    round(float(auroc), 3),
        "oos_fpr":      round(fpr, 3),
        "stage2_rate":  round(stage2_rate * 100, 1),
        "latency_ms":   round(float(avg_latency), 1),
        "preds":  preds.tolist(),
        "labels": labels.tolist(),
    }


def threshold_sweep(
    stage1_model: CNNBiLSTMClassifier,
    test_records: list[dict],
    test_loader: DataLoader,
    stage2_model_name: str,
    thresholds: list[float] = ROUTER["thresholds"],
) -> list[dict]:
    results = []
    for T in thresholds:
        print(f"  Threshold T={T}...", end=" ", flush=True)
        r = run_router(stage1_model, test_records, test_loader, T, stage2_model_name)
        results.append(r)
        print(f"F1w={r['f1_weighted']}  OOS-F1={r['oos_f1']}  Stage2={r['stage2_rate']}%  lat={r['latency_ms']}ms")
    return results


def llm_fallback_comparison(
    stage1_model: CNNBiLSTMClassifier,
    test_records: list[dict],
    test_loader: DataLoader,
    threshold: float = ROUTER["default_threshold"],
) -> list[dict]:
    available = list_ollama_models()
    print(f"Available Ollama models: {available}")

    results = []
    for name, model_id in STAGE2["models"].items():
        if model_id not in available:
            print(f"  Skipping {model_id} (not available)")
            continue
        print(f"\n  Testing Stage-2: {model_id}")
        r = run_router(stage1_model, test_records, test_loader, threshold, model_id, verbose=True)
        r["model_name"] = name
        results.append(r)
        print(f"  → F1w={r['f1_weighted']}  OOS-F1={r['oos_f1']}  lat={r['latency_ms']}ms")

    return results


def print_table(title: str, rows: list[dict], cols: list[str]):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")
    header = " | ".join(f"{c:>12}" for c in cols)
    print(header)
    print("-" * len(header))
    for row in rows:
        vals = " | ".join(f"{str(row.get(c, '-')):>12}" for c in cols)
        print(vals)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1_path", default=None, help="Path to Stage-1 .pt file")
    parser.add_argument("--stage1_model_id", default=None,
                        help="HuggingFace model ID for TransformerClassifier checkpoints that "
                             "predate the model_id field (e.g. DeepPavlov/rubert-base-cased)")
    parser.add_argument("--stage2_model", default=ROUTER["default_stage2"])
    parser.add_argument("--threshold", type=float, default=ROUTER["default_threshold"])
    parser.add_argument("--sweep", action="store_true", help="Run threshold sweep (Table VIII)")
    parser.add_argument("--compare_llms", action="store_true", help="Compare all LLMs (Table XII)")
    parser.add_argument("--zero_shot", action="store_true", help="Evaluate LLM zero-shot baselines")
    parser.add_argument("--data_dir", default=DATA_DIR)
    args = parser.parse_args()

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    stage1_bert = args.stage1_model_id or STAGE1["bert_model"]
    tokenizer = AutoTokenizer.from_pretrained(stage1_bert)
    _, _, test_ds = get_datasets(tokenizer, STAGE1["max_len"], args.data_dir)

    from dataset import load_split
    test_records = load_split("test", args.data_dir)
    test_loader  = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    if args.stage1_path is None:
        model_files = sorted(Path(MODELS_DIR).glob("cnn_bilstm_seed*.pt"))
        if not model_files:
            print("No trained CNN-BiLSTM found. Run: python train.py --model cnn_bilstm")
            return
        args.stage1_path = str(model_files[0])

    print(f"Loading Stage-1 from {args.stage1_path}")
    stage1 = load_stage1(args.stage1_path, model_id_override=args.stage1_model_id)

    all_results = {}

    if args.sweep:
        print("\n=== Threshold Sweep (Table VIII) ===")
        sweep_res = threshold_sweep(stage1, test_records, test_loader, args.stage2_model)
        all_results["threshold_sweep"] = sweep_res
        print_table(
            "Table VIII: Router Threshold Sweep",
            sweep_res,
            ["threshold", "f1_weighted", "oos_f1", "stage2_rate", "latency_ms"],
        )

    if args.compare_llms:
        print("\n=== LLM Fallback Comparison (Table XII) ===")
        llm_res = llm_fallback_comparison(stage1, test_records, test_loader, args.threshold)
        all_results["llm_comparison"] = llm_res
        print_table(
            "Table XII: Stage-2 LLM Comparison",
            llm_res,
            ["model_name", "f1_weighted", "oos_f1", "latency_ms"],
        )

    if args.zero_shot:
        print("\n=== Zero-shot LLM Baselines ===")
        available = list_ollama_models()
        zs_results = []
        for name, model_id in STAGE2["models"].items():
            if model_id not in available:
                continue
            print(f"  Zero-shot: {model_id}")
            r = evaluate_stage2_zero_shot(test_records, model_id, verbose=True)
            r["model"] = model_id
            zs_results.append(r)
            print(f"  → F1w={r['f1_weighted']}  OOS-F1={r['oos_f1']}  lat={r['latency_ms']}ms")
        all_results["zero_shot"] = zs_results

    if not (args.sweep or args.compare_llms or args.zero_shot):
        print(f"\n=== Running router at T={args.threshold} with {args.stage2_model} ===")
        r = run_router(stage1, test_records, test_loader, args.threshold, args.stage2_model, verbose=True)
        all_results["single_run"] = r
        print(f"\nResult: F1w={r['f1_weighted']}  OOS-F1={r['oos_f1']}  "
              f"Stage2={r['stage2_rate']}%  lat={r['latency_ms']}ms")

    out = Path(RESULTS_DIR) / "router_results.json"
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out}")


if __name__ == "__main__":
    main()
