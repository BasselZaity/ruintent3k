"""
Re-runs all cascade experiments using LaBSE (the best multi-seed model)
as stage-1 instead of ruBERT.  Uses seed 7 (98.14%, closest to 5-seed mean 98.29%).

Steps performed:
  1. Evaluate all 5 LaBSE seeds → pick closest to 5-seed mean → use for both experiments
  2. Re-run threshold sweep  → results/escalation_curve.json
  3. Re-run cascade OOS recovery → results/extra/cascade_oos_recovery.json
  4. Re-run MASSIVE validation → results/extra/massive_validation.json

Usage:
    cd experiments/
    python run_reproducible_cascade.py
    python run_reproducible_cascade.py --dry_run   # print selected seeds only, no LLM calls
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, roc_auc_score

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    INTENT_CLASSES, IN_SCOPE_CLASSES, NUM_CLASSES,
    STAGE1, BASELINES, ROUTER, MODELS_DIR, RESULTS_DIR, DATA_DIR,
)
from dataset import get_datasets, load_split, load_oos_combined, IntentDataset
from model import TransformerClassifier, CNNBiLSTMClassifier

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps"  if torch.backends.mps.is_available() else
    "cpu"
)
print(f"Device: {DEVICE}")

LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
OOS_ID   = LABEL2ID["OOS"]
SEEDS    = STAGE1["seeds"]


# ── helpers ──────────────────────────────────────────────────────────────────

def load_pt(path: str, model_id: str = None):
    ckpt  = torch.load(path, map_location=DEVICE, weights_only=False)
    state = ckpt["state_dict"]
    mid   = model_id or ckpt.get("model_id") or STAGE1["bert_model"]

    is_cnn = any(k.startswith("convs.") or k.startswith("bilstm.") for k in state)
    if is_cnn:
        model = CNNBiLSTMClassifier().to(DEVICE)
    else:
        model = TransformerClassifier(mid).to(DEVICE)

    model.load_state_dict(state, strict=False)
    tau = ckpt.get("temperature", 1.0)
    model.temperature.data = torch.tensor([tau]).to(DEVICE)
    model.eval()
    return model, tau


def get_probs(model, loader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            p    = model.predict_proba(ids, mask).cpu().numpy()
            all_probs.append(p)
            all_labels.extend(batch["label"].tolist())
    return np.concatenate(all_probs), np.array(all_labels)


def eval_f1(model, loader):
    probs, labels = get_probs(model, loader)
    preds = probs.argmax(axis=1)
    return round(f1_score(labels, preds, average="weighted", zero_division=0) * 100, 2)


def pick_median_seed(prefix: str, model_id: str, known_mean: float) -> Tuple[int, float, str]:
    """Evaluate all 5 seeds, return (best_seed, best_f1, best_path)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    _, _, test_ds = get_datasets(tokenizer, STAGE1["max_len"], DATA_DIR)
    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    results = {}
    for seed in SEEDS:
        path = Path(MODELS_DIR) / f"{prefix}_seed{seed}.pt"
        if not path.exists():
            print(f"  [warn] {path} not found — skipping seed {seed}")
            continue
        model, _ = load_pt(str(path), model_id)
        f1 = eval_f1(model, loader)
        results[seed] = f1
        print(f"  {prefix} seed {seed}: {f1:.2f}%  (target mean {known_mean:.2f}%)")

    best_seed = min(results, key=lambda s: abs(results[s] - known_mean))
    best_f1   = results[best_seed]
    best_path = str(Path(MODELS_DIR) / f"{prefix}_seed{best_seed}.pt")
    print(f"  → selected seed {best_seed} ({best_f1:.2f}%, Δ={abs(best_f1-known_mean):.2f}pp from mean)\n")
    return best_seed, best_f1, best_path


# ── step 1 & 2: select seeds ─────────────────────────────────────────────────

def select_seeds():
    print("=" * 60)
    print("Step 1: Select median LaBSE seed (stage-1 for all cascade experiments)")
    print("=" * 60)
    # LaBSE 5-seed mean = 98.29%; seed 7 (98.14%) is closest to mean (Δ=0.15pp)
    labse_mean = 98.29
    labse_seed, labse_f1, labse_path = pick_median_seed(
        "labse", BASELINES["labse"], labse_mean
    )

    print("=" * 60)
    print("Step 2: LaBSE is also used as stage-1 for OOS recovery")
    print("=" * 60)
    # Same checkpoint for both experiments — no separate Stage1 protocol for LaBSE
    print(f"  Using same LaBSE seed {labse_seed} checkpoint for OOS recovery.\n")
    stage1_path = labse_path
    stage1_f1   = labse_f1

    return labse_path, labse_f1, stage1_path, stage1_f1


# ── step 3: threshold sweep ───────────────────────────────────────────────────

def run_threshold_sweep(rubert_path: str, rubert_f1: float, dry_run: bool):
    print("=" * 60)
    print("Step 2: Threshold sweep (stage-1=LaBSE median seed)")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(BASELINES["labse"])
    _, _, test_ds = get_datasets(tokenizer, STAGE1["max_len"], DATA_DIR)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    test_records = load_split("test", DATA_DIR)

    model, tau = load_pt(rubert_path, BASELINES["labse"])
    probs, labels = get_probs(model, test_loader)
    conf = probs.max(axis=1)

    stage2_url   = "http://localhost:11434/api/generate"
    stage2_model = "qwen3:14b"

    rows = []
    for threshold in ROUTER["thresholds"]:
        escalate_mask = conf < threshold
        n_esc = int(escalate_mask.sum())
        esc_rate = round(n_esc / len(labels) * 100, 1)

        final_preds = probs.argmax(axis=1).copy()

        if n_esc > 0 and not dry_run:
            t0 = time.perf_counter()
            for i, rec in enumerate(test_records):
                if not escalate_mask[i]:
                    continue
                llm_label = call_llm(rec["text"], stage2_url, stage2_model)
                if llm_label and llm_label in LABEL2ID:
                    final_preds[i] = LABEL2ID[llm_label]
            llm_ms = (time.perf_counter() - t0) / n_esc * 1000 if n_esc else 0
        else:
            llm_ms = 2857.0

        stage1_ms = latency_ms(model, test_loader)
        e2e_ms    = (1 - esc_rate/100) * stage1_ms + (esc_rate/100) * (stage1_ms + llm_ms)

        f1_w  = f1_score(labels, final_preds, average="weighted", zero_division=0) * 100
        oos_f1 = f1_score(
            (labels == OOS_ID).astype(int),
            (final_preds == OOS_ID).astype(int),
            zero_division=0,
        ) * 100

        row = {
            "threshold":   threshold,
            "stage2_rate": esc_rate,
            "f1_weighted": round(f1_w, 2),
            "oos_f1":      round(oos_f1, 2),
            "latency_ms":  round(e2e_ms, 1),
        }
        rows.append(row)
        print(f"  τ={threshold}  esc={esc_rate}%  F1w={f1_w:.2f}%  OOS-F1={oos_f1:.2f}%  lat={e2e_ms:.1f}ms")

    out = Path(RESULTS_DIR) / "escalation_curve.json"
    with open(out, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"  → saved {out}\n")
    return rows


def latency_ms(model, loader):
    model.eval()
    t0 = time.perf_counter()
    n = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            model.predict_proba(ids, mask)
            n += len(batch["label"])
    return (time.perf_counter() - t0) / n * 1000


def call_llm(text: str, url: str, model: str) -> Optional[str]:
    import requests
    system = (
        "Classify the following Russian utterance into exactly one of these intents: "
        + ", ".join(INTENT_CLASSES)
        + ". Reply with JSON: {\"intent\": \"<label>\"}"
    )
    payload = {
        "model": model,
        "prompt": f"<|system|>{system}<|user|>{text}<|assistant|>",
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 50},
    }
    try:
        r = requests.post(url, json=payload, timeout=120)
        r.raise_for_status()
        raw = r.json().get("response", "")
        m = re.search(r'"intent"\s*:\s*"([^"]+)"', raw)
        return m.group(1).strip() if m else None
    except Exception as e:
        print(f"    [LLM err] {e}")
        return None


# ── step 4: OOS cascade recovery ─────────────────────────────────────────────

def run_cascade_oos(stage1_path: str, stage1_f1: float, dry_run: bool):
    print("=" * 60)
    print("Step 3: OOS cascade recovery (stage-1=LaBSE median seed)")
    print("=" * 60)

    import subprocess
    cmd = [
        sys.executable, str(SCRIPT_DIR / "run_cascade_oos.py"),
        "--model_path", stage1_path,
        "--threshold", "0.2",
        "--stage2_model", "qwen3:14b",
    ]
    if dry_run:
        print(f"  [dry_run] would run: {' '.join(cmd)}\n")
        return
    print(f"  Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print()


# ── step 5: MASSIVE validation ───────────────────────────────────────────────

def run_massive(rubert_path: str, dry_run: bool):
    print("=" * 60)
    print("Step 4: MASSIVE zero-shot validation (LaBSE median seed)")
    print("=" * 60)

    import subprocess
    cmd = [
        sys.executable, str(SCRIPT_DIR / "run_massive_validation.py"),
        "--model_path", rubert_path,
    ]
    if dry_run:
        print(f"  [dry_run] would run: {' '.join(cmd)}\n")
        return
    print(f"  Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    print()


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true",
                        help="Select seeds and print plan; skip LLM calls")
    args = parser.parse_args()

    os.chdir(str(SCRIPT_DIR))
    Path(RESULTS_DIR).mkdir(exist_ok=True)
    (Path(RESULTS_DIR) / "extra").mkdir(exist_ok=True)

    rubert_path, rubert_f1, stage1_path, stage1_f1 = select_seeds()

    summary = {
        "labse_for_threshold_sweep": {"path": rubert_path, "f1": rubert_f1},
        "labse_for_oos_recovery":    {"path": stage1_path, "f1": stage1_f1},
    }
    print("\nSeed selection summary:")
    print(json.dumps(summary, indent=2))

    if args.dry_run:
        print("\n[dry_run] stopping before LLM calls.")
        return

    run_threshold_sweep(rubert_path, rubert_f1, dry_run=False)
    run_cascade_oos(stage1_path, stage1_f1, dry_run=False)
    run_massive(rubert_path, dry_run=False)

    print("=" * 60)
    print("All cascade experiments complete.")
    print("Update the paper build script with new results from:")
    print(f"  {RESULTS_DIR}/escalation_curve.json")
    print(f"  {RESULTS_DIR}/extra/cascade_oos_recovery.json")
    print(f"  {RESULTS_DIR}/extra/massive_validation.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
