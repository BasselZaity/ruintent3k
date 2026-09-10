"""
run_extra_experiments.py
========================
Master script for 6 supplementary experiments.

Usage (run once, produces everything):
    python run_extra_experiments.py --stage2_model qwen3:14b

To skip experiments that already finished:
    python run_extra_experiments.py --stage2_model qwen3:14b \\
        --skip_learning_curve --skip_arch_ablation

Outputs → results/extra/
  1. confusion_matrix.png          (from existing router_results.json — no training)
  2. escalation_curve.png          (from existing router_results.json — no training)
  3. calibration_ece.json + calibration_plot.png   (loads saved model, no training)
  4. learning_curve.json + learning_curve.png       (trains CNN-BiLSTM on 4 fractions)
  5. arch_ablation.json + arch_ablation.png         (trains CNN-only / BiLSTM-only / full)
  6. ablation_fixed.json                            (re-runs Stage-2 prompt ablation, fixed parser)
"""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn as nn
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    confusion_matrix,
)
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import (
    INTENT_CLASSES, NUM_CLASSES, STAGE1,
    DATA_DIR, MODELS_DIR, RESULTS_DIR,
)
from dataset import get_datasets, load_split
from model import CNNBiLSTMClassifier, TransformerClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXTRA_DIR = Path(RESULTS_DIR) / "extra"
LABEL2ID = {c: i for i, c in enumerate(INTENT_CLASSES)}
ID2LABEL  = {i: c for c, i in LABEL2ID.items()}
OOS_ID    = LABEL2ID["OOS"]

OLLAMA_URL = "http://localhost:11434/api/generate"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    print(f"  Saved → {path}")


def load_stage1_model(model_path: str):
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    tau  = ckpt.get("temperature", 1.0)
    model_id = ckpt.get("model_id")
    if model_id:
        m = TransformerClassifier(model_id).to(DEVICE)
    else:
        m = CNNBiLSTMClassifier().to(DEVICE)
    m.load_state_dict(ckpt["state_dict"], strict=False)
    m.temperature.data = torch.tensor([tau])
    m.eval()
    return m


def get_probs_and_labels(model, loader):
    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask).cpu()
            all_probs.append(probs)
            all_labels.extend(batch["label"].tolist())
    return torch.cat(all_probs).numpy(), np.array(all_labels)


def quick_train(model, train_loader, val_loader, phases, is_cnn_bilstm=False, patience=5):
    """Compact trainer used by learning curve and arch ablation."""
    criterion = nn.CrossEntropyLoss()
    best_val_f1, best_state, patience_count = 0.0, None, 0

    for phase_idx, phase in enumerate(phases):
        if phase_idx == 0:
            model.freeze_bert()
        elif phase_idx == 1:
            model.unfreeze_bert_top_n(phase.get("unfreeze", 2))
        else:
            model.unfreeze_bert_all()

        bert_ids = {id(p) for p in model.bert.parameters()}
        bert_p   = [p for p in model.bert.parameters() if p.requires_grad]
        head_p   = [p for p in model.parameters() if id(p) not in bert_ids]
        groups   = []
        if bert_p:
            groups.append({"params": bert_p, "lr": phase["lr_bert"]})
        if head_p:
            groups.append({"params": head_p, "lr": phase["lr_head"]})

        optimizer  = torch.optim.AdamW(groups, weight_decay=1e-2)
        total_steps = phase["epochs"] * len(train_loader)
        scheduler  = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
        )

        for epoch in range(phase["epochs"]):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad()
                ids  = batch["input_ids"].to(DEVICE)
                mask = batch["attention_mask"].to(DEVICE)
                lbls = batch["label"].to(DEVICE)
                logits = model(ids, mask)
                loss = criterion(logits, lbls)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            model.eval()
            val_preds, val_labels = [], []
            with torch.no_grad():
                for batch in val_loader:
                    ids  = batch["input_ids"].to(DEVICE)
                    mask = batch["attention_mask"].to(DEVICE)
                    p = model(ids, mask).argmax(-1).cpu().tolist()
                    val_preds.extend(p)
                    val_labels.extend(batch["label"].tolist())
            val_f1 = f1_score(val_labels, val_preds, average="weighted", zero_division=0) * 100
            print(f"    Phase{phase_idx+1} Ep{epoch+1:02d}  val_F1={val_f1:.2f}")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= patience:
                    print(f"    Early stop phase {phase_idx+1}")
                    break

    model.load_state_dict(best_state)
    model.to(DEVICE)
    return model


def calibrate(model, val_loader):
    model.eval()
    logits_list, labels_list = [], []
    with torch.no_grad():
        for batch in val_loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            logits_list.append(model(ids, mask, calibrate=False).cpu())
            labels_list.append(batch["label"])
    logits_all = torch.cat(logits_list)
    labels_all = torch.cat(labels_list)
    nll = nn.CrossEntropyLoss()
    T   = nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([T], lr=0.01, max_iter=100)
    def closure():
        opt.zero_grad()
        loss = nll(logits_all / T.clamp(min=1e-3), labels_all)
        loss.backward()
        return loss
    opt.step(closure)
    model.temperature.data = torch.tensor([T.item()])
    return T.item()


def evaluate_loader(model, loader):
    model.eval()
    preds, labels = [], []
    t0 = time.perf_counter()
    n  = 0
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask)
            p = probs.argmax(-1).cpu().tolist()
            preds.extend(p)
            labels.extend(batch["label"].tolist())
            n += len(p)
    lat = (time.perf_counter() - t0) / n * 1000
    f1w = f1_score(labels, preds, average="weighted", zero_division=0) * 100
    oos_f1 = f1_score(
        [1 if l == OOS_ID else 0 for l in labels],
        [1 if p == OOS_ID else 0 for p in preds],
        zero_division=0
    ) * 100
    return {
        "f1_weighted": round(f1w, 2),
        "oos_f1":      round(oos_f1, 2),
        "latency_ms":  round(lat, 1),
        "preds":  preds,
        "labels": labels,
    }


# ──────────────────────────────────────────────────────────────────────────────
# EXP 1 — Confusion Matrix
# ──────────────────────────────────────────────────────────────────────────────

def exp_confusion_matrix():
    print("\n" + "="*60)
    print("EXP 1 — Confusion Matrix")
    print("="*60)

    router_path = Path(RESULTS_DIR) / "router_results.json"
    if not router_path.exists():
        print("  router_results.json not found — skipping.")
        return

    with open(router_path) as f:
        router = json.load(f)

    sweep = router.get("threshold_sweep", [])
    best  = next((r for r in sweep if r["threshold"] == 0.5), sweep[0] if sweep else None)
    if best is None:
        print("  No threshold_sweep data found — skipping.")
        return

    preds  = best["preds"]
    labels = best["labels"]
    cm     = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(NUM_CLASSES))
        ax.set_yticks(range(NUM_CLASSES))
        short = [c[:7] for c in INTENT_CLASSES]
        ax.set_xticklabels(short, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(short, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion Matrix (Router T=0.5)")

        thresh = cm.max() / 2
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, str(cm[i, j]),
                        ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        out = EXTRA_DIR / "confusion_matrix.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Saved → {out}")
    except ImportError:
        print("  matplotlib not installed — saving raw matrix to JSON.")

    save_json({"labels": INTENT_CLASSES, "matrix": cm.tolist()},
              EXTRA_DIR / "confusion_matrix.json")


# ──────────────────────────────────────────────────────────────────────────────
# EXP 2 — Escalation Rate vs Accuracy Curve
# ──────────────────────────────────────────────────────────────────────────────

def exp_escalation_curve():
    print("\n" + "="*60)
    print("EXP 2 — Escalation Rate vs Accuracy Curve")
    print("="*60)

    router_path = Path(RESULTS_DIR) / "router_results.json"
    if not router_path.exists():
        print("  router_results.json not found — skipping.")
        return

    with open(router_path) as f:
        router = json.load(f)

    sweep = router.get("threshold_sweep", [])
    if not sweep:
        print("  No threshold_sweep data — skipping.")
        return

    rows = [
        {
            "threshold":   r["threshold"],
            "stage2_rate": r["stage2_rate"],
            "f1_weighted": r["f1_weighted"],
            "oos_f1":      r["oos_f1"],
            "latency_ms":  r["latency_ms"],
        }
        for r in sweep
    ]
    save_json(rows, EXTRA_DIR / "escalation_curve.json")

    print(f"  {'T':>6}  {'Esc%':>6}  {'F1w':>7}  {'OOS-F1':>8}  {'Lat(ms)':>9}")
    print("  " + "-"*42)
    for r in rows:
        print(f"  {r['threshold']:>6.2f}  {r['stage2_rate']:>6.1f}  "
              f"{r['f1_weighted']:>7.2f}  {r['oos_f1']:>8.2f}  {r['latency_ms']:>9.1f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        thresholds   = [r["threshold"]   for r in rows]
        stage2_rates = [r["stage2_rate"] for r in rows]
        f1s          = [r["f1_weighted"] for r in rows]
        lats         = [r["latency_ms"]  for r in rows]

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax2 = ax1.twinx()
        ax3 = ax1.twinx()
        ax3.spines["right"].set_position(("axes", 1.12))

        l1, = ax1.plot(stage2_rates, f1s,   "b-o", label="F1w (%)")
        l2, = ax2.plot(stage2_rates, lats,  "r--s", label="Latency (ms)")
        ax1.set_xlabel("Stage-2 Escalation Rate (%)")
        ax1.set_ylabel("F1 Weighted (%)", color="b")
        ax2.set_ylabel("Avg Latency (ms)", color="r")
        ax1.set_title("Router: Escalation Rate vs. F1 / Latency")

        for i, t in enumerate(thresholds):
            ax1.annotate(f"T={t}", (stage2_rates[i], f1s[i]),
                         textcoords="offset points", xytext=(4, 4), fontsize=7)

        lines = [l1, l2]
        ax1.legend(lines, [l.get_label() for l in lines], loc="lower right")
        plt.tight_layout()
        out = EXTRA_DIR / "escalation_curve.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Saved → {out}")
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# EXP 3 — Confidence Calibration (ECE)
# ──────────────────────────────────────────────────────────────────────────────

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correctness = (predictions == labels).astype(float)

    bins    = np.linspace(0.0, 1.0, n_bins + 1)
    ece     = 0.0
    records = []

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        acc  = correctness[mask].mean()
        conf = confidences[mask].mean()
        n    = int(mask.sum())
        ece += (n / len(labels)) * abs(acc - conf)
        records.append({"bin_lo": float(lo), "bin_hi": float(hi), "acc": float(acc), "conf": float(conf), "n": n})

    return {"ece": round(float(ece) * 100, 3), "bins": records}


def exp_calibration(seed: int = 42):
    print("\n" + "="*60)
    print("EXP 3 — Confidence Calibration (ECE)")
    print("="*60)

    model_path = Path(MODELS_DIR) / f"cnn_bilstm_seed{seed}.pt"
    if not model_path.exists():
        model_path = next(Path(MODELS_DIR).glob("cnn_bilstm_seed*.pt"), None)
    if model_path is None:
        print("  No CNN-BiLSTM checkpoint found — skipping.")
        return

    print(f"  Loading {model_path}")
    model = load_stage1_model(str(model_path))

    tokenizer = AutoTokenizer.from_pretrained(STAGE1["bert_model"])
    _, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"])
    val_loader  = DataLoader(val_ds,  batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    print("  Computing ECE (before calibration)...")
    ckpt = torch.load(str(model_path), map_location=DEVICE, weights_only=False)
    model.temperature.data = torch.tensor([1.0])
    probs_uncal, labels = get_probs_and_labels(model, test_loader)
    ece_before = compute_ece(probs_uncal, labels)

    print("  Computing ECE (after temperature calibration)...")
    tau = ckpt.get("temperature", 1.0)
    model.temperature.data = torch.tensor([tau])
    probs_cal, _ = get_probs_and_labels(model, test_loader)
    ece_after = compute_ece(probs_cal, labels)

    print(f"  ECE before calibration: {ece_before['ece']:.3f}%")
    print(f"  ECE after  calibration: {ece_after['ece']:.3f}%  (τ={tau:.4f})")

    result = {
        "temperature": tau,
        "ece_before": ece_before,
        "ece_after":  ece_after,
    }
    save_json(result, EXTRA_DIR / "calibration_ece.json")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, ece_data, title in zip(
            axes,
            [ece_before, ece_after],
            [f"Before calibration\nECE={ece_before['ece']:.2f}%",
             f"After calibration (τ={tau:.3f})\nECE={ece_after['ece']:.2f}%"]
        ):
            confs = [b["conf"] for b in ece_data["bins"]]
            accs  = [b["acc"]  for b in ece_data["bins"]]
            ns    = [b["n"]    for b in ece_data["bins"]]
            widths = [b["bin_hi"] - b["bin_lo"] for b in ece_data["bins"]]
            ax.bar(confs, accs, width=widths, alpha=0.6, label="Accuracy", align="center")
            ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
            ax.set_xlabel("Confidence")
            ax.set_ylabel("Accuracy")
            ax.set_title(title)
            ax.legend()
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

        plt.tight_layout()
        out = EXTRA_DIR / "calibration_plot.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Saved → {out}")
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# EXP 4 — Learning Curve
# ──────────────────────────────────────────────────────────────────────────────

def exp_learning_curve(seed: int = 42, fractions=(0.1, 0.25, 0.5, 0.75, 1.0)):
    print("\n" + "="*60)
    print("EXP 4 — Learning Curve")
    print("="*60)

    torch.manual_seed(seed)
    np.random.seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(STAGE1["bert_model"])
    train_ds, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"])
    val_loader  = DataLoader(val_ds,  batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    results = []
    for frac in fractions:
        n = max(1, int(len(train_ds) * frac))
        indices = np.random.choice(len(train_ds), n, replace=False).tolist()
        subset  = Subset(train_ds, indices)
        train_loader = DataLoader(subset, batch_size=STAGE1["batch_size"], shuffle=True, num_workers=0)

        print(f"\n  Fraction {frac:.0%}  ({n} samples)")
        model = CNNBiLSTMClassifier().to(DEVICE)
        model = quick_train(model, train_loader, val_loader, STAGE1["phases"],
                            is_cnn_bilstm=True, patience=STAGE1["patience"])
        calibrate(model, val_loader)
        res = evaluate_loader(model, test_loader)
        row = {
            "fraction":    frac,
            "n_train":     n,
            "f1_weighted": res["f1_weighted"],
            "oos_f1":      res["oos_f1"],
            "latency_ms":  res["latency_ms"],
        }
        results.append(row)
        print(f"  → F1w={res['f1_weighted']}  OOS-F1={res['oos_f1']}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    save_json(results, EXTRA_DIR / "learning_curve.json")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        ns  = [r["n_train"]     for r in results]
        f1s = [r["f1_weighted"] for r in results]
        oos = [r["oos_f1"]      for r in results]

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(ns, f1s, "b-o", label="F1 Weighted")
        ax.plot(ns, oos, "r--s", label="OOS F1")
        ax.set_xlabel("Training samples")
        ax.set_ylabel("F1 (%)")
        ax.set_title("CNN-BiLSTM Learning Curve")
        ax.legend()
        ax.grid(True, alpha=0.3)

        for r in results:
            ax.annotate(f"{r['f1_weighted']:.1f}",
                        (r["n_train"], r["f1_weighted"]),
                        textcoords="offset points", xytext=(4, 4), fontsize=8)

        plt.tight_layout()
        out = EXTRA_DIR / "learning_curve.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Saved → {out}")
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# EXP 5 — Stage-1 Architecture Ablation (CNN-only / BiLSTM-only / Full)
# ──────────────────────────────────────────────────────────────────────────────

class CNNOnlyClassifier(nn.Module):
    """ruBERT + CNN branch only (no BiLSTM)."""

    def __init__(self):
        super().__init__()
        bert_name     = STAGE1["bert_model"]
        cnn_channels  = STAGE1["cnn_channels"]
        cnn_kernels   = STAGE1["cnn_kernels"]
        dropout       = STAGE1["dropout"]

        self.bert = AutoModel.from_pretrained(bert_name)
        bert_dim  = self.bert.config.hidden_size

        self.convs = nn.ModuleList([
            nn.Conv1d(bert_dim, cnn_channels, kernel_size=k, padding=k // 2)
            for k in cnn_kernels
        ])
        cnn_out_dim = cnn_channels * len(cnn_kernels)

        self.head = nn.Sequential(
            nn.Linear(cnn_out_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        self.dropout     = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones(1))

    def encode(self, input_ids, attention_mask):
        H = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = H.transpose(1, 2)
        feats = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        return self.dropout(torch.cat(feats, dim=1))

    def forward(self, input_ids, attention_mask, calibrate: bool = False):
        logits = self.head(self.encode(input_ids, attention_mask))
        if calibrate:
            logits = logits / self.temperature.clamp(min=1e-3)
        return logits

    def predict_proba(self, input_ids, attention_mask):
        return torch.softmax(self.forward(input_ids, attention_mask, calibrate=True), dim=-1)

    def freeze_bert(self):
        for p in self.bert.parameters():
            p.requires_grad = False

    def unfreeze_bert_top_n(self, n):
        for p in self.bert.parameters():
            p.requires_grad = False
        for layer in self.bert.encoder.layer[-n:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.bert.pooler.parameters():
            p.requires_grad = True

    def unfreeze_bert_all(self):
        for p in self.bert.parameters():
            p.requires_grad = True


class BiLSTMOnlyClassifier(nn.Module):
    """ruBERT + BiLSTM branch only (no CNN)."""

    def __init__(self):
        super().__init__()
        bert_name   = STAGE1["bert_model"]
        lstm_hidden = STAGE1["lstm_hidden"]
        lstm_layers = STAGE1["lstm_layers"]
        dropout     = STAGE1["dropout"]

        self.bert = AutoModel.from_pretrained(bert_name)

        self.bilstm = nn.LSTM(
            self.bert.config.hidden_size,
            lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )
        lstm_out_dim = lstm_hidden * 2

        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )
        self.dropout     = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.ones(1))

    def encode(self, input_ids, attention_mask):
        H = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        _, (hn, _) = self.bilstm(H)
        f = torch.cat([hn[-2], hn[-1]], dim=1)
        return self.dropout(f)

    def forward(self, input_ids, attention_mask, calibrate: bool = False):
        logits = self.head(self.encode(input_ids, attention_mask))
        if calibrate:
            logits = logits / self.temperature.clamp(min=1e-3)
        return logits

    def predict_proba(self, input_ids, attention_mask):
        return torch.softmax(self.forward(input_ids, attention_mask, calibrate=True), dim=-1)

    def freeze_bert(self):
        for p in self.bert.parameters():
            p.requires_grad = False

    def unfreeze_bert_top_n(self, n):
        for p in self.bert.parameters():
            p.requires_grad = False
        for layer in self.bert.encoder.layer[-n:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.bert.pooler.parameters():
            p.requires_grad = True

    def unfreeze_bert_all(self):
        for p in self.bert.parameters():
            p.requires_grad = True


def _train_arch_variant(model, train_loader, val_loader, test_loader, label: str, seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"\n  Variant: {label}")
    model = quick_train(model, train_loader, val_loader, STAGE1["phases"],
                        is_cnn_bilstm=True, patience=STAGE1["patience"])
    calibrate(model, val_loader)
    res = evaluate_loader(model, test_loader)
    print(f"  → F1w={res['f1_weighted']}  OOS-F1={res['oos_f1']}  lat={res['latency_ms']}ms")
    return res


def exp_arch_ablation(seed: int = 42):
    print("\n" + "="*60)
    print("EXP 5 — Stage-1 Architecture Ablation")
    print("="*60)

    tokenizer = AutoTokenizer.from_pretrained(STAGE1["bert_model"])
    train_ds, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"])
    train_loader = DataLoader(train_ds, batch_size=STAGE1["batch_size"], shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=64,                   shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=64,                   shuffle=False, num_workers=0)

    results = []

    cnn_only_res = _train_arch_variant(
        CNNOnlyClassifier().to(DEVICE),
        train_loader, val_loader, test_loader, "CNN-only", seed
    )
    results.append({"variant": "CNN-only", **cnn_only_res})

    bilstm_only_res = _train_arch_variant(
        BiLSTMOnlyClassifier().to(DEVICE),
        train_loader, val_loader, test_loader, "BiLSTM-only", seed
    )
    results.append({"variant": "BiLSTM-only", **bilstm_only_res})

    full_model_path = Path(MODELS_DIR) / f"cnn_bilstm_seed{seed}.pt"
    if full_model_path.exists():
        print(f"\n  Variant: CNN+BiLSTM (loading saved seed {seed})")
        model = load_stage1_model(str(full_model_path))
        full_res = evaluate_loader(model, test_loader)
        print(f"  → F1w={full_res['f1_weighted']}  OOS-F1={full_res['oos_f1']}  lat={full_res['latency_ms']}ms")
    else:
        print(f"\n  Variant: CNN+BiLSTM (training from scratch, seed {seed})")
        full_res = _train_arch_variant(
            CNNBiLSTMClassifier().to(DEVICE),
            train_loader, val_loader, test_loader, "CNN+BiLSTM", seed
        )
    results.append({"variant": "CNN+BiLSTM (full)", **full_res})

    save_json(results, EXTRA_DIR / "arch_ablation.json")

    print(f"\n  {'Variant':<22} {'F1w':>7} {'OOS-F1':>8} {'Lat(ms)':>9}")
    print("  " + "-"*50)
    for r in results:
        print(f"  {r['variant']:<22} {r['f1_weighted']:>7.2f} {r['oos_f1']:>8.2f} {r['latency_ms']:>9.1f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        variants = [r["variant"] for r in results]
        f1s      = [r["f1_weighted"] for r in results]
        oos      = [r["oos_f1"]      for r in results]
        x        = np.arange(len(variants))
        width    = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        b1 = ax.bar(x - width/2, f1s, width, label="F1 Weighted")
        b2 = ax.bar(x + width/2, oos, width, label="OOS F1")
        ax.set_xticks(x)
        ax.set_xticklabels(variants)
        ax.set_ylabel("F1 (%)")
        ax.set_title("Stage-1 Architecture Ablation")
        ax.legend()
        ax.set_ylim(min(min(f1s), min(oos)) - 5, 102)

        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)

        plt.tight_layout()
        out = EXTRA_DIR / "arch_ablation.png"
        plt.savefig(out, dpi=150)
        plt.close()
        print(f"  Saved → {out}")
    except ImportError:
        pass


# ──────────────────────────────────────────────────────────────────────────────
# EXP 6 — Fixed Stage-2 Prompt Ablation
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Ты — система распознавания намерений для русскоязычного голосового ассистента.

Доступные классы намерений (названия классов — на английском):
- BookOrOrder: бронирование, заказ такси, столика, билетов, доставки
- SetReminder: напоминание, будильник, таймер
- GetInformation: запрос погоды, новостей, фактов, курса валют
- SmartHomeControl: управление умным домом (свет, температура, шторы)
- Navigation: маршруты, адреса, пробки, расстояния
- PlayMedia: музыка, подкасты, видео, радио
- CheckStatus: статус заказа, рейса, баланса, посылки
- Communication: звонки, сообщения, письма
- OOS: запрос вне области ассистента

Правила ответа:
- Ответь ТОЛЬКО английским названием класса из списка выше (одним словом, без перевода)
- Например: BookOrOrder, Navigation, PlayMedia, OOS — и ничего больше
- Если запрос не подходит ни к одному классу — ответь: OOS
- Никаких объяснений, никакого перевода, только английское название класса"""

PROMPT_WITH_HINTS = """Фраза пользователя: "{utterance}"

Классификатор предложил следующие варианты (в порядке уверенности):
1. {c1} (уверенность: {p1:.1%})
2. {c2} (уверенность: {p2:.1%})
3. {c3} (уверенность: {p3:.1%})

Если ни один из предложенных вариантов не подходит — выбери наиболее подходящий из полного списка классов или ответь OOS.

Ответь одним словом — названием класса:"""

PROMPT_NO_HINTS = """Фраза пользователя: "{utterance}"

Определи намерение пользователя и ответь одним словом — названием класса:"""

ABLATION_VARIANTS = {
    "A_full":     {"label": "Full (system + hints)",           "system": SYSTEM_PROMPT, "tpl": "hints"},
    "B_no_hints": {"label": "No hints (system only)",          "system": SYSTEM_PROMPT, "tpl": "no_hints"},
    "C_no_system":{"label": "No system prompt (hints only)",   "system": None,          "tpl": "hints"},
    "D_zero_shot":{"label": "Zero-shot (no system, no hints)", "system": None,          "tpl": "no_hints"},
}

RU_ALIASES = {
    "букорордер": "BookOrOrder", "заказ": "BookOrOrder", "бронирование": "BookOrOrder",
    "сетремайндер": "SetReminder", "напоминание": "SetReminder", "будильник": "SetReminder", "таймер": "SetReminder",
    "гетинформейшн": "GetInformation", "информация": "GetInformation", "погода": "GetInformation",
    "смартхомеконтрол": "SmartHomeControl", "умныйдом": "SmartHomeControl", "умный": "SmartHomeControl",
    "навигейшн": "Navigation", "навигация": "Navigation", "маршрут": "Navigation",
    "плеймедиа": "PlayMedia", "музыка": "PlayMedia", "медиа": "PlayMedia",
    "чекстатус": "CheckStatus", "статус": "CheckStatus",
    "коммьюникейшн": "Communication", "общение": "Communication", "звонок": "Communication",
}


def _strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return text.strip()


def _parse_intent_robust(response: str) -> str:
    response = _strip_thinking(response)
    response_clean = response.strip()

    for cls in INTENT_CLASSES:
        if re.search(r"\b" + re.escape(cls) + r"\b", response_clean, re.IGNORECASE):
            return cls

    if re.search(r"\b(вне|out-of-scope|oos|unknown|неизвестно|другое)\b", response_clean, re.IGNORECASE):
        return "OOS"

    words = response_clean.split()
    for w in words:
        for cls in INTENT_CLASSES:
            if cls.lower() in w.lower():
                return cls

    response_lower = response_clean.lower().replace(" ", "").replace("-", "").replace("_", "")
    for ru_key, cls in RU_ALIASES.items():
        if ru_key in response_lower:
            return cls

    return "OOS"


def _get_stage1_top3(model_path: str, records: list[dict]) -> list[list[tuple[str, float]]]:
    """Run stage-1 model on records, return top-3 (class, prob) per sample."""
    from dataset import IntentDataset
    ckpt = torch.load(model_path, map_location=DEVICE, weights_only=False)
    model_id = ckpt.get("model_id")
    if model_id:
        model = TransformerClassifier(model_id).to(DEVICE)
    else:
        model = CNNBiLSTMClassifier().to(DEVICE)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    if "temperature" in ckpt:
        model.temperature.data = torch.tensor([ckpt["temperature"]])
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        ckpt.get("model_id", STAGE1["bert_model"])
    )
    dataset = IntentDataset(records, tokenizer, STAGE1["max_len"])
    loader  = DataLoader(dataset, batch_size=32, shuffle=False)

    all_top3 = []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            probs = model.predict_proba(ids, mask).cpu().numpy()
            for row in probs:
                top3_idx = row.argsort()[::-1][:3]
                all_top3.append([(INTENT_CLASSES[i], float(row[i])) for i in top3_idx])
    return all_top3


def _call_ollama_fixed(prompt: str, model: str, system=None, timeout: int = 120) -> tuple[str, float]:
    payload = {
        "model":  model,
        "prompt": prompt + " /no_think",
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 1024,
            "think": False,
        },
    }
    if system:
        payload["system"] = system

    t0 = time.perf_counter()
    r  = requests.post(OLLAMA_URL, json=payload, timeout=timeout)
    r.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000
    raw = r.json().get("response", "").strip()
    return raw, elapsed_ms


def _run_ablation_variant(records, variant_key, model_name, top3_per_sample=None, verbose=True):
    cfg    = ABLATION_VARIANTS[variant_key]
    preds, labels, lats = [], [], []

    for i, rec in enumerate(records):
        utterance = rec["text"]
        if cfg["tpl"] == "hints":
            if top3_per_sample is not None:
                (c1, p1), (c2, p2), (c3, p3) = top3_per_sample[i]
            else:
                (c1, p1), (c2, p2), (c3, p3) = [
                    (INTENT_CLASSES[0], 0.34),
                    (INTENT_CLASSES[1], 0.33),
                    (INTENT_CLASSES[2], 0.33),
                ]
            prompt = PROMPT_WITH_HINTS.format(
                utterance=utterance, c1=c1, p1=p1, c2=c2, p2=p2, c3=c3, p3=p3
            )
        else:
            prompt = PROMPT_NO_HINTS.format(utterance=utterance)

        try:
            raw, lat = _call_ollama_fixed(prompt, model_name, cfg["system"])
            predicted = _parse_intent_robust(raw)
        except Exception as e:
            predicted = "OOS"
            lat = 0.0
            if verbose:
                print(f"    [warn] sample {i}: {e}")

        preds.append(LABEL2ID.get(predicted, OOS_ID))
        labels.append(LABEL2ID[rec["label"]])
        lats.append(lat)

        if verbose and (i + 1) % 50 == 0:
            avg_lat = sum(lats) / len(lats)
            print(f"    [{variant_key}] {i+1}/{len(records)}  avg_lat={avg_lat:.0f}ms")

    oos_true = [1 if l == OOS_ID else 0 for l in labels]
    oos_pred = [1 if p == OOS_ID else 0 for p in preds]

    return {
        "variant":     variant_key,
        "label":       cfg["label"],
        "n_samples":   len(records),
        "f1_weighted": round(f1_score(labels, preds, average="weighted", zero_division=0) * 100, 2),
        "oos_f1":      round(f1_score(oos_true, oos_pred, average="binary", zero_division=0) * 100, 2),
        "latency_ms":  round(sum(lats) / len(lats), 1),
        "preds":  preds,
        "labels": labels,
    }


def exp_ablation_fixed(stage2_model: str = "qwen3:14b"):
    print("\n" + "="*60)
    print("EXP 6 — Fixed Stage-2 Prompt Ablation")
    print("="*60)

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        available = [m["name"] for m in r.json().get("models", [])]
        print(f"  Ollama models: {available}")
        if stage2_model not in available:
            candidates = [m for m in available if stage2_model.split(":")[0] in m]
            if candidates:
                stage2_model = candidates[0]
                print(f"  Using closest match: {stage2_model}")
            else:
                print(f"  {stage2_model} not available — skipping.")
                return
    except Exception as e:
        print(f"  Cannot reach Ollama ({e}) — skipping.")
        return

    val_records = load_split("val")
    print(f"  Val set: {len(val_records)} samples")
    print(f"  Model: {stage2_model}\n")

    print("  Smoke test (1 sample)...")
    try:
        raw, lat = _call_ollama_fixed(
            PROMPT_NO_HINTS.format(utterance="включи музыку"),
            stage2_model, SYSTEM_PROMPT
        )
        cleaned = _parse_intent_robust(raw)
        thinking_detected = "<think>" in raw or len(raw) > 300
        print(f"  Raw response ({len(raw)} chars): {repr(raw[:200])}")
        print(f"  Parsed: {cleaned}  (lat={lat:.0f}ms)")
        if thinking_detected:
            print("  ⚠️  WARNING: Thinking mode may still be active (long/tagged response). "
                  "Check num_predict and /no_think token.")
        else:
            print("  ✓ No thinking detected — response looks clean.")
        print()
    except Exception as e:
        print(f"  Smoke test failed: {e} — skipping ablation.")
        return

    top3_per_sample = None
    stage1_path = Path(MODELS_DIR) / "rubert_stage1_seed42.pt"
    if stage1_path.exists():
        print(f"  Loading stage-1 model for real top-3 hints: {stage1_path}")
        try:
            top3_per_sample = _get_stage1_top3(str(stage1_path), val_records)
            print(f"  Top-3 computed for {len(top3_per_sample)} samples\n")
        except Exception as e:
            print(f"  [warn] Could not load stage-1 model ({e}), falling back to dummy hints\n")
    else:
        print("  [warn] stage-1 model not found, using dummy hints for hint variants\n")

    all_results = []
    for vk in ABLATION_VARIANTS:
        print(f"  --- Variant {vk}: {ABLATION_VARIANTS[vk]['label']} ---")
        res = _run_ablation_variant(val_records, vk, stage2_model,
                                    top3_per_sample=top3_per_sample, verbose=True)
        all_results.append(res)
        print(f"  → F1w={res['f1_weighted']}  OOS-F1={res['oos_f1']}  lat={res['latency_ms']}ms\n")

    print(f"\n  {'Variant':<35} {'F1w':>7} {'OOS-F1':>8} {'Lat':>7}")
    print("  " + "-"*60)
    for r in all_results:
        marker = " ★" if r["variant"] == "A_full" else ""
        print(f"  {r['label']:<35} {r['f1_weighted']:>7.2f} {r['oos_f1']:>8.2f} {r['latency_ms']:>7.0f}{marker}")

    save_json({"model": stage2_model, "prompt_ablation": all_results},
              EXTRA_DIR / "ablation_fixed.json")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run all 6 supplementary experiments")
    parser.add_argument("--stage2_model",         default="qwen3:14b")
    parser.add_argument("--seed",                 type=int, default=42)
    parser.add_argument("--skip_confusion",        action="store_true")
    parser.add_argument("--skip_escalation",       action="store_true")
    parser.add_argument("--skip_calibration",      action="store_true")
    parser.add_argument("--skip_learning_curve",   action="store_true")
    parser.add_argument("--skip_arch_ablation",    action="store_true")
    parser.add_argument("--skip_ablation",         action="store_true")
    parser.add_argument("--data_dir",              default=DATA_DIR)
    args = parser.parse_args()

    os.chdir(SCRIPT_DIR)
    EXTRA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Device : {DEVICE}")
    print(f"Outputs: {EXTRA_DIR.resolve()}")

    if not args.skip_confusion:
        exp_confusion_matrix()

    if not args.skip_escalation:
        exp_escalation_curve()

    if not args.skip_calibration:
        exp_calibration(seed=args.seed)

    if not args.skip_learning_curve:
        exp_learning_curve(seed=args.seed)

    if not args.skip_arch_ablation:
        exp_arch_ablation(seed=args.seed)

    if not args.skip_ablation:
        exp_ablation_fixed(stage2_model=args.stage2_model)

    print("\n" + "="*60)
    print("ALL DONE")
    print(f"Results in: {EXTRA_DIR.resolve()}")
    files = list(EXTRA_DIR.iterdir())
    for f in sorted(files):
        print(f"  {f.name}")
    print("="*60)


if __name__ == "__main__":
    main()
