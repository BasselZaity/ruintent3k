"""
Per-model calibration: Temperature Scaling + ECE + reliability diagrams.

Models calibrated:
  ruBERT, LaBSE, mBERT, XLM-R  (TransformerClassifier)
  CNN-BiLSTM seed 42            (CNNBiLSTMClassifier, for comparison)

Outputs:
  results/extra/calibration_per_model.json
  results/extra/reliability_diagrams.png
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from config import BASELINES, STAGE1, NUM_CLASSES, MODELS_DIR, RESULTS_DIR, DATA_DIR
from dataset import get_datasets
from model import CNNBiLSTMClassifier, TransformerClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_BINS = 15


def compute_ece(logits: torch.Tensor, labels: torch.Tensor, n_bins: int = N_BINS):
    probs = torch.softmax(logits, dim=-1)
    confs, preds = probs.max(dim=-1)
    correct = preds.eq(labels).float()

    bin_edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins = []
    n = len(labels)

    for i in range(n_bins):
        lo, hi = bin_edges[i].item(), bin_edges[i + 1].item()
        mask = (confs >= lo) & (confs < hi if i < n_bins - 1 else confs <= hi)
        n_bin = mask.sum().item()
        if n_bin == 0:
            continue
        acc_bin = correct[mask].mean().item()
        conf_bin = confs[mask].mean().item()
        ece += (n_bin / n) * abs(acc_bin - conf_bin)
        bins.append({"lo": round(lo, 4), "hi": round(hi, 4),
                     "acc": round(acc_bin, 4), "conf": round(conf_bin, 4), "n": n_bin})

    return round(ece * 100, 3), bins


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor):
    T = nn.Parameter(torch.ones(1))
    optimizer = torch.optim.LBFGS([T], lr=0.01, max_iter=200)
    nll = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = nll(logits / T.clamp(min=1e-3), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return T.item()


def collect_logits(model, loader):
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            logits = model(ids, mask, calibrate=False)
            all_logits.append(logits.cpu())
            all_labels.append(batch["label"])
    return torch.cat(all_logits), torch.cat(all_labels)


def load_transformer(model_id, ckpt_path):
    model = TransformerClassifier(model_id, num_classes=NUM_CLASSES).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    return model


def load_cnn_bilstm(ckpt_path):
    model = CNNBiLSTMClassifier().to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    return model


TARGETS = [
    ("ruBERT",     "rubert",  "transformer", BASELINES["rubert"]),
    ("LaBSE",      "labse",   "transformer", BASELINES["labse"]),
    ("mBERT",      "mbert",   "transformer", BASELINES["mbert"]),
    ("XLM-R",      "xlmr",    "transformer", BASELINES["xlmr"]),
    ("CNN-BiLSTM", "cnn_bilstm_seed42", "cnn_bilstm", STAGE1["bert_model"]),
]


def plot_reliability_diagrams(results: dict, out_path: Path):
    n = len(results)
    fig = plt.figure(figsize=(4 * n, 4.5))
    gs = gridspec.GridSpec(1, n, figure=fig, wspace=0.35)

    bin_edges = np.linspace(0, 1, N_BINS + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bar_width = bin_edges[1] - bin_edges[0]

    for col, (model_name, data) in enumerate(results.items()):
        ax = fig.add_subplot(gs[0, col])

        def bins_to_arrays(bins_data):
            acc_arr = np.zeros(N_BINS)
            conf_arr = np.zeros(N_BINS)
            for b in bins_data:
                idx = min(int(b["lo"] / (1 / N_BINS)), N_BINS - 1)
                acc_arr[idx] = b["acc"]
                conf_arr[idx] = b["conf"]
            return acc_arr, conf_arr

        acc_before, _ = bins_to_arrays(data["before"]["bins"])
        acc_after,  _ = bins_to_arrays(data["after"]["bins"])

        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect", zorder=3)
        ax.bar(bin_centers, acc_before, width=bar_width * 0.45, align="center",
               alpha=0.55, color="#e06c75", label=f"Before (ECE={data['before']['ece']:.2f}%)")
        ax.bar(bin_centers + bar_width * 0.45, acc_after, width=bar_width * 0.45, align="center",
               alpha=0.75, color="#61afef", label=f"After  (ECE={data['after']['ece']:.2f}%)")

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence", fontsize=9)
        ax.set_ylabel("Accuracy", fontsize=9)
        ax.set_title(model_name, fontsize=10, fontweight="bold")
        ax.legend(fontsize=7, loc="upper left")
        ax.tick_params(labelsize=8)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

    fig.suptitle("Reliability Diagrams — Before vs. After Temperature Scaling",
                 fontsize=11, fontweight="bold", y=1.01)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    models_dir = Path(MODELS_DIR)
    results_dir = Path(RESULTS_DIR) / "extra"
    results_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for display_name, ckpt_stem, model_type, model_id in TARGETS:
        ckpt_path = models_dir / f"{ckpt_stem}.pt"
        if not ckpt_path.exists():
            print(f"[skip] {display_name}: checkpoint not found at {ckpt_path}")
            continue

        print(f"\n{'='*50}")
        print(f"Calibrating: {display_name}  ({model_id})")

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        _, val_ds, test_ds = get_datasets(tokenizer, STAGE1["max_len"], DATA_DIR)
        val_loader  = DataLoader(val_ds,  batch_size=64, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

        if model_type == "cnn_bilstm":
            model = load_cnn_bilstm(ckpt_path)
        else:
            model = load_transformer(model_id, ckpt_path)

        val_logits,  val_labels  = collect_logits(model, val_loader)
        test_logits, test_labels = collect_logits(model, test_loader)

        ece_before, bins_before = compute_ece(test_logits, test_labels)
        print(f"  ECE before: {ece_before:.3f}%")

        tau = fit_temperature(val_logits, val_labels)
        print(f"  Temperature τ = {tau:.4f}")

        calibrated_logits = test_logits / max(tau, 1e-3)
        ece_after, bins_after = compute_ece(calibrated_logits, test_labels)
        print(f"  ECE after:  {ece_after:.3f}%")

        results[display_name] = {
            "model_id": model_id,
            "temperature": round(tau, 6),
            "before": {"ece": ece_before, "bins": bins_before},
            "after":  {"ece": ece_after,  "bins": bins_after},
        }

    out_json = results_dir / "calibration_per_model.json"
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved JSON: {out_json}")

    print("\nSummary table:")
    print(f"{'Model':<14} {'τ':>8} {'ECE before':>12} {'ECE after':>12} {'Δ ECE':>10}")
    print("-" * 60)
    for name, d in results.items():
        delta = d["after"]["ece"] - d["before"]["ece"]
        print(f"{name:<14} {d['temperature']:>8.4f} {d['before']['ece']:>11.3f}% "
              f"{d['after']['ece']:>11.3f}% {delta:>+9.3f}%")

    out_png = results_dir / "reliability_diagrams.png"
    plot_reliability_diagrams(results, out_png)


if __name__ == "__main__":
    main()
