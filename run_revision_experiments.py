import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ECE_MODELS = [("ruBERT", "rubert"), ("LaBSE", "labse"), ("XLM-R", "xlmr"), ("mBERT", "mbert")]
SEEDS = [42, 7, 13, 21, 99]
K_SHOTS = [5, 10, 50, 100]
N_BINS = 15
N_BOOT = 2000
OUT = Path("results/extra/revision_results.json")


def ece_from_probs(probs, labels, n_bins=N_BINS):
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    n = len(labels)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return total * 100.0


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def bootstrap_ece(per_seed_probs, labels, rng, n_boot=N_BOOT):
    n = len(labels)
    draws = rng.integers(0, n, size=(n_boot, n))
    out = np.empty(n_boot)
    for b in range(n_boot):
        ii = draws[b]
        out[b] = np.mean([ece_from_probs(p[ii], labels[ii]) for p in per_seed_probs])
    return out, draws


def paired_bootstrap_p(a_probs, b_probs, labels, draws):
    diffs = np.empty(len(draws))
    for k, ii in enumerate(draws):
        ea = np.mean([ece_from_probs(p[ii], labels[ii]) for p in a_probs])
        eb = np.mean([ece_from_probs(p[ii], labels[ii]) for p in b_probs])
        diffs[k] = ea - eb
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return float(min(p, 1.0)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def run_calibration(models_dir, data_dir):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from config import BASELINES, NUM_CLASSES
    from dataset import get_datasets
    from model import TransformerClassifier

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    def logits_of(model, loader):
        model.eval()
        zs, ys = [], []
        with torch.no_grad():
            for batch in loader:
                zs.append(model(batch["input_ids"].to(dev), batch["attention_mask"].to(dev), calibrate=False).float().cpu())
                ys.append(batch["label"])
        return torch.cat(zs), torch.cat(ys)

    def fit_t(z, y):
        t = nn.Parameter(torch.ones(1))
        opt = torch.optim.LBFGS([t], lr=0.01, max_iter=200)
        nll = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = nll(z / t.clamp(min=1e-3), y)
            loss.backward()
            return loss

        opt.step(closure)
        return float(t.item())

    per_model = {}
    labels = None
    for disp, key in ECE_MODELS:
        model_id = BASELINES[key]
        tok = AutoTokenizer.from_pretrained(model_id)
        _, val_ds, test_ds = get_datasets(tok, 64, data_dir)
        vl = DataLoader(val_ds, batch_size=64, shuffle=False)
        tl = DataLoader(test_ds, batch_size=64, shuffle=False)
        seeds_out = []
        for seed in SEEDS:
            ck = Path(models_dir) / f"{key}_seed{seed}.pt"
            if not ck.exists():
                sys.exit(f"missing checkpoint {ck}; run run_multiseed_baselines.py --model {key} first")
            m = TransformerClassifier(model_id, num_classes=NUM_CLASSES).to(dev)
            state = torch.load(ck, map_location=dev, weights_only=False)
            m.load_state_dict(state["state_dict"], strict=False)
            vz, vy = logits_of(m, vl)
            tz, ty = logits_of(m, tl)
            t = fit_t(vz, vy)
            p_before = softmax(tz.numpy())
            p_after = softmax(tz.numpy() / max(t, 1e-3))
            labels = ty.numpy()
            seeds_out.append({"seed": seed, "T": t, "probs_after": p_after,
                              "ece_before": ece_from_probs(p_before, labels), "ece_after": ece_from_probs(p_after, labels)})
            print(f"{disp} seed {seed}: T={t:.3f} ECE before={seeds_out[-1]['ece_before']:.3f} after={seeds_out[-1]['ece_after']:.3f}")
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        per_model[disp] = seeds_out

    rng = np.random.default_rng(0)
    n = len(labels)
    draws = rng.integers(0, n, size=(N_BOOT, n))
    summary, placeholders = {}, {}
    for disp, key in ECE_MODELS:
        s = per_model[disp]
        vals = np.array([x["ece_after"] for x in s])
        boots = np.array([np.mean([ece_from_probs(x["probs_after"][ii], labels[ii]) for x in s]) for ii in draws])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        summary[disp] = {"per_seed_after": vals.round(3).tolist(), "per_seed_before": [round(x["ece_before"], 3) for x in s],
                         "temperatures": [round(x["T"], 4) for x in s], "mean": round(float(vals.mean()), 3),
                         "std": round(float(vals.std()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}
        placeholders[f"ece_{key}"] = f"{vals.mean():.2f} ± {vals.std():.2f}% (95% CI {lo:.2f}–{hi:.2f})"
    p, dlo, dhi = paired_bootstrap_p([x["probs_after"] for x in per_model["ruBERT"]],
                                     [x["probs_after"] for x in per_model["LaBSE"]], labels, draws)
    summary["ruBERT_vs_LaBSE"] = {"p": round(p, 4), "diff_ci95": [round(dlo, 3), round(dhi, 3)]}
    placeholders["p_ece_rubert_labse"] = fmt_p(p)
    return summary, placeholders


def run_transfer(models_dir):
    import torch
    import run_cross_domain_transfer as cdt
    from torch.utils.data import DataLoader, Subset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cdt.RUBERT_HF)
    train_r, val_r, test_r = cdt.load_split("train"), cdt.load_split("val"), cdt.load_split("test")
    vl = DataLoader(cdt.BankingDataset(val_r, tok), batch_size=cdt.BATCH_SIZE, shuffle=False)
    tl = DataLoader(cdt.BankingDataset(test_r, tok), batch_size=cdt.BATCH_SIZE, shuffle=False)
    full = cdt.BankingDataset(train_r, tok)

    def seed_all(s):
        torch.manual_seed(s)
        np.random.seed(s)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(s)

    rows, placeholders = [], {}
    for k in K_SHOTS:
        tr, sc = [], []
        for seed in SEEDS:
            idx = cdt.stratified_k_per_class(train_r, k, seed)
            g = torch.Generator().manual_seed(seed)
            kl = DataLoader(Subset(full, idx), batch_size=min(cdt.BATCH_SIZE, k * cdt.NUM_BANKING), shuffle=True, generator=g)
            seed_all(seed)
            mt = cdt.load_transfer_model()
            cdt.fine_tune(mt, kl, vl, seed)
            tr.append(cdt.evaluate(mt, tl) * 100)
            del mt
            g.manual_seed(seed)
            seed_all(seed)
            ms = cdt.load_scratch_model()
            cdt.fine_tune(ms, kl, vl, seed)
            sc.append(cdt.evaluate(ms, tl) * 100)
            del ms
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"k={k} seed={seed}: transfer={tr[-1]:.2f} scratch={sc[-1]:.2f}")
        tr, sc = np.array(tr), np.array(sc)
        gain = tr - sc
        t_stat, p = stats.ttest_rel(tr, sc)
        half = stats.t.ppf(0.975, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
        rows.append({"k": k, "transfer_runs": tr.round(2).tolist(), "scratch_runs": sc.round(2).tolist(),
                     "transfer_mean": round(float(tr.mean()), 2), "transfer_std": round(float(tr.std()), 2),
                     "scratch_mean": round(float(sc.mean()), 2), "scratch_std": round(float(sc.std()), 2),
                     "gain_mean": round(float(gain.mean()), 2), "gain_ci95": [round(float(gain.mean() - half), 2), round(float(gain.mean() + half), 2)],
                     "t": round(float(t_stat), 3), "p": round(float(p), 4)})
        placeholders[f"t{k}"] = f"{tr.mean():.2f}±{tr.std():.2f}%"
        placeholders[f"s{k}"] = f"{sc.mean():.2f}±{sc.std():.2f}%"
        placeholders[f"g{k}"] = f"{gain.mean():+.2f}".replace("-", "−")
        placeholders[f"p{k}"] = fmt_p(float(p))
    return {"seeds": SEEDS, "k_shots": K_SHOTS, "rows": rows}, placeholders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["calibration", "transfer", "all"], default="all")
    ap.add_argument("--models_dir", default="saved_models")
    ap.add_argument("--data_dir", default="data")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))

    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"placeholders": {}}
    t0 = time.time()
    if args.part in ("calibration", "all"):
        summary, ph = run_calibration(args.models_dir, args.data_dir)
        res["calibration"] = summary
        res["placeholders"].update(ph)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.part in ("transfer", "all"):
        summary, ph = run_transfer(args.models_dir)
        res["transfer"] = summary
        res["placeholders"].update(ph)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res["placeholders"], ensure_ascii=False, indent=2))
    print(f"saved {OUT} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
