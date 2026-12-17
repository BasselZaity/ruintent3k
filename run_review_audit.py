import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

MODELS = ["labse", "rubert", "xlmr", "mbert", "distilbert", "minilm"]
DISPLAY = {"labse": "LaBSE", "rubert": "ruBERT", "xlmr": "XLM-R", "mbert": "mBERT", "distilbert": "DistilBERT", "minilm": "MiniLM"}
SEEDS = [42, 7, 13, 21, 99]
N_BOOT = 2000
OUT = Path("results/extra/revision_results.json")
PRED_CACHE = Path("results/extra/review_audit_predictions.npz")


def wf1(y, p):
    return f1_score(y, p, average="weighted", zero_division=0) * 100


def fmt_p(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def predict_all(models_dir, data_dir):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer
    from config import BASELINES, NUM_CLASSES
    from dataset import get_datasets
    from model import TransformerClassifier

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    preds, y_val, y_test = {}, None, None
    for key in MODELS:
        model_id = BASELINES[key]
        tok = AutoTokenizer.from_pretrained(model_id)
        _, val_ds, test_ds = get_datasets(tok, 64, data_dir)
        loaders = {"val": DataLoader(val_ds, batch_size=64, shuffle=False), "test": DataLoader(test_ds, batch_size=64, shuffle=False)}
        for seed in SEEDS:
            ck = Path(models_dir) / f"{key}_seed{seed}.pt"
            if not ck.exists():
                sys.exit(f"missing checkpoint {ck}")
            m = TransformerClassifier(model_id, num_classes=NUM_CLASSES).to(dev)
            m.load_state_dict(torch.load(ck, map_location=dev, weights_only=False)["state_dict"], strict=False)
            m.eval()
            for split, loader in loaders.items():
                ps, ys = [], []
                with torch.no_grad():
                    for b in loader:
                        ps.append(m(b["input_ids"].to(dev), b["attention_mask"].to(dev)).argmax(-1).cpu().numpy())
                        ys.append(b["label"].numpy())
                preds[f"{key}|{seed}|{split}"] = np.concatenate(ps)
                if split == "val":
                    y_val = np.concatenate(ys)
                else:
                    y_test = np.concatenate(ys)
            print(f"{DISPLAY[key]} seed {seed}: test wF1={wf1(y_test, preds[f'{key}|{seed}|test']):.2f} val wF1={wf1(y_val, preds[f'{key}|{seed}|val']):.2f}")
            del m
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    PRED_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(PRED_CACHE, y_val=y_val, y_test=y_test, **{k.replace("|", "__"): v for k, v in preds.items()})
    return preds, y_val, y_test


def load_preds():
    z = np.load(PRED_CACHE)
    preds = {k.replace("__", "|"): z[k] for k in z.files if "__" in k}
    return preds, z["y_val"], z["y_test"]


def f1_bootstrap(preds, y):
    rng = np.random.default_rng(0)
    n = len(y)
    draws = rng.integers(0, n, size=(N_BOOT, n))
    boots = {}
    summary, ph = {}, {}
    for key in MODELS:
        per_seed = [preds[f"{key}|{s}|test"] for s in SEEDS]
        point = np.mean([wf1(y, p) for p in per_seed])
        b = np.array([np.mean([wf1(y[ii], p[ii]) for p in per_seed]) for ii in draws])
        boots[key] = b
        lo, hi = np.percentile(b, [2.5, 97.5])
        summary[DISPLAY[key]] = {"mean_f1": round(float(point), 2), "ci95": [round(float(lo), 2), round(float(hi), 2)],
                                 "half_width": round(float((hi - lo) / 2), 2)}
        ph[f"f1ci_{key}"] = f"{point:.2f}% (95% CI {lo:.2f}–{hi:.2f})"
    for key in MODELS[1:]:
        diff = boots["labse"] - boots[key]
        p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        summary[f"LaBSE_vs_{DISPLAY[key]}"] = {"diff_ci95": [round(float(np.percentile(diff, 2.5)), 2), round(float(np.percentile(diff, 97.5)), 2)], "p": round(float(p), 4)}
        ph[f"p_boot_labse_{key}"] = fmt_p(p)
    ph["f1ci_hw"] = f"{max(v['half_width'] for k, v in summary.items() if 'half_width' in v):.1f}"
    return summary, ph


def seed_selection(preds, y_val, y_test):
    rows = []
    for s in SEEDS:
        rows.append({"seed": s, "val_f1": round(wf1(y_val, preds[f"labse|{s}|val"]), 2), "test_f1": round(wf1(y_test, preds[f"labse|{s}|test"]), 2)})
    order = sorted(rows, key=lambda r: -r["val_f1"])
    rank = 1 + [r["seed"] for r in order].index(7)
    best = order[0]
    seed7 = next(r for r in rows if r["seed"] == 7)
    summary = {"labse_seeds": rows, "best_val_seed": best["seed"], "seed7_val_rank": rank}
    ph = {"seed7_val_rank": str(rank), "seed7_val_f1": f"{seed7['val_f1']:.2f}", "best_val_seed": str(best["seed"]),
          "best_val_seed_test_f1": f"{best['test_f1']:.2f}"}
    return summary, ph


def embed(texts, dev):
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/LaBSE", device=str(dev))
        return m.encode(texts, batch_size=128, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    except ImportError:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("sentence-transformers/LaBSE")
        m = AutoModel.from_pretrained("sentence-transformers/LaBSE").to(dev).eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), 128):
                b = tok(texts[i:i + 128], padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
                e = m(**b).pooler_output
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out)


def leakage(preds, y_test, data_dir):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    tr = [r["text"] for r in json.loads((Path(data_dir) / "train.json").read_text(encoding="utf-8"))]
    te = [r["text"] for r in json.loads((Path(data_dir) / "test.json").read_text(encoding="utf-8"))]
    assert len(te) == len(y_test)
    exact = sum(t.strip() in {x.strip() for x in tr} for t in te)
    e_tr, e_te = embed(tr, dev), embed(te, dev)
    sim = (e_te @ e_tr.T).max(axis=1)
    q1 = float(np.percentile(sim, 25))
    low = sim < q1
    labse = [preds[f"labse|{s}|test"] for s in SEEDS]
    f1_all = np.mean([wf1(y_test, p) for p in labse])
    f1_low = np.mean([wf1(y_test[low], p[low]) for p in labse])
    f1_high = np.mean([wf1(y_test[~low], p[~low]) for p in labse])
    bins = {}
    for lo_, hi_ in [(0.0, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 1.01)]:
        m = (sim >= lo_) & (sim < hi_)
        bins[f"{lo_:.2f}-{min(hi_, 1):.2f}"] = {"n": int(m.sum()), "labse_f1": round(float(np.mean([wf1(y_test[m], p[m]) for p in labse])), 2) if m.sum() else None}
    summary = {"exact_test_in_train": int(exact), "sim_median": round(float(np.median(sim)), 3), "share_ge_090_%": round(float((sim >= 0.9).mean() * 100), 1),
               "share_ge_095_%": round(float((sim >= 0.95).mean() * 100), 1), "q1_threshold": round(q1, 3), "q1_n": int(low.sum()),
               "labse_f1_all": round(float(f1_all), 2), "labse_f1_low_q1": round(float(f1_low), 2), "labse_f1_upper_75": round(float(f1_high), 2), "bins": bins}
    ph = {"leak_p90": f"{(sim >= 0.9).mean() * 100:.0f}", "leak_median": f"{np.median(sim):.2f}", "leak_q1_thr": f"{q1:.2f}",
          "leak_q1_f1": f"{f1_low:.2f}", "leak_all_f1": f"{f1_all:.2f}"}
    return summary, ph


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["f1ci", "seed", "leak", "all"], default="all")
    ap.add_argument("--models_dir", default="saved_models")
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--reuse_predictions", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    t0 = time.time()
    preds, y_val, y_test = load_preds() if args.reuse_predictions and PRED_CACHE.exists() else predict_all(args.models_dir, args.data_dir)
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"placeholders": {}}
    res.setdefault("placeholders", {})
    if args.part in ("f1ci", "all"):
        s, ph = f1_bootstrap(preds, y_test)
        res["f1_bootstrap"] = s
        res["placeholders"].update(ph)
    if args.part in ("seed", "all"):
        s, ph = seed_selection(preds, y_val, y_test)
        res["seed_selection"] = s
        res["placeholders"].update(ph)
    if args.part in ("leak", "all"):
        s, ph = leakage(preds, y_test, args.data_dir)
        res["leakage"] = s
        res["placeholders"].update(ph)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("f1_bootstrap", "seed_selection", "leakage"):
        if k in res:
            print(f"\n== {k}\n" + json.dumps(res[k], ensure_ascii=False, indent=2))
    print(f"\nsaved {OUT} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
