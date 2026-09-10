"""
Master runner: generates all result tables for the paper.
Usage: python run_all.py [--stage2_model qwen3:14b] [--skip_train]

Expects the dataset to already exist under --data_dir.

Output: results/tables.txt  (paste-ready for LaTeX)
"""

import argparse
import json
from pathlib import Path

import numpy as np

from config import RESULTS_DIR, MODELS_DIR, DATA_DIR, ROUTER, STAGE1, STAGE2, BASELINES, INTENT_CLASSES
from stage2_llm import list_ollama_models


def fmt(val, decimals=2):
    if isinstance(val, float):
        return f"{val:.{decimals}f}"
    return str(val)


def section(title):
    print(f"\n{'='*70}\n  {title}\n{'='*70}")


def load_json(path):
    with open(path) as f:
        return json.load(f)


def table_vi(train_results: dict):
    section("TABLE VI: Intent Classification Results")
    cols = ["Model", "F1w", "F1m", "OOS-F1", "Lat(ms)"]
    print(f"{'Model':<28} {'F1w':>8} {'F1m':>8} {'OOS-F1':>8} {'Lat(ms)':>10}")
    print("-" * 66)
    for model, res in train_results.items():
        print(f"{model:<28} {res['f1_weighted']:>8} {res['f1_macro']:>8} "
              f"{res['oos_f1']:>8} {res['latency_ms']:>10}")


def table_viii(sweep_results: list):
    section("TABLE VIII: Router Threshold Sweep")
    print(f"{'T':>6} {'F1w':>8} {'OOS-F1':>8} {'Stage2%':>10} {'Lat(ms)':>10}")
    print("-" * 46)
    for r in sweep_results:
        star = " ★" if r["threshold"] == ROUTER["default_threshold"] else ""
        print(f"{r['threshold']:>6.2f} {r['f1_weighted']:>8} {r['oos_f1']:>8} "
              f"{r['stage2_rate']:>9.1f}% {r['latency_ms']:>10}{star}")


def table_xii(llm_results: list):
    section("TABLE XII: Stage-2 LLM Fallback Comparison")
    print(f"{'Model':<20} {'F1w':>8} {'OOS-F1':>8} {'Lat(ms)':>10}")
    print("-" * 50)
    for r in llm_results:
        name = r.get("model_name", r.get("stage2_model", "?"))
        print(f"{name:<20} {r['f1_weighted']:>8} {r['oos_f1']:>8} {r['latency_ms']:>10}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_train",    action="store_true", help="Skip training, use saved results")
    parser.add_argument("--stage2_model",  default=None,        help="Override Stage-2 Ollama model")
    parser.add_argument("--threshold",     type=float, default=ROUTER["default_threshold"])
    parser.add_argument("--data_dir",      default=DATA_DIR)
    parser.add_argument("--models_dir",    default=MODELS_DIR)
    args = parser.parse_args()

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)

    available_models = list_ollama_models()
    print(f"Ollama models available: {available_models}")

    if args.stage2_model is None:
        for candidate in ["qwen3:14b", "qwen3:8b", "qwen3:1.7b", "llama3.2", "llama3", "mistral"]:
            if candidate in available_models:
                args.stage2_model = candidate
                break
        if args.stage2_model is None and available_models:
            args.stage2_model = available_models[0]
        print(f"Using Stage-2 model: {args.stage2_model}")

    if not args.skip_train:
        section("STEP 2: Train CNN-BiLSTM + Baselines")
        import sys
        sys.argv = ["train.py", "--all", "--data_dir", args.data_dir, "--models_dir", args.models_dir]
        from train import main as train_main
        train_main()

    train_res_path = Path(RESULTS_DIR) / "training_results.json"
    if train_res_path.exists():
        train_results = load_json(train_res_path)
        table_vi(train_results)
    else:
        print("No training results found. Run without --skip_train first.")
        train_results = {}

    section("STEP 3: Router Threshold Sweep (Table VIII)")
    import sys
    sys.argv = [
        "router.py", "--sweep",
        "--stage2_model", args.stage2_model or "qwen3:14b",
        "--data_dir", args.data_dir,
    ]
    model_files = sorted(Path(args.models_dir).glob("cnn_bilstm_seed*.pt"))
    if model_files:
        sys.argv += ["--stage1_path", str(model_files[0])]
        from router import main as router_main
        router_main()

        router_res_path = Path(RESULTS_DIR) / "router_results.json"
        if router_res_path.exists():
            router_results = load_json(router_res_path)
            if "threshold_sweep" in router_results:
                table_viii(router_results["threshold_sweep"])
    else:
        print("No trained Stage-1 model found.")
        router_results = {}

    section("STEP 4: LLM Fallback Comparison (Table XII)")
    if model_files and available_models:
        sys.argv = [
            "router.py", "--compare_llms", "--zero_shot",
            "--threshold", str(args.threshold),
            "--stage1_path", str(model_files[0]),
            "--data_dir", args.data_dir,
        ]
        from router import main as router_main2
        router_main2()

        if router_res_path.exists():
            router_results = load_json(router_res_path)
            if "llm_comparison" in router_results:
                table_xii(router_results["llm_comparison"])

    section("SUMMARY: All Tables Generated")
    print(f"Results saved in: {RESULTS_DIR}/")
    print("Files:")
    for f in sorted(Path(RESULTS_DIR).glob("*.json")):
        print(f"  {f}")


if __name__ == "__main__":
    main()
