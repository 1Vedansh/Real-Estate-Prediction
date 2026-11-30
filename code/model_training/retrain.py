"""Rebuild the published Cook County experiment in a fresh output directory."""
import argparse
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[2]


def commands():
    yield ["audit_dataset.py"]
    yield ["prepare_sales.py"]
    yield ["benchmark_baselines.py"]
    yield ["benchmark_baselines.py", "--include-dollar-sales"]
    yield ["benchmark_trees.py"]
    yield ["finish_project.py", "prepare"]
    yield ["finish_project.py", "imputation"]
    yield ["linear_pca.py"]
    for group in ("location", "size"):
        for model in ("Core OLS", "Ridge", "Decision Tree", "Random Forest", "AdaBoost", "Gradient Boosting", "XGBoost"):
            yield ["finish_project.py", "ablate", "--group", group, "--model", model]
    yield ["finish_project.py", "refit"]
    yield ["final_evaluation.py", "evaluate"]
    yield ["period_check.py"]
    yield ["final_evaluation.py", "summarize"]
    yield ["verify_final.py"]


def rank_candidates(output):
    with (output / "stage4" / "metrics.csv").open(newline="") as source:
        rows = [r for r in csv.DictReader(source) if r["Split"] == "Validation" and r["Segment"] == "All"]
    rows.sort(key=lambda row: float(row["MAE_USD"]))
    with (output / "selection.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=["Model", "Features", "MAE_USD"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print("Lowest 2018 MAE:", rows[0]["Model"], rows[0]["Features"], rows[0]["MAE_USD"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("retraining-run"), help="New directory for this run")
    parser.add_argument("--list", action="store_true", help="Print the ordered jobs without training")
    args = parser.parse_args()
    if args.list:
        for job in commands():
            print(subprocess.list2cmdline(["python", *job]))
        return
    output = args.output.resolve()
    raw = PROJECT / "data" / "export.csv"
    if not raw.is_file():
        parser.error(f"Missing raw sales export: {raw}")
    if output.exists():
        parser.error("Choose a new output directory to preserve existing results.")
    output.mkdir(parents=True)
    sources = {
        "data_preparation": ["audit_dataset.py", "prepare_sales.py"],
        "model_benchmarking": ["benchmark_baselines.py", "benchmark_trees.py", "linear_pca.py"],
        "model_training": ["finish_project.py", "period_check.py", "valuation.py"],
        "evaluation_reporting": ["final_evaluation.py", "verify_final.py", "submission_report.py"],
    }
    for folder, names in sources.items():
        for name in names:
            shutil.copy2(PROJECT / "code" / folder / name, output)
    try:
        os.link(raw, output / raw.name)
    except OSError:
        shutil.copy2(raw, output / raw.name)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
    with (output / "job_times.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["command", "elapsed_seconds", "exit_code"])
        for job in commands():
            print(subprocess.list2cmdline(job), flush=True)
            start = time.monotonic()
            result = subprocess.run([sys.executable, *job], cwd=output, env=env)
            writer.writerow([subprocess.list2cmdline(job), round(time.monotonic()-start, 2), result.returncode])
            log.flush()
            result.check_returncode()
            if job == ["benchmark_trees.py"]:
                rank_candidates(output)
    print("Verified refit:", output / "final" / "winner.joblib")


if __name__ == "__main__":
    main()
