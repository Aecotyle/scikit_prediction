"""Single-command pipeline orchestrator.

Runs the full training/prediction/reporting pipeline as subprocesses and
exits non-zero on the first failing stage. Standard library only.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

STAGES = [
    ["-m", "src.train"],
    ["-m", "src.predict"],
    ["-m", "src.report"],
    [
        "score.py",
        "--predictions",
        "validation_predictions.csv",
        "--december-predictions",
        "data/december_chart_inputs.csv",
    ],
    ["scripts/make_report.py"],
]


def run_stage(args: list[str]) -> None:
    cmd = [sys.executable, *args]
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        sys.exit(
            f"stage failed with exit code {result.returncode}: "
            f"{' '.join(args)}"
        )


def count_rows(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)


def fmt_path(path: Path) -> str:
    return f"{path} ({'exists' if path.exists() else 'MISSING'})"


def summarize() -> None:
    report_path = REPO_ROOT / "artifacts" / "training_report.json"
    metrics = json.loads(report_path.read_text(encoding="utf-8"))[
        "metrics_on_october_holdout"
    ]

    val_rows = count_rows(REPO_ROOT / "validation_predictions.csv")
    dec_rows = count_rows(REPO_ROOT / "data" / "december_chart_inputs.csv")

    chart = fmt_path(REPO_ROOT / "scorer_results" / "candidate_december.png")
    pdf = fmt_path(REPO_ROOT / "spotter_freight_rate_report.pdf")

    print("\n" + "=" * 60)
    print("PIPELINE SUMMARY")
    print("=" * 60)
    print(
        "October holdout metrics: "
        f"MAE ${metrics['mae']:.2f}  RMSE ${metrics['rmse']:.2f}  "
        f"MAPE {metrics['mape_pct']:.2f}%  R2 {metrics['r2']:.4f}"
    )
    print(f"validation_predictions.csv rows:        {val_rows}")
    print(f"data/december_chart_inputs.csv rows:     {dec_rows}")
    print(f"Chart:    {chart}")
    print(f"PDF:      {pdf}")


def main() -> None:
    for args in STAGES:
        run_stage(args)
    summarize()


if __name__ == "__main__":
    main()
