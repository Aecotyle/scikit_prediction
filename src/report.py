"""Emit a compact text summary of training metrics for the PDF report."""
from __future__ import annotations

import json
from pathlib import Path

from .data import ARTIFACTS_DIR


def main() -> None:
    report = json.loads((ARTIFACTS_DIR / "training_report.json").read_text())
    m = report["metrics_on_october_holdout"]
    lines = [
        "Freight Rate Model - Validation Summary",
        "=" * 42,
        f"Holdout: October 2025 ({report['holdout_rows']:,} loads)",
        f"Train rows (final model): {report['train_rows_total']:,}",
        f"Trees (n_iter): {report['n_iter']}",
        f"Target: posted_rate, winsorized at ${report['target_clip_hi']:.2f}",
        "",
        "October holdout metrics (dollar rate):",
        f"  MAE  = ${m['mae']:.2f}",
        f"  RMSE = ${m['rmse']:.2f}",
        f"  MAPE = {m['mape_pct']:.2f}%",
        f"  R^2  = {m['r2']:.4f}",
        "",
        "December imputation: per-date market_index/quote_signal means from "
        "validation.csv (Dec 1-31), falling back to 3-month trailing means "
        f"(market_index={report['market_fill_december']:.4f}, "
        f"quote_signal={report['quote_fill_december']:.4f})",
    ]
    text = "\n".join(lines)
    print(text)
    (ARTIFACTS_DIR / "metrics_summary.txt").write_text(text)


if __name__ == "__main__":
    main()
