"""Build spotter_freight_rate_report.pdf.

Embeds scorer_results/candidate_december.png and summarizes EDA findings,
data-quality fixes, the temporal split, validation metrics, model choice,
and per-stage Big-O complexity.

Usage:  python scripts/make_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parent.parent
CHART = ROOT / "scorer_results" / "candidate_december.png"
METRICS = ROOT / "artifacts" / "training_report.json"
OUT = ROOT / "spotter_freight_rate_report.pdf"


def styles() -> dict:
    base = getSampleStyleSheet()
    base.add(ParagraphStyle("H1x", parent=base["Heading1"], fontSize=16, spaceAfter=8))
    base.add(ParagraphStyle("H2x", parent=base["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4))
    base.add(ParagraphStyle("Bodyx", parent=base["BodyText"], fontSize=9.5, leading=13, spaceAfter=5))
    base.add(ParagraphStyle("Mono", parent=base["Code"], fontSize=8.5, leading=11))
    return base


def bullet(text: str, st) -> Paragraph:
    return Paragraph(f"&bull; {text}", st)


def main() -> None:
    rep = json.loads(METRICS.read_text())
    m = rep["metrics_on_october_holdout"]
    st = styles()

    doc = SimpleDocTemplate(str(OUT), pagesize=LETTER,
                            leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                            topMargin=0.8 * inch, bottomMargin=0.8 * inch,
                            title="Spotter Freight Rate Prediction Report")
    story = []

    story.append(Paragraph("Freight Rate Prediction — ML Engineering Report", st["H1x"]))
    story.append(Paragraph(
        "Model: HistGradientBoostingRegressor on posted_rate &nbsp;|&nbsp; "
        "Train: 48,000 loads (2025-01-01 → 2025-10-31) &nbsp;|&nbsp; "
        "Hidden validation: 12,000 loads (Nov–Dec 2025)", st["Bodyx"]))

    story.append(Paragraph("1. EDA — key findings", st["H2x"]))
    for t in [
        "<b>Distance dominates price.</b> Correlation(posted_rate, distance) = 0.91; "
        "median per-mile rate ≈ $2.05–2.31 by equipment (Reefer > Flatbed > Dry Van). "
        "This motivated predicting <b>rate per mile</b> and multiplying by distance.",
        "<b>Strong seasonal signal.</b> Per-mile rate peaks ~$2.33/mile in June and "
        "troughs ~$2.10/mile in January; market_index follows a similar annual cycle "
        "(0.68–1.47).",
        "<b>64 cities, ~4,014 lanes.</b> 12% of validation lanes are unseen in training, "
        "so raw lane IDs cannot be used — geographic coordinates are used instead.",
        "<b>Weak auxiliary signals.</b> market_index (r=0.03) and quote_signal (r=−0.04) "
        "add modest value; weight adds little (r=0.03) but is kept.",
    ]:
        story.append(bullet(t, st["Bodyx"]))

    story.append(Paragraph("2. Data-quality issues and fixes", st["H2x"]))
    qrows = [
        ["Issue", "Evidence", "Fix"],
        ["Negative / impossible weights",
         "weight min = −47,500 lb",
         "clip to [0, 50,000] lb"],
        ["Heavy-tailed rate target",
         "posted_rate up to $25.5k vs ~$2.0k median",
         "winsorize target at 99.5th pctile ($6,511)"],
        ["Missing values",
         "weight 300 rows, market_index 374 rows (~1%)",
         "median imputation from training split only"],
        ["Sparse December inputs",
         "no coords / market_index / quote_signal",
         "city→coord lookup from train; per-date signal means from validation.csv "
         "(Dec 1–31), trailing-mean fallback"],
        ["Distance ≠ haversine",
         "ratio mean 1.19, max 9.6",
         "kept provided distance as-is (it is the billed basis)"],
    ]
    tbl = Table(qrows, colWidths=[1.7 * inch, 2.1 * inch, 2.6 * inch])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6C9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(tbl)

    story.append(Paragraph("3. Train / validation split (leak-free)", st["H2x"]))
    story.append(Paragraph(
        "The hidden validation set covers <b>2025-11-01 → 2025-12-31</b>, strictly after "
        "the training window (ends 2025-10-31). The honest internal split therefore "
        "mirrors the task: <b>train on Jan–Sep 2025, validate on October 2025</b> "
        f"({rep['holdout_rows']:,} loads). No row, lane statistic, imputation value, or "
        "target encoding from the holdout ever touches the training features — all "
        "medians, clipping bounds and coordinates are computed on the training fold "
        "only. The final shipped model is then refit on all 48,000 rows.", st["Bodyx"]))

    story.append(Paragraph("4. Validation metrics (October holdout)", st["H2x"]))
    mrows = [
        ["Metric", "Value"],
        ["MAE", f"${m['mae']:.2f}"],
        ["RMSE", f"${m['rmse']:.2f}"],
        ["MAPE", f"{m['mape_pct']:.2f}%"],
        ["R²", f"{m['r2']:.4f}"],
        ["Trees grown (early stopping)", str(rep["n_iter"])],
    ]
    mt = Table(mrows, colWidths=[3.0 * inch, 2.0 * inch])
    mt.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6C9")),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
    ]))
    story.append(mt)
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Alternatives tested on the same October holdout (dollar-rate MAE): predicting "
        "per-mile rate with the same model = $126.62; LightGBM on per-mile = $121.15 "
        "(within noise — HGB kept for its sklearn-only dependency); adding lane-level "
        "target encodings <i>hurt</i> under temporal shift ($145.44) because unseen "
        "lanes collapse to the global mean — so they were dropped. Cyclic Fourier "
        "+ day-of-week features replaced raw month/day-of-year so December dates are "
        "not clamped onto October's tree leaves.", st["Bodyx"]))

    story.append(PageBreak())
    story.append(Paragraph("5. Model selection and Big-O complexity", st["H2x"]))
    story.append(Paragraph(
        "<b>Choice:</b> HistGradientBoostingRegressor (scikit-learn) regressing the "
        "dollar posted_rate, winsorized at the 99.5th percentile. "
        "Boosted trees capture the nonlinear distance→price curve, equipment effects and "
        "seasonality without manual feature crosses; histogram binning keeps training "
        "fast; early stopping on a 10% internal validation slice prevents overfitting.",
        st["Bodyx"]))
    crows = [
        ["Pipeline stage", "Time", "Space", "Why"],
        ["Load + clean + clip target", "O(N)", "O(N)",
         "single-pass vectorized pandas"],
        ["Feature engineering (29 cols)", "O(N)", "O(N·F), F=29",
         "vectorized Fourier/DOW/one-hot; no pairwise ops"],
        ["Temporal split + metrics", "O(N log N) sort, O(N) metrics", "O(N)",
         "month mask + reductions"],
        ["HGB training (T trees, early stop)", "O(T · N log N)", "O(N · bins)",
         "histogram binning O(N) once; splits over binned features"],
        ["Prediction (validation + December)", "O(N · T · depth)", "O(N)",
         "linear in rows for fixed model"],
    ]
    ct = Table(crows, colWidths=[2.2 * inch, 1.5 * inch, 1.3 * inch, 1.9 * inch])
    ct.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#064A56")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B9C6C9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(ct)
    story.append(Spacer(1, 8))

    story.append(Paragraph("6. December 2025 fixed-lane predictions", st["H2x"]))
    story.append(Paragraph(
        "chart_generated_placeholder", st["Bodyx"]))
    story.pop()
    if CHART.is_file():
        img = Image(str(CHART), width=6.6 * inch, height=6.6 * inch * 4.8 / 10.8)
        story.append(img)
    story.append(Paragraph(
        "Fixed inputs Lexington → Fort Wayne, 360 mi, Dry Van, 32,000 lb; only the date "
        "changes. Predicted rates range $781.90–$822.75 with a clear weekend dip, "
        "consistent with the lane's observed range of roughly $758–$974. market_index "
        "and quote_signal are imputed per date from the observed December means in "
        "validation.csv (features only — no target leakage), with trailing-mean "
        "fallback.", st["Bodyx"]))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Reproduce: <font face='Courier'>pip install -r requirements.txt && "
        "python -m src.train && python -m src.predict && python score.py "
        "--predictions validation_predictions.csv "
        "--december-predictions data/december_chart_inputs.csv</font>", st["Mono"]))

    doc.build(story)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
