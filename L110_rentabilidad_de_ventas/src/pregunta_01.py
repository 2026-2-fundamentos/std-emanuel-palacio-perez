from pathlib import Path

import numpy as np
import pandas as pd


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    activity_dir = Path(__file__).resolve().parents[1]
    data = pd.read_csv(
        activity_dir / "data" / "superstore_orders.csv.gz",
        sep=";",
        decimal=",",
        encoding="latin1",
    )

    def summarize(frame: pd.DataFrame) -> dict:
        losses = frame.loc[frame["Profit"] < 0, "Profit"]
        sales = frame["Sales"].sum()
        profit = frame["Profit"].sum()
        return {
            "lines": len(frame),
            "sales": sales,
            "profit": profit,
            "profit_margin": profit / sales if sales else np.nan,
            "loss_line_rate": len(losses) / len(frame) if len(frame) else np.nan,
            "lost_profit": -losses.sum(),
        }

    overall = summarize(data)
    profitability_summary = pd.DataFrame([{
        "lines": overall["lines"],
        "orders": data["Order ID"].nunique(),
        "sales": overall["sales"],
        "profit": overall["profit"],
        "profit_margin": overall["profit_margin"],
        "loss_lines": int((data["Profit"] < 0).sum()),
        "loss_line_rate": overall["loss_line_rate"],
        "lost_profit": overall["lost_profit"],
    }])

    discount = data["Discount"]
    data["discount_band"] = np.select(
        [discount.eq(0), discount.le(0.05), discount.le(0.10)],
        ["0%", "1%-5%", "6%-10%"],
        default="m\u00e1s de 10%",
    )
    band_order = ["0%", "1%-5%", "6%-10%", "m\u00e1s de 10%"]
    discount_rows = []
    for band in band_order:
        metrics = summarize(data.loc[data["discount_band"] == band])
        discount_rows.append({"discount_band": band, **metrics})
    discount_summary = pd.DataFrame(discount_rows)[[
        "discount_band", "lines", "sales", "profit", "profit_margin",
        "loss_line_rate", "lost_profit",
    ]]

    segment_rows = []
    for (segment, category), group in data.groupby(
        ["Customer Segment", "Product Category"], sort=False
    ):
        metrics = summarize(group)
        segment_rows.append({
            "Customer Segment": segment,
            "Product Category": category,
            **metrics,
        })
    priority_segments = pd.DataFrame(segment_rows)
    priority_segments = (
        priority_segments.loc[priority_segments["lines"] >= 100]
        .sort_values("lost_profit", ascending=False, kind="stable")
        .head(5)[[
            "Customer Segment", "Product Category", "lines", "sales",
            "profit", "profit_margin", "lost_profit",
        ]]
        .reset_index(drop=True)
    )

    submission_dir = activity_dir / "submission"
    profitability_summary.to_csv(submission_dir / "profitability_summary.csv", index=False)
    discount_summary.to_csv(submission_dir / "discount_summary.csv", index=False)
    priority_segments.to_csv(submission_dir / "priority_segments.csv", index=False)
    return profitability_summary, discount_summary, priority_segments


