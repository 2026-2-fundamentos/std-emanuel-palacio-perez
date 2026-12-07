from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_cohort_analysis() -> pd.DataFrame:
    activity_dir = Path(__file__).resolve().parents[1]
    data = pd.read_csv(activity_dir / "data" / "sales.csv.gz")
    data = data.dropna(subset=["CustomerID", "OrderDate"]).copy()
    data["OrderDate"] = pd.to_datetime(data["OrderDate"], errors="coerce")
    data = data.dropna(subset=["OrderDate"])
    order_month = data["OrderDate"].dt.to_period("M")
    data["cohort_period"] = order_month.groupby(data["CustomerID"]).transform("min")
    data["period_index"] = (
        (order_month.dt.year - data["cohort_period"].dt.year) * 12
        + order_month.dt.month - data["cohort_period"].dt.month
    ).astype(int)
    data["cohort_month"] = data["cohort_period"].astype(str)

    retention = (
        data.groupby(["cohort_month", "period_index"])["CustomerID"]
        .nunique()
        .rename("active_customers")
        .reset_index()
        .sort_values(["cohort_month", "period_index"], kind="stable")
        .reset_index(drop=True)
    )
    cohort_sizes = (
        retention.loc[retention["period_index"] == 0]
        .set_index("cohort_month")["active_customers"]
    )
    retention["cohort_size"] = retention["cohort_month"].map(cohort_sizes).astype(int)
    retention["retention_rate"] = (
        retention["active_customers"] / retention["cohort_size"]
    )
    retention = retention[[
        "cohort_month", "period_index", "active_customers", "cohort_size",
        "retention_rate",
    ]]

    submission_dir = activity_dir / "submission"
    retention.to_csv(submission_dir / "cohort_retention.csv", index=False)
    matrix = retention.pivot(
        index="cohort_month", columns="period_index", values="retention_rate"
    )
    values = np.ma.masked_invalid(matrix.to_numpy(dtype=float))
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("white")
    fig, ax = plt.subplots(figsize=(max(8, matrix.shape[1] * 0.65), max(4, matrix.shape[0] * 0.45)))
    image = ax.imshow(values, aspect="auto", cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(matrix.columns)), labels=matrix.columns)
    ax.set_yticks(range(len(matrix.index)), labels=matrix.index)
    ax.set_xlabel("Months since first purchase")
    ax.set_ylabel("Cohort month")
    ax.set_title("Customer cohort retention")
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            if not np.ma.is_masked(values[row, column]):
                ax.text(column, row, f"{values[row, column]:.0%}", ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(submission_dir / "cohort_retention_heatmap.png", dpi=150)
    plt.close(fig)
    return retention
