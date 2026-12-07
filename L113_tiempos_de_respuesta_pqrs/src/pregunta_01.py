from pathlib import Path

import numpy as np
import pandas as pd


CHANNEL_FILES = {
    "letter": "historical_requests_letter.csv.gz",
    "web": "historical_requests_web.csv.gz",
}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    activity_dir = Path(__file__).resolve().parents[1]
    frames = []
    for channel, filename in CHANNEL_FILES.items():
        frame = pd.read_csv(activity_dir / "data" / filename).drop_duplicates().copy()
        frame["channel"] = channel
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["in_date"] = pd.to_datetime(data["in_date"], errors="coerce")
    data["out_date"] = pd.to_datetime(data["out_date"], errors="coerce")
    data["year"] = data["in_date"].dt.year
    data["day_name"] = data["in_date"].dt.day_name()

    answered = data["out_date"].notna() & data["in_date"].notna()
    data["calendar_days"] = (data["out_date"] - data["in_date"]).dt.days
    data["business_days"] = np.nan
    start = data.loc[answered, "in_date"].to_numpy(dtype="datetime64[D]") + np.timedelta64(1, "D")
    end = data.loc[answered, "out_date"].to_numpy(dtype="datetime64[D]") + np.timedelta64(1, "D")
    data.loc[answered, "business_days"] = np.busday_count(start, end)
    data["on_time"] = answered & data["business_days"].le(15)

    channel_rows = []
    for channel in sorted(data["channel"].unique()):
        group = data.loc[data["channel"] == channel]
        channel_rows.append({
            "channel": channel,
            "requests": len(group),
            "answered": int(group["out_date"].notna().sum()),
            "pending": int(group["out_date"].isna().sum()),
            "median_business_days": group.loc[answered & group["channel"].eq(channel), "business_days"].median(),
            "on_time_rate": group["on_time"].sum() / len(group),
        })
    channel_summary = pd.DataFrame(channel_rows)[[
        "channel", "requests", "answered", "pending", "median_business_days",
        "on_time_rate",
    ]]

    yearly_rows = []
    for (year, channel), group in data.groupby(["year", "channel"], sort=True):
        yearly_rows.append({
            "year": int(year),
            "channel": channel,
            "requests": len(group),
            "pending": int(group["out_date"].isna().sum()),
            "on_time_rate": group["on_time"].sum() / len(group),
        })
    yearly_summary = pd.DataFrame(yearly_rows)[[
        "year", "channel", "requests", "pending", "on_time_rate",
    ]]

    day_rows = []
    for day_name in WEEKDAYS:
        group = data.loc[data["day_name"] == day_name]
        answered_group = group.loc[group["out_date"].notna()]
        day_rows.append({
            "day_name": day_name,
            "requests": len(group),
            "median_calendar_days": answered_group["calendar_days"].median(),
            "median_business_days": answered_group["business_days"].median(),
        })
    entry_day_summary = pd.DataFrame(day_rows)[[
        "day_name", "requests", "median_calendar_days", "median_business_days",
    ]]

    submission_dir = activity_dir / "submission"
    channel_summary.to_csv(submission_dir / "channel_summary.csv", index=False)
    yearly_summary.to_csv(submission_dir / "yearly_summary.csv", index=False)
    entry_day_summary.to_csv(submission_dir / "entry_day_summary.csv", index=False)
    return channel_summary, yearly_summary, entry_day_summary
