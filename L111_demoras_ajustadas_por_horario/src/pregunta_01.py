from pathlib import Path

import pandas as pd


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame]:
    activity_dir = Path(__file__).resolve().parents[1]
    data = pd.read_csv(activity_dir / "data" / "flights_by_carrier_day_hour.csv.gz")
    hour_col = "scheduled_departure_hour"
    flights_col = "operated_flights"
    delayed_col = "delayed_departure_15_flights"

    hourly = (
        data.groupby(hour_col, as_index=False)[[flights_col, delayed_col]]
        .sum()
        .set_index(hour_col)
        .reindex(range(24), fill_value=0)
        .rename_axis(hour_col)
        .reset_index()
    )
    hourly["delay_rate"] = hourly[delayed_col] / hourly[flights_col]
    national_rates = hourly.set_index(hour_col)["delay_rate"]

    carrier_totals = data.groupby("reporting_airline")[[flights_col, delayed_col]].sum()
    eligible = carrier_totals.loc[carrier_totals[flights_col] >= 100_000].index
    carrier_hours = (
        data.loc[data["reporting_airline"].isin(eligible)]
        .groupby(["reporting_airline", hour_col])[flights_col]
        .sum()
        .reset_index()
    )
    carrier_hours["expected_delayed_flights"] = (
        carrier_hours[flights_col]
        * carrier_hours[hour_col].map(national_rates)
    )
    expected = carrier_hours.groupby("reporting_airline")[
        "expected_delayed_flights"
    ].sum()
    carriers = carrier_totals.loc[eligible].copy()
    carriers["delay_rate"] = carriers[delayed_col] / carriers[flights_col]
    carriers["expected_delayed_flights"] = expected
    carriers["observed_to_expected_ratio"] = (
        carriers[delayed_col] / carriers["expected_delayed_flights"]
    )
    carriers = carriers.reset_index()
    carriers["crude_rank"] = (
        carriers["delay_rate"].rank(method="first", ascending=False).astype(int)
    )
    carriers = carriers.sort_values(
        "observed_to_expected_ratio", ascending=False, kind="stable"
    ).reset_index(drop=True)
    carriers["adjusted_rank"] = range(1, len(carriers) + 1)
    carrier_columns = [
        "reporting_airline", flights_col, delayed_col, "delay_rate",
        "expected_delayed_flights", "observed_to_expected_ratio",
        "crude_rank", "adjusted_rank",
    ]
    carriers = carriers[carrier_columns]

    submission_dir = activity_dir / "submission"
    hourly.to_csv(submission_dir / "hourly_delay_rates.csv", index=False)
    carriers.to_csv(submission_dir / "carrier_adjusted_delays.csv", index=False)
    return hourly, carriers
