from pathlib import Path

import pandas as pd


CLIENT_COLUMNS = [
    "client_id",
    "age",
    "job",
    "marital",
    "education",
    "credit_default",
    "mortgage",
]
CAMPAIGN_COLUMNS = [
    "client_id",
    "number_contacts",
    "contact_duration",
    "previous_campaign_contacts",
    "previous_outcome",
    "campaign_outcome",
    "last_contact_date",
]
ECONOMICS_COLUMNS = ["client_id", "cons_price_idx", "euribor_three_months"]


def clean_campaign_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    activity_dir = Path(__file__).resolve().parents[1]
    input_files = sorted(
        (activity_dir / "data").glob("bank-marketing-campaing-*.csv.gz")
    )
    frames = [pd.read_csv(path, encoding="utf-8-sig") for path in input_files]
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop(
        columns=[column for column in combined.columns if column.startswith("Unnamed:")]
    ).sort_values("client_id", kind="stable").reset_index(drop=True)

    client = combined[CLIENT_COLUMNS].copy()
    client["job"] = (
        client["job"].str.replace(".", "", regex=False).str.replace("-", "_", regex=False)
    )
    client["education"] = client["education"].str.replace(".", "_", regex=False)
    client["education"] = client["education"].replace("unknown", pd.NA)
    for column in ("credit_default", "mortgage"):
        client[column] = client[column].eq("yes").astype("int64")

    month_numbers = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12,
    }
    month = combined["month"].str.lower().map(month_numbers)
    date_parts = pd.DataFrame(
        {"year": 2022, "month": month, "day": combined["day"]},
        index=combined.index,
    )
    dates = pd.to_datetime(date_parts, errors="coerce").dt.strftime("%Y-%m-%d")

    campaign = pd.DataFrame(
        {
            "client_id": combined["client_id"],
            "number_contacts": combined["number_contacts"],
            "contact_duration": combined["contact_duration"],
            "previous_campaign_contacts": combined["previous_campaign_contacts"],
            "previous_outcome": combined["previous_outcome"].eq("success").astype("int64"),
            "campaign_outcome": combined["campaign_outcome"].eq("yes").astype("int64"),
            "last_contact_date": dates,
        }
    )[CAMPAIGN_COLUMNS]
    economics = combined[ECONOMICS_COLUMNS].copy()

    submission = activity_dir / "submission"
    submission.mkdir(parents=True, exist_ok=True)
    client.to_csv(submission / "client.csv", index=False)
    campaign.to_csv(submission / "campaign.csv", index=False)
    economics.to_csv(submission / "economics.csv", index=False)
    return client, campaign, economics
