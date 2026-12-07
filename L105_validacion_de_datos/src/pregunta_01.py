import json
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = [
    "supplier_id",
    "supplier",
    "country",
    "city",
    "purchase_date",
    "amount",
    "discount",
    "weight",
    "units",
    "unit_price",
    "contact_email",
]


def main():
    activity_dir = Path(__file__).resolve().parents[1]
    frame = pd.read_csv(
        activity_dir / "data" / "ventas.csv.gz",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )
    frame.columns = [
        str(column).lstrip("\ufeff").strip().lower().replace(" ", "_")
        for column in frame.columns
    ]

    missing_required = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    unexpected = sorted(set(frame.columns) - set(REQUIRED_COLUMNS))
    missing = frame.apply(
        lambda column: column.str.strip().str.upper().isin(["", "N/A"]).sum()
    ).to_dict()

    if "supplier_id" in frame.columns:
        supplier_ids = frame["supplier_id"].str.strip()
        duplicate_supplier_ids = int(
            supplier_ids[supplier_ids.ne("")].duplicated(keep=False).sum()
        )
    else:
        duplicate_supplier_ids = 0

    if "contact_email" in frame.columns:
        emails = frame["contact_email"].str.strip()
        present_emails = emails[~emails.str.upper().isin(["", "N/A"])]
        invalid_emails = int(
            (~present_emails.str.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+"))
            .sum()
        )
    else:
        invalid_emails = 0

    if "units" in frame.columns:
        units_text = frame["units"].str.strip()
        present_units = ~units_text.str.upper().isin(["", "N/A"])
        units = pd.to_numeric(units_text.where(present_units), errors="coerce")
        invalid_units = int(
            (present_units & (units.isna() | units.le(0) | units.mod(1).ne(0))).sum()
        )
    else:
        invalid_units = 0

    countries = []
    if "country" in frame.columns:
        countries = sorted(frame["country"].drop_duplicates().tolist())

    report = {
        "row_count": int(len(frame)),
        "column_count": int(len(frame.columns)),
        "missing_required_columns": missing_required,
        "unexpected_columns": unexpected,
        "duplicate_row_count": int(frame.duplicated().sum()),
        "duplicate_supplier_id_row_count": duplicate_supplier_ids,
        "missing_value_count_by_column": {
            column: int(count) for column, count in missing.items()
        },
        "invalid_email_count": invalid_emails,
        "invalid_unit_count": invalid_units,
        "country_values": countries,
    }

    output = activity_dir / "submission" / "data_quality_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
