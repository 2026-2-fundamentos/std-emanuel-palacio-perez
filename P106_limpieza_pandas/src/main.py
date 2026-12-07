import re
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = ACTIVITY_DIR / "data" / "ventas.csv"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "ventas.csv"


def _plain_text(value):
    value = unicodedata.normalize("NFKD", str(value))
    return "".join(character for character in value if not unicodedata.combining(character))


def _parse_number(value):
    if pd.isna(value) or not str(value).strip():
        return float("nan")

    text = str(value).strip().upper()
    multiplier = 1000 if text.endswith("K") else 1
    if multiplier == 1000:
        text = text[:-1]

    text = re.sub(r"(?i)COP|USD|\$", "", text).replace(" ", "")
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()")
    separators = [index for index, character in enumerate(text) if character in ".,"]

    if separators:
        last_separator = separators[-1]
        decimal_places = len(text) - last_separator - 1
        if decimal_places == 2:
            text = text[:last_separator].replace(",", "").replace(".", "") + "." + text[last_separator + 1 :]
        else:
            text = text.replace(",", "").replace(".", "")

    number = float(text) * multiplier
    return -number if negative else number


def _parse_date(value):
    text = str(value).strip()
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%m/%d/%Y",
        "%d-%m-%y",
        "%d-%m-%Y",
        "%d.%m.%Y",
    )
    for date_format in formats:
        try:
            return datetime.strptime(text, date_format).strftime("%Y-%m-%d")
        except ValueError:
            continue
    raise ValueError(f"Formato de fecha no reconocido: {text!r}")


def _parse_weight(value):
    if pd.isna(value) or not str(value).strip():
        return float("nan")

    text = str(value).strip().lower()
    amount = _parse_number(re.sub(r"\s*(kg|g|ton|t)\s*$", "", text))
    if text.endswith("g"):
        return amount / 1000
    if text.endswith(("ton", "t")):
        return amount * 1000
    return amount


def clean_sales(data):
    sales = data.copy()
    sales.columns = [column.strip().lower().replace(" ", "_") for column in sales.columns]
    sales = sales.rename(
        columns={
            "supplier_id": "supplier_id",
            "country": "country",
            "city": "city",
            "purchase_date": "purchase_date",
            "amount": "amount",
            "discount": "discount",
            "weight": "weight",
            "units": "units",
            "unit_price": "unit_price",
            "contact_email": "contact_email",
        }
    )

    sales["supplier"] = sales["supplier"].astype(str).str.split().str.join(" ")
    sales["country"] = "COL"

    city_names = {
        "bogota": "Bogotá",
        "medellin": "Medellín",
        "sopo": "Sopó",
        "tenjo": "Tenjo",
    }
    normalized_cities = sales["city"].map(lambda value: _plain_text(value).strip().lower())
    unknown_cities = sorted(set(normalized_cities) - set(city_names))
    if unknown_cities:
        raise ValueError(f"Ciudades no reconocidas: {unknown_cities}")
    sales["city"] = normalized_cities.map(city_names)

    sales["purchase_date"] = sales["purchase_date"].map(_parse_date)
    sales["amount"] = sales["amount"].map(_parse_number)
    sales["unit_price"] = sales["unit_price"].map(_parse_number)
    sales["weight"] = sales["weight"].map(_parse_weight)
    sales["units"] = pd.to_numeric(sales["units"], errors="coerce")

    def parse_discount(value):
        if pd.isna(value) or not str(value).strip():
            return float("nan")
        text = str(value).strip()
        is_percent = text.endswith("%")
        number = _parse_number(text.rstrip("%"))
        return number / 100 if is_percent or number > 1 else number

    sales["discount"] = sales["discount"].map(parse_discount)
    sales["contact_email"] = sales["contact_email"].astype(str).str.strip()

    columns = [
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
    return sales[columns]


def main():
    sales = pd.read_csv(INPUT_FILE)
    clean_sales(sales).to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()
