import hashlib
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = ACTIVITY_DIR / "data" / "raw.csv"
OUTPUT_FILE = ACTIVITY_DIR / "submission" / "anonymized.csv"


def _normalize(value):
    normalized = unicodedata.normalize("NFKD", str(value))
    return "".join(
        character for character in normalized if not unicodedata.combining(character)
    ).strip().lower()


def _region(city):
    city = _normalize(city)
    if city in {"cartagena", "barranquilla"}:
        return "Caribe"
    if city == "cali":
        return "Pacífica"
    if city in {
        "bogota",
        "bello",
        "bucaramanga",
        "envigado",
        "itagui",
        "manizales",
        "medellin",
        "pereira",
        "rionegro",
    }:
        return "Andina"
    raise ValueError(f"Ciudad sin región configurada: {city!r}")


def _occupation_group(occupation):
    occupation = _normalize(occupation)
    groups = {
        "comerciante": "Comercio y oficios",
        "tecnico electricista": "Comercio y oficios",
        "medico": "Salud y educación",
        "docente": "Salud y educación",
        "enfermera": "Salud y educación",
        "ingeniero de sistemas": "Tecnología y diseño",
        "disenadora grafica": "Tecnología y diseño",
        "abogada": "Servicios profesionales",
        "arquitecta": "Servicios profesionales",
        "administradora": "Servicios profesionales",
        "analista financiera": "Servicios profesionales",
        "contadora": "Servicios profesionales",
    }
    try:
        return groups[occupation]
    except KeyError as error:
        raise ValueError(f"Ocupación sin categoría configurada: {occupation!r}") from error


def anonymize_with_sql(raw):
    with sqlite3.connect(":memory:") as connection:
        connection.create_function(
            "mask_card",
            1,
            lambda value: "********" + str(value).zfill(12)[-4:],
        )
        connection.create_function(
            "customer_id",
            1,
            lambda row_number: "CUST-"
            + hashlib.sha256(f"P109:{row_number}".encode("utf-8")).hexdigest()[:12].upper(),
        )
        connection.create_function("age_group", 1, lambda age: f"{int(age) // 10 * 10}-{int(age) // 10 * 10 + 9}")
        connection.create_function("region", 1, _region)
        connection.create_function("occupation_group", 1, _occupation_group)

        raw.to_sql("customers", connection, index=False, if_exists="replace")
        return pd.read_sql_query(
            """
            WITH ordered_customers AS (
                SELECT
                    *,
                    ROW_NUMBER() OVER (ORDER BY document_id) AS row_number
                FROM customers
            )
            SELECT
                mask_card(loyalty_card_number) AS loyalty_card_number,
                annual_spend,
                customer_id(row_number) AS customer_id,
                age_group(age) AS age_group,
                region(city) AS region,
                occupation_group(occupation) AS occupation_group
            FROM ordered_customers
            ORDER BY row_number
            """,
            connection,
        )


def main():
    raw = pd.read_csv(RAW_FILE)
    anonymized = anonymize_with_sql(raw)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()
