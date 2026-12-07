import hashlib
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
    if occupation in {
        "comerciante",
        "tecnico electricista",
    }:
        return "Comercio y oficios"
    if occupation in {"medico", "docente", "enfermera"}:
        return "Salud y educación"
    if occupation in {"ingeniero de sistemas", "disenadora grafica"}:
        return "Tecnología y diseño"
    if occupation in {
        "abogada",
        "arquitecta",
        "administradora",
        "analista financiera",
        "contadora",
    }:
        return "Servicios profesionales"
    raise ValueError(f"Ocupación sin categoría configurada: {occupation!r}")


def anonymize(raw):
    age = pd.to_numeric(raw["age"], errors="raise").astype(int)
    card_numbers = raw["loyalty_card_number"].astype(str).str.zfill(12)
    identifiers = [
        "CUST-" + hashlib.sha256(f"P108:{index}".encode("utf-8")).hexdigest()[:12].upper()
        for index in range(len(raw))
    ]
    return pd.DataFrame(
        {
            "loyalty_card_number": "********" + card_numbers.str[-4:],
            "annual_spend": raw["annual_spend"],
            "customer_id": identifiers,
            "age_group": (age // 10 * 10).astype(str)
            + "-"
            + (age // 10 * 10 + 9).astype(str),
            "region": raw["city"].map(_region),
            "occupation_group": raw["occupation"].map(_occupation_group),
        }
    )


def main():
    raw = pd.read_csv(RAW_FILE)
    anonymized = anonymize(raw)
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(OUTPUT_FILE, index=False)


if __name__ == "__main__":
    main()
