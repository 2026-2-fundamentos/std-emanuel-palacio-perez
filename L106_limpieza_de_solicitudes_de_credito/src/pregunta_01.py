from pathlib import Path
import unicodedata

import pandas as pd


COLUMNS = [
    "sexo",
    "tipo_de_emprendimiento",
    "idea_negocio",
    "barrio",
    "estrato",
    "comuna_ciudadano",
    "fecha_de_beneficio",
    "monto_del_credito",
    "l\u00ednea_credito",
]
TEXT_COLUMNS = [
    "sexo",
    "tipo_de_emprendimiento",
    "idea_negocio",
    "barrio",
    "l\u00ednea_credito",
]


def _parse_dates(values):
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    for date_format in ("%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d"):
        candidate = pd.to_datetime(values, format=date_format, errors="coerce")
        parsed = parsed.fillna(candidate)
    return parsed


def pregunta_01():
    activity_dir = Path(__file__).resolve().parents[1]
    frame = pd.read_csv(
        activity_dir / "data" / "solicitudes_de_credito.csv.gz",
        sep=";",
        encoding="utf-8-sig",
    )
    frame = frame.drop(columns=[column for column in frame.columns if column.startswith("Unnamed:")])
    frame = frame[COLUMNS].copy()

    for column in TEXT_COLUMNS:
        frame[column] = (
            frame[column]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
            .str.replace("-", " ", regex=False)
            .map(
                lambda value: "".join(
                    character
                    for character in unicodedata.normalize("NFKD", value)
                    if not unicodedata.combining(character)
                )
                if pd.notna(value)
                else value
            )
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    frame["fecha_de_beneficio"] = _parse_dates(
        frame["fecha_de_beneficio"].astype("string").str.strip()
    )
    frame["estrato"] = pd.to_numeric(
        frame["estrato"].astype("string").str.replace(r"[^0-9-]", "", regex=True),
        errors="coerce",
    )
    frame["monto_del_credito"] = pd.to_numeric(
        frame["monto_del_credito"]
        .astype("string")
        .str.replace(r"[$,\s]", "", regex=True),
        errors="coerce",
    )
    frame["comuna_ciudadano"] = pd.to_numeric(
        frame["comuna_ciudadano"], errors="coerce"
    ).astype("Int64")

    required_values = [column for column in COLUMNS if column != "comuna_ciudadano"]
    frame = frame.dropna(subset=required_values).drop_duplicates().reset_index(drop=True)
    frame["estrato"] = frame["estrato"].astype("int64")
    frame["monto_del_credito"] = frame["monto_del_credito"].astype("int64")
    frame["fecha_de_beneficio"] = frame["fecha_de_beneficio"].dt.strftime("%Y-%m-%d")
    frame = frame[COLUMNS]

    output = activity_dir / "submission" / "solicitudes_de_credito.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, sep=";", index=False)
    return frame
