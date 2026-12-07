def pregunta_06():
    """
    Usando `data/tbl1.tsv`, obtenga los valores distintos de la columna `c4`,
    conviértalos a mayúsculas y retórnelos como una lista ordenada
    alfabéticamente.

    Ejemplo del formato de la respuesta:

        ["A", "B", "C", "D", "E", "F", "G"]
    """

    import pandas as pd
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "data" / "tbl1.tsv"
    df = pd.read_csv(path, sep="\t")
    return sorted(df["c4"].drop_duplicates().str.upper().tolist())
