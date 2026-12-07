def pregunta_01():
    import json
    from pathlib import Path

    import pandas as pd

    activity_dir = Path(__file__).resolve().parents[1]
    data = pd.read_csv(activity_dir / "data" / "insurance.csv.gz")
    data["age_group"] = pd.cut(
        data["age"],
        bins=[17, 29, 39, 49, 64],
        labels=["18-29", "30-39", "40-49", "50-64"],
    ).astype(str)
    data["bmi_group"] = pd.cut(
        data["bmi"],
        bins=[float("-inf"), 18.5, 25, 30, float("inf")],
        labels=["bajo peso", "normal", "sobrepeso", "obesidad"],
        right=False,
    ).astype(str)
    data["children_group"] = pd.cut(
        data["children"],
        bins=[-1, 0, 2, float("inf")],
        labels=["0", "1-2", "3+"],
    ).astype(str)

    schemes = {
        "with_children": [
            "age_group",
            "sex",
            "bmi_group",
            "children_group",
            "region",
        ],
        "without_children": ["age_group", "sex", "bmi_group", "region"],
    }
    scheme_reports = {}
    published_masks = {}

    for scheme_name, quasi_identifiers in schemes.items():
        grouped = data.groupby(quasi_identifiers, observed=True, dropna=False)
        class_sizes = grouped.size()
        published = grouped["smoker"].transform("size") >= 5
        published_masks[scheme_name] = published

        published_class_sizes = class_sizes[class_sizes >= 5]
        smoker_diversity = grouped["smoker"].nunique()
        classes_without_diversity = smoker_diversity.reindex(
            published_class_sizes.index
        )
        classes_without_diversity = classes_without_diversity[
            classes_without_diversity == 1
        ]
        records_without_diversity = published_class_sizes.reindex(
            classes_without_diversity.index
        ).sum()

        scheme_reports[scheme_name] = {
            "quasi_identifiers": quasi_identifiers,
            "equivalence_classes": int(len(class_sizes)),
            "k_before_suppression": int(class_sizes.min()),
            "suppressed_records": int(class_sizes[class_sizes < 5].sum()),
            "published_records": int(published_class_sizes.sum()),
            "published_classes": int(len(published_class_sizes)),
            "classes_without_smoker_diversity": int(len(classes_without_diversity)),
            "records_without_smoker_diversity": int(records_without_diversity),
        }

    original_quasi_identifiers = [
        "age",
        "sex",
        "bmi",
        "children",
        "region",
    ]
    original_class_sizes = data.groupby(
        original_quasi_identifiers, observed=True, dropna=False
    ).size()
    selected_scheme = min(
        schemes,
        key=lambda name: scheme_reports[name]["suppressed_records"],
    )
    selected_quasi_identifiers = schemes[selected_scheme]
    published_data = data.loc[
        published_masks[selected_scheme],
        selected_quasi_identifiers + ["smoker", "charges"],
    ].copy()

    report = {
        "original_k": int(original_class_sizes.min()),
        "original_unique_records": int(
            original_class_sizes[original_class_sizes == 1].sum()
        ),
        "schemes": scheme_reports,
        "selected_scheme": selected_scheme,
        "mean_charges_original": float(data["charges"].mean()),
        "mean_charges_published": float(published_data["charges"].mean()),
        "smoker_rate_original": float(data["smoker"].eq("yes").mean()),
        "smoker_rate_published": float(published_data["smoker"].eq("yes").mean()),
    }

    submission_dir = activity_dir / "submission"
    submission_dir.mkdir(parents=True, exist_ok=True)
    (submission_dir / "privacy_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    published_data.to_csv(
        submission_dir / "insurance_published.csv", index=False
    )
    return report
