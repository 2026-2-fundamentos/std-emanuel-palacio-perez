import matplotlib

matplotlib.use("Agg")

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "demanda_comercial.csv.gz"
SUBMISSION_DIR = ACTIVITY_DIR / "submission"


def main():
    data = pd.read_csv(DATA_FILE, parse_dates=["Fecha"])
    hour_columns = [column for column in data.columns if column.startswith("H")]
    demand = data[hour_columns].astype(float)
    daily_mean = demand.mean(axis=1).replace(0, np.nan)
    profiles = demand.div(daily_mean, axis=0).fillna(0)
    scaled_profiles = StandardScaler().fit_transform(profiles)

    selection_rows = []
    for cluster_count in range(2, 9):
        model = KMeans(n_clusters=cluster_count, n_init=10, random_state=42)
        labels = model.fit_predict(scaled_profiles)
        score = silhouette_score(
            scaled_profiles,
            labels,
            sample_size=min(500, len(scaled_profiles)),
            random_state=42,
        )
        selection_rows.append(
            {
                "n_clusters": cluster_count,
                "inertia": model.inertia_,
                "silhouette_score": score,
            }
        )

    selection = pd.DataFrame(selection_rows)
    selected_count = int(
        selection.loc[selection["silhouette_score"].idxmax(), "n_clusters"]
    )
    model = KMeans(n_clusters=selected_count, n_init=10, random_state=42)
    clusters = model.fit_predict(scaled_profiles)

    daily = pd.DataFrame(
        {
            "date": data["Fecha"],
            "cluster": clusters,
            "total_demand": demand.sum(axis=1),
            "mean_demand": daily_mean,
            "peak_demand": demand.max(axis=1),
            "peak_hour": demand.idxmax(axis=1),
        }
    )
    daily["weekday"] = daily["date"].dt.day_name()
    daily["month"] = daily["date"].dt.month
    daily["year"] = daily["date"].dt.year

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    selection.to_csv(SUBMISSION_DIR / "cluster-selection.csv", index=False)
    daily.to_csv(SUBMISSION_DIR / "demanda-comercial-dias.csv", index=False)
    daily[["date", "cluster", "total_demand", "mean_demand", "peak_hour"]].to_csv(
        SUBMISSION_DIR / "demanda-comercial-clusters.csv", index=False
    )

    received_profile = (
        demand.assign(weekday=data["Fecha"].dt.day_name())
        .groupby("weekday")[hour_columns]
        .mean()
        .reindex(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ]
        )
    )
    received_profile.to_csv(SUBMISSION_DIR / "perfil-recibido.csv")

    cluster_profiles = profiles.assign(cluster=clusters).groupby("cluster")[hour_columns].mean()
    figure, axis = plt.subplots(figsize=(11, 6))
    for cluster, profile in cluster_profiles.iterrows():
        axis.plot(hour_columns, profile, marker="o", label=f"Cluster {cluster}")
    axis.set(title="Perfil horario promedio por cluster", xlabel="Hora", ylabel="Demanda relativa")
    axis.legend()
    figure.tight_layout()
    figure.savefig(SUBMISSION_DIR / "demanda-comercial-perfiles.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(11, 6))
    for cluster in sorted(np.unique(clusters)):
        rows = np.flatnonzero(clusters == cluster)[:3]
        for row in rows:
            axis.plot(hour_columns, profiles.iloc[row], alpha=0.35, linewidth=1)
        axis.plot(
            hour_columns,
            cluster_profiles.loc[cluster],
            linewidth=2.5,
            label=f"Promedio cluster {cluster}",
        )
    axis.set(title="Patrones diarios de demanda", xlabel="Hora", ylabel="Demanda relativa")
    axis.legend()
    figure.tight_layout()
    figure.savefig(
        SUBMISSION_DIR / "demanda-comercial-patrones-ejemplo.png", dpi=150
    )
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(daily["date"], daily["total_demand"], linewidth=0.8)
    axes[0].set_ylabel("Demanda total")
    scatter = axes[1].scatter(
        daily["date"], daily["total_demand"], c=daily["cluster"], s=8, cmap="tab10"
    )
    axes[1].set(xlabel="Fecha", ylabel="Demanda total", title="Clusters de demanda diaria")
    figure.colorbar(scatter, ax=axes[1], label="Cluster")
    figure.tight_layout()
    figure.savefig(SUBMISSION_DIR / "demanda-comercial.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    main()
