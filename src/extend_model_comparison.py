"""Extend the Customer Grouping comparison with GMM and a K-Means elbow plot.

Run from the project root after notebooks 01–04 have created the processed RFM CSV:
    python src/extend_model_comparison.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Recency", "Frequency", "Monetary"]
K_VALUES = range(2, 11)


def find_rfm_file() -> Path:
    """Find the processed customer-level table without relying on one filename."""
    candidates = sorted((ROOT / "data" / "processed").glob("*.csv"))
    for path in candidates:
        try:
            columns = {str(c).strip().lower() for c in pd.read_csv(path, nrows=0).columns}
        except Exception:
            continue
        if {c.lower() for c in FEATURES}.issubset(columns):
            return path
    raise FileNotFoundError(
        "No processed CSV containing Recency, Frequency, and Monetary was found. "
        "Run notebooks 01–04 first and save the customer-level RFM table under data/processed/."
    )


def main() -> None:
    input_path = find_rfm_file()
    frame = pd.read_csv(input_path)
    frame.columns = [str(c).strip() for c in frame.columns]
    frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric, errors="coerce")
    valid = frame[FEATURES].notna().all(axis=1) & (frame[FEATURES] >= 0).all(axis=1)
    frame = frame.loc[valid].copy().reset_index(drop=True)

    # Log scaling reduces the long right tails in customer spending/frequency,
    # then Z-score scaling prevents Monetary from dominating Euclidean distance.
    X = np.log1p(frame[FEATURES].to_numpy(dtype=float))
    X = StandardScaler().fit_transform(X)

    rows = []
    gmm_models = []
    for k in K_VALUES:
        gmm = GaussianMixture(n_components=k, covariance_type="full", n_init=5,
                              random_state=42, reg_covar=1e-6)
        labels = gmm.fit_predict(X)
        n_clusters = np.unique(labels).size
        rows.append({
            "Model": "GMM",
            "Components": k,
            "Silhouette": silhouette_score(X, labels) if 1 < n_clusters < len(X) else np.nan,
            "Davies_Bouldin": davies_bouldin_score(X, labels) if 1 < n_clusters < len(X) else np.nan,
            "BIC": gmm.bic(X),
            "AIC": gmm.aic(X),
            "WCSS_Inertia": np.nan,
        })
        gmm_models.append(gmm)

    # WCSS/ inertia belongs to K-Means; the elbow is a diagnostic, not a
    # standalone clustering quality score.
    inertias = []
    for k in K_VALUES:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(X)
        inertias.append(float(km.inertia_))

    results_dir = ROOT / "reports" / "model_extension"
    results_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(results_dir / "gmm_comparison.csv", index=False)
    pd.DataFrame({"K": list(K_VALUES), "WCSS_Inertia": inertias}).to_csv(
        results_dir / "kmeans_elbow_wcss.csv", index=False
    )

    best_index = int(np.argmin([model.bic(X) for model in gmm_models]))
    best_gmm = gmm_models[best_index]
    frame["GMM_Cluster"] = best_gmm.predict(X)
    # Keep the membership probabilities as well as the most likely hard label.
    probabilities = best_gmm.predict_proba(X)
    for component in range(probabilities.shape[1]):
        frame[f"GMM_Probability_{component}"] = probabilities[:, component]
    frame.to_csv(results_dir / "customer_groups_gmm.csv", index=False)

    profiles = frame.groupby("GMM_Cluster")[FEATURES].median()
    profiles.insert(0, "Customers", frame.groupby("GMM_Cluster").size())
    profiles.to_csv(results_dir / "gmm_cluster_profiles.csv")

    plt.figure(figsize=(8, 5))
    plt.plot(list(K_VALUES), inertias, marker="o")
    plt.xticks(list(K_VALUES))
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("WCSS / K-Means inertia")
    plt.title("K-Means Elbow Method")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(results_dir / "kmeans_elbow_wcss.png", dpi=160)
    plt.close()

    print(f"RFM input: {input_path.relative_to(ROOT)}")
    print(f"Customers used: {len(frame):,}")
    print(f"Best GMM component count by BIC: {best_index + 2}")
    print(f"Outputs saved under: {results_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
