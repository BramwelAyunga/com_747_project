"""
04_clustering.py
K-Means clustering on RFM features with DBSCAN benchmark.
Uses R_scaled, F_scaled, M_scaled as feature matrix X.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.join(os.path.dirname(__file__), "..")
RFM_PATH     = os.path.join(BASE_DIR, "data", "processed", "rfm.csv")
OUT_PATH     = os.path.join(BASE_DIR, "data", "processed", "rfm_clustered.csv")
FIG_DIR      = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(FIG_DIR, exist_ok=True)

FEATURES     = ["R_scaled", "F_scaled", "M_scaled"]
K_RANGE      = range(2, 11)
RANDOM_STATE = 42


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_rfm(path: str) -> pd.DataFrame:
    """Load rfm.csv and return dataframe."""
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} customers, columns: {list(df.columns)}\n")
    return df


# ── 2. Elbow method ────────────────────────────────────────────────────────────
def plot_elbow(X: np.ndarray, out_path: str) -> list:
    """
    Fit KMeans for k=2..10, collect inertia values, save elbow plot.
    Returns list of inertia values.
    """
    inertias = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(K_RANGE), inertias, marker="o", color="steelblue", linewidth=2)
    ax.set_title("Elbow Method — KMeans Inertia vs k")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-cluster SSE)")
    ax.set_xticks(list(K_RANGE))
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    return inertias


# ── 3. Silhouette scores ───────────────────────────────────────────────────────
def plot_silhouette(X: np.ndarray, out_path: str) -> int:
    """
    Calculate silhouette score for k=2..10, save plot.
    Returns the k with the highest silhouette score.
    """
    scores = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X)
        scores.append(silhouette_score(X, labels))

    best_k     = list(K_RANGE)[int(np.argmax(scores))]
    best_score = max(scores)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(list(K_RANGE), scores, marker="o", color="seagreen", linewidth=2)
    ax.axvline(best_k, color="crimson", linestyle="--", linewidth=1.2,
               label=f"Best k={best_k}  (score={best_score:.4f})")
    ax.set_title("Silhouette Score vs k")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(list(K_RANGE))
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    print(f"  Best k = {best_k}  |  silhouette score = {best_score:.4f}\n")
    return best_k, best_score


# ── 4 & 5. Fit final KMeans ────────────────────────────────────────────────────
def fit_kmeans(X: np.ndarray, k: int) -> np.ndarray:
    """Fit KMeans with optimal k and return cluster labels."""
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X)
    return labels


# ── 6. Cluster profiles ────────────────────────────────────────────────────────
def profile_clusters(rfm: pd.DataFrame) -> None:
    """
    Print mean Recency, Frequency, Monetary per cluster (raw values).

    Cluster label mapping (derived from profile inspection):
      Low Recency + High Frequency + High Monetary  -> Champions
      Low Recency + Mid Frequency  + Mid Monetary   -> Loyal Customers
      High Recency + Low Frequency + Low Monetary   -> At Risk
      Very High Recency + Very Low F + Very Low M   -> Lost
    """
    profile = (
        rfm.groupby("KMeans_Cluster")[["Recency", "Frequency", "Monetary"]]
        .mean()
        .round(2)
        .sort_values("Monetary", ascending=False)
    )
    profile["Size"] = rfm.groupby("KMeans_Cluster").size()
    profile["Size%"] = (profile["Size"] / len(rfm) * 100).round(1)

    print("=" * 65)
    print(" CLUSTER PROFILES (mean raw RFM values)")
    print("=" * 65)
    print(profile.to_string())
    print("=" * 65 + "\n")


# ── 7. PCA scatter — KMeans ───────────────────────────────────────────────────
def plot_pca_kmeans(X: np.ndarray, labels: np.ndarray, out_path: str) -> np.ndarray:
    """
    Reduce X to 2 PCA components, scatter plot coloured by KMeans cluster.
    Returns the 2-D PCA array for reuse by DBSCAN plot.
    """
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X2  = pca.fit_transform(X)

    ev = pca.explained_variance_ratio_
    unique_labels = np.unique(labels)
    palette = sns.color_palette("tab10", len(unique_labels))

    fig, ax = plt.subplots(figsize=(8, 6))
    for lbl, color in zip(unique_labels, palette):
        mask = labels == lbl
        ax.scatter(X2[mask, 0], X2[mask, 1], c=[color], s=8,
                   alpha=0.5, label=f"Cluster {lbl}")

    ax.set_title("KMeans Clusters (PCA projection)")
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}% variance)")
    ax.legend(markerscale=2, title="Cluster")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    return X2, pca


# ── 8. DBSCAN benchmark ────────────────────────────────────────────────────────
def run_dbscan(X: np.ndarray, X2: np.ndarray, out_path: str) -> tuple:
    """
    Fit DBSCAN(eps=0.5, min_samples=5) on X.
    Print cluster count and noise points.
    Calculate silhouette score (excluding noise).
    Save PCA scatter coloured by DBSCAN label.
    Returns (n_clusters, silhouette_score).
    """
    db = DBSCAN(eps=0.5, min_samples=5)
    db_labels = db.fit_predict(X)

    n_clusters   = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise      = int(np.sum(db_labels == -1))
    print(f"  DBSCAN clusters found : {n_clusters}")
    print(f"  DBSCAN noise points   : {n_noise} ({n_noise/len(X)*100:.1f}%)")

    # Silhouette only meaningful when >= 2 clusters and non-noise points exist
    mask_valid = db_labels != -1
    if n_clusters >= 2 and mask_valid.sum() > 1:
        db_sil = silhouette_score(X[mask_valid], db_labels[mask_valid])
    else:
        db_sil = float("nan")
    print(f"  DBSCAN silhouette     : {db_sil:.4f}\n")

    # PCA scatter
    unique_labels = sorted(set(db_labels))
    n_colors      = len(unique_labels)
    base_palette  = sns.color_palette("tab10", max(n_colors - 1, 1))
    color_map     = {}
    color_idx     = 0
    for lbl in unique_labels:
        if lbl == -1:
            color_map[lbl] = (0.6, 0.6, 0.6)   # grey for noise
        else:
            color_map[lbl] = base_palette[color_idx % len(base_palette)]
            color_idx += 1

    fig, ax = plt.subplots(figsize=(8, 6))
    for lbl in unique_labels:
        mask  = db_labels == lbl
        label = "Noise" if lbl == -1 else f"Cluster {lbl}"
        ax.scatter(X2[mask, 0], X2[mask, 1], c=[color_map[lbl]],
                   s=8, alpha=0.5, label=label)

    ax.set_title(f"DBSCAN Clusters (PCA projection) — eps=0.5, min_samples=5")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2, title="Label")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")

    return n_clusters, db_sil


# ── 9. Comparison table ────────────────────────────────────────────────────────
def print_comparison(k: int, km_sil: float,
                     db_n: int, db_sil: float) -> None:
    """Print a side-by-side comparison of KMeans and DBSCAN results."""
    print("=" * 45)
    print(f"  {'Method':<10} {'N Clusters':>12} {'Silhouette':>12}")
    print("-" * 45)
    print(f"  {'KMeans':<10} {k:>12} {km_sil:>12.4f}")
    db_sil_str = f"{db_sil:.4f}" if not np.isnan(db_sil) else "   N/A"
    print(f"  {'DBSCAN':<10} {db_n:>12} {db_sil_str:>12}")
    print("=" * 45 + "\n")


# ── 10. Save ───────────────────────────────────────────────────────────────────
def save_clustered(rfm: pd.DataFrame, out_path: str) -> None:
    """Save rfm dataframe with KMeans_Cluster column to CSV."""
    rfm.to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}  ({len(rfm):,} rows, {rfm.shape[1]} columns)")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    rfm = load_rfm(RFM_PATH)
    X   = rfm[FEATURES].values

    # 2. Elbow
    print("Running elbow method...")
    plot_elbow(X, os.path.join(FIG_DIR, "elbow.png"))

    # 3. Silhouette
    print("Running silhouette analysis...")
    best_k, km_sil = plot_silhouette(X, os.path.join(FIG_DIR, "silhouette.png"))

    # 4 & 5. Final KMeans
    print(f"Fitting final KMeans with k={best_k}...")
    km_labels = fit_kmeans(X, best_k)
    rfm["KMeans_Cluster"] = km_labels

    # 6. Profiles
    profile_clusters(rfm)

    # 7. PCA scatter — KMeans
    print("Saving KMeans PCA plot...")
    X2, pca = plot_pca_kmeans(X, km_labels,
                              os.path.join(FIG_DIR, "kmeans_pca.png"))

    # 8. DBSCAN benchmark
    print("Running DBSCAN benchmark...")
    db_n, db_sil = run_dbscan(X, X2,
                              os.path.join(FIG_DIR, "dbscan_pca.png"))

    # 9. Comparison table
    print_comparison(best_k, km_sil, db_n, db_sil)

    # 10. Save
    print("Saving rfm_clustered.csv...")
    save_clustered(rfm, OUT_PATH)

    print("\nDone.")
