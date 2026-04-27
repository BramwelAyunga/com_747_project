"""
03_rfm.py
Compute RFM (Recency, Frequency, Monetary) features per customer,
apply log1p + StandardScaler transformations, and save outputs.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned.csv")
RFM_PATH = os.path.join(BASE_DIR, "data", "processed", "rfm.csv")
FIG_DIR  = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(FIG_DIR, exist_ok=True)


# ── Load ───────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load cleaned CSV and parse InvoiceDate."""
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    print(f"Loaded {len(df):,} rows.\n")
    return df


# ── 1 & 2. Snapshot date + RFM calculation ────────────────────────────────────
def build_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-customer Recency (days), Frequency (unique invoices),
    and Monetary (total spend) relative to snapshot_date.
    """
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    print(f"Snapshot date : {snapshot_date.date()}")

    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency  =("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
            Frequency=("InvoiceNo",   "nunique"),
            Monetary =("TotalPrice",  "sum"),
        )
        .reset_index()
    )
    return rfm


# ── 3. Inspect ─────────────────────────────────────────────────────────────────
def inspect_rfm(rfm: pd.DataFrame) -> None:
    """Print RFM table shape and first 5 rows."""
    print(f"\nRFM table shape : {rfm.shape}")
    print("\nFirst 5 rows:")
    print(rfm.head().to_string(index=False))


# ── 4. Descriptive stats ───────────────────────────────────────────────────────
def print_stats(rfm: pd.DataFrame) -> None:
    """Print mean, median, std, and skewness for R, F, M."""
    stats = rfm[["Recency", "Frequency", "Monetary"]].agg(
        ["mean", "median", "std", "skew"]
    )
    stats.index = ["Mean", "Median", "Std", "Skewness"]
    print("\n" + "=" * 52)
    print(" RFM DESCRIPTIVE STATISTICS")
    print("=" * 52)
    print(stats.round(3).to_string())
    print("=" * 52 + "\n")


# ── 5. RFM distributions (raw vs log1p) ───────────────────────────────────────
def plot_rfm_distributions(rfm: pd.DataFrame, out_path: str) -> None:
    """
    Save a 2x3 grid of histograms: raw and log1p for each of R, F, M.
    Top row = raw, bottom row = log1p transformed.
    """
    cols   = ["Recency", "Frequency", "Monetary"]
    titles = ["Recency (days)", "Frequency (orders)", "Monetary (GBP)"]
    colors = ["steelblue", "seagreen", "mediumpurple"]

    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    for i, (col, title, color) in enumerate(zip(cols, titles, colors)):
        # Raw
        axes[0, i].hist(rfm[col], bins=60, color=color, edgecolor="white",
                        linewidth=0.3)
        axes[0, i].set_title(f"{title} — Raw")
        axes[0, i].set_xlabel(title)
        axes[0, i].set_ylabel("Count")

        # log1p
        axes[1, i].hist(np.log1p(rfm[col]), bins=60, color=color,
                        edgecolor="white", linewidth=0.3, alpha=0.85)
        axes[1, i].set_title(f"{title} — log1p")
        axes[1, i].set_xlabel(f"log1p({col})")
        axes[1, i].set_ylabel("Count")

    fig.suptitle("RFM Distributions: Raw vs log1p", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 6 & 7. log1p transform + StandardScaler ───────────────────────────────────
def transform_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p to R, F, M then StandardScaler on the log columns.
    Adds R_log, F_log, M_log, R_scaled, F_scaled, M_scaled columns.
    """
    rfm["R_log"] = np.log1p(rfm["Recency"])
    rfm["F_log"] = np.log1p(rfm["Frequency"])
    rfm["M_log"] = np.log1p(rfm["Monetary"])

    scaler = StandardScaler()
    log_cols    = ["R_log", "F_log", "M_log"]
    scaled_vals = scaler.fit_transform(rfm[log_cols])

    rfm["R_scaled"] = scaled_vals[:, 0]
    rfm["F_scaled"] = scaled_vals[:, 1]
    rfm["M_scaled"] = scaled_vals[:, 2]

    return rfm


# ── 8. Correlation heatmap ─────────────────────────────────────────────────────
def plot_rfm_correlation(rfm: pd.DataFrame, out_path: str) -> None:
    """Save a heatmap of Pearson correlations between raw R, F, M values."""
    corr = rfm[["Recency", "Frequency", "Monetary"]].corr()

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        corr, annot=True, fmt=".3f", cmap="coolwarm",
        vmin=-1, vmax=1, linewidths=0.5, ax=ax,
        annot_kws={"size": 11}
    )
    ax.set_title("RFM Correlation Matrix (raw values)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 9. Save ────────────────────────────────────────────────────────────────────
def save_rfm(rfm: pd.DataFrame, out_path: str) -> None:
    """Save the full RFM dataframe (with log and scaled columns) to CSV."""
    rfm.to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}  ({len(rfm):,} rows, {rfm.shape[1]} columns)")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data(CSV_PATH)

    # Build RFM
    rfm = build_rfm(df)

    # Inspect
    inspect_rfm(rfm)

    # Descriptive stats
    print_stats(rfm)

    # Distributions plot
    print("Saving RFM distributions plot...")
    plot_rfm_distributions(rfm, os.path.join(FIG_DIR, "rfm_distributions.png"))

    # Transformations
    rfm = transform_rfm(rfm)

    # Correlation heatmap
    print("Saving RFM correlation heatmap...")
    plot_rfm_correlation(rfm, os.path.join(FIG_DIR, "rfm_correlation.png"))

    # Save
    print("Saving rfm.csv...")
    save_rfm(rfm, RFM_PATH)

    print("\nDone.")
