"""
01_load_clean.py
Load, inspect, clean, and save the Online Retail II dataset.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.join(os.path.dirname(__file__), "..")
RAW_PATH    = os.path.join(BASE_DIR, "data", "raw", "online_retail_II.xlsx")
PROC_DIR    = os.path.join(BASE_DIR, "data", "processed")
FIG_DIR     = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(FIG_DIR,  exist_ok=True)


# ── 1. Load ────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load both sheets from the xlsx and concatenate them."""
    print("Loading sheets — this may take a moment...")
    df_09 = pd.read_excel(path, sheet_name="Year 2009-2010", engine="openpyxl")
    df_10 = pd.read_excel(path, sheet_name="Year 2010-2011", engine="openpyxl")
    df = pd.concat([df_09, df_10], ignore_index=True)
    print(f"  Sheet 2009-2010 : {df_09.shape[0]:,} rows")
    print(f"  Sheet 2010-2011 : {df_10.shape[0]:,} rows")
    print(f"  Combined        : {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    return df


# ── 2. Inspect ─────────────────────────────────────────────────────────────────
def inspect_data(df: pd.DataFrame) -> None:
    """Print shape, dtypes, and missing-value percentages."""
    print("=" * 55)
    print("INITIAL INSPECTION")
    print("=" * 55)
    print(f"Shape : {df.shape[0]:,} rows × {df.shape[1]} columns\n")

    print("Dtypes:")
    print(df.dtypes.to_string())

    missing = df.isnull().sum()
    missing_pct = missing / len(df) * 100
    miss_df = pd.DataFrame({"Missing": missing, "Pct (%)": missing_pct.round(2)})
    print("\nMissing values:")
    print(miss_df[miss_df["Missing"] > 0].to_string())
    print()


# ── 3. Missing-values bar chart ────────────────────────────────────────────────
def plot_missing(df: pd.DataFrame, out_path: str) -> None:
    """Save a bar chart of missing-value percentages to out_path."""
    miss_pct = df.isnull().mean() * 100
    miss_pct = miss_pct[miss_pct > 0].sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=miss_pct.index, y=miss_pct.values, hue=miss_pct.index,
                ax=ax, palette="Reds_r", legend=False)
    ax.set_title("Missing Values (% of rows)")
    ax.set_ylabel("% Missing")
    ax.set_xlabel("")
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f%%"))
    for bar, val in zip(ax.patches, miss_pct.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.2,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 4. Clean ───────────────────────────────────────────────────────────────────
def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Apply cleaning steps in order and record rows removed at each step.
    Returns (cleaned_df, summary_dict).
    """
    summary = {}
    start = len(df)

    # — Fix dtypes
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Customer ID"] = df["Customer ID"].astype(str)
    df.rename(columns={"Customer ID": "CustomerID"}, inplace=True)

    # — Drop missing / 'nan' CustomerID
    before = len(df)
    df = df[~df["CustomerID"].isin(["nan", "NaN", ""])]
    df = df[df["CustomerID"].notna()]
    removed = before - len(df)
    summary["Missing CustomerID"] = (removed, removed / start * 100)

    # — Remove cancellations (Invoice starts with 'C')
    before = len(df)
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    removed = before - len(df)
    summary["Cancellations (Invoice~'C')"] = (removed, removed / start * 100)

    # — Remove Quantity <= 0
    before = len(df)
    df = df[df["Quantity"] > 0]
    removed = before - len(df)
    summary["Quantity <= 0"] = (removed, removed / start * 100)

    # — Remove Price <= 0
    before = len(df)
    df = df[df["Price"] > 0]
    removed = before - len(df)
    summary["Price <= 0"] = (removed, removed / start * 100)

    # — Derived column
    df["TotalPrice"] = df["Quantity"] * df["Price"]

    # — Rename remaining columns
    df.rename(columns={"Invoice": "InvoiceNo", "Price": "UnitPrice"}, inplace=True)

    df.reset_index(drop=True, inplace=True)
    return df, summary


# ── 5. Cleaning summary ────────────────────────────────────────────────────────
def print_cleaning_summary(df_raw: pd.DataFrame, df_clean: pd.DataFrame,
                            summary: dict) -> None:
    """Print rows removed at each cleaning step with counts and percentages."""
    total = len(df_raw)
    print("=" * 55)
    print("CLEANING SUMMARY")
    print("=" * 55)
    print(f"  Raw rows   : {total:>10,}")
    for step, (n, pct) in summary.items():
        print(f"  Removed ({step:<32}) : {n:>8,}  ({pct:5.2f}%)")
    kept = len(df_clean)
    print(f"  Clean rows : {kept:>10,}  ({kept/total*100:.2f}% retained)")
    print()


# ── 6. Distribution plots ──────────────────────────────────────────────────────
def plot_distributions(df: pd.DataFrame, out_path: str) -> None:
    """
    Save distribution plots for Quantity and UnitPrice clipped at the
    99th percentile to out_path.
    """
    q99_qty   = df["Quantity"].quantile(0.99)
    q99_price = df["UnitPrice"].quantile(0.99)

    qty_clipped   = df["Quantity"].clip(upper=q99_qty)
    price_clipped = df["UnitPrice"].clip(upper=q99_price)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    sns.histplot(qty_clipped, bins=50, kde=True, ax=axes[0], color="steelblue")
    axes[0].set_title(f"Quantity (clipped at 99th pct ~ {q99_qty:.0f})")
    axes[0].set_xlabel("Quantity")

    sns.histplot(price_clipped, bins=50, kde=True, ax=axes[1], color="seagreen")
    axes[1].set_title(f"UnitPrice (clipped at 99th pct ~ {q99_price:.2f})")
    axes[1].set_xlabel("UnitPrice (£)")

    plt.suptitle("Post-Cleaning Distributions", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 7. Save ────────────────────────────────────────────────────────────────────
def save_cleaned(df: pd.DataFrame, out_path: str) -> None:
    """Save the cleaned dataframe to a CSV file."""
    df.to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}  ({len(df):,} rows)")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load
    df_raw = load_data(RAW_PATH)

    # 2. Inspect
    inspect_data(df_raw)

    # 3. Missing-values chart
    print("Saving missing-values chart...")
    plot_missing(df_raw, os.path.join(FIG_DIR, "missing_values.png"))
    print()

    # 4 & 5. Clean + summary
    df_clean, summary = clean_data(df_raw.copy())
    print_cleaning_summary(df_raw, df_clean, summary)

    # 6. Distribution plots
    print("Saving distribution plots...")
    plot_distributions(df_clean, os.path.join(FIG_DIR, "quantity_price_distributions.png"))
    print()

    # 7. Save
    print("Saving cleaned CSV...")
    save_cleaned(df_clean, os.path.join(PROC_DIR, "cleaned.csv"))
    print("\nDone.")
