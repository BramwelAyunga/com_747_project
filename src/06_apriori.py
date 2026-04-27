"""
06_apriori.py
Market basket analysis using Apriori on UK transactions from
the cleaned Online Retail II dataset.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from mlxtend.frequent_patterns import apriori, association_rules

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH  = os.path.join(BASE_DIR, "data", "processed", "cleaned.csv")
RES_DIR   = os.path.join(BASE_DIR, "outputs", "results")
FIG_DIR   = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

RANDOM_STATE = 42


# ── 1. Load and filter to UK ───────────────────────────────────────────────────
def load_uk(path: str) -> pd.DataFrame:
    """Load cleaned CSV and filter to United Kingdom transactions only."""
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    df_uk = df[df["Country"] == "United Kingdom"].copy()
    n_invoices = df_uk["InvoiceNo"].nunique()
    print(f"UK rows     : {len(df_uk):,}")
    print(f"UK invoices : {n_invoices:,}\n")
    return df_uk, n_invoices


# ── 2. Optional sampling ───────────────────────────────────────────────────────
def maybe_sample(df: pd.DataFrame, n_invoices: int) -> pd.DataFrame:
    """
    If unique invoices exceed 50,000, sample 100,000 rows (random_state=42).
    Prints whether sampling was applied.
    """
    if n_invoices > 50_000:
        df = df.sample(n=100_000, random_state=RANDOM_STATE)
        print(f"Sampling applied  -> kept 100,000 rows "
              f"({df['InvoiceNo'].nunique():,} invoices).")
    else:
        print("No sampling applied — invoice count within limit.")
    print()
    return df


# ── 3. Build basket matrix ─────────────────────────────────────────────────────
def build_basket(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot to invoice x product matrix, binarise (True/False).
    Drops the POSTAGE item if present.
    """
    basket = (
        df.groupby(["InvoiceNo", "Description"])["Quantity"]
        .sum()
        .unstack(fill_value=0)
    )

    if "POSTAGE" in basket.columns:
        basket = basket.drop(columns=["POSTAGE"])
        print("Dropped POSTAGE column.")

    basket = basket.map(lambda x: x > 0)

    print(f"Basket matrix : {basket.shape[0]:,} invoices x "
          f"{basket.shape[1]:,} products\n")
    return basket


# ── 4. Run Apriori ─────────────────────────────────────────────────────────────
def run_apriori(basket: pd.DataFrame) -> pd.DataFrame:
    """
    Run Apriori with min_support=0.02.
    Falls back to 0.01 if fewer than 20 frequent itemsets are returned.
    """
    for min_sup in (0.02, 0.01):
        freq = apriori(basket, min_support=min_sup, use_colnames=True)
        print(f"Apriori min_support={min_sup} -> "
              f"{len(freq):,} frequent itemsets found.")
        if len(freq) >= 20:
            break
        print("  Fewer than 20 itemsets, retrying with lower support...\n")
    print()
    return freq


# ── 5. Generate and filter association rules ───────────────────────────────────
def get_rules(freq: pd.DataFrame) -> pd.DataFrame:
    """
    Generate association rules (lift >= 1.0), filter to confidence >= 0.3,
    sort by lift descending.
    """
    rules = association_rules(freq, metric="lift", min_threshold=1.0)
    rules = rules[rules["confidence"] >= 0.3].sort_values("lift", ascending=False)
    rules = rules.reset_index(drop=True)
    print(f"Rules after confidence >= 0.3 filter : {len(rules):,}\n")
    return rules


def print_top10(rules: pd.DataFrame) -> None:
    """Print top 10 rules by lift with antecedents, consequents, support,
    confidence, lift."""
    top = rules.head(10).copy()
    top["antecedents"] = top["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    top["consequents"] = top["consequents"].apply(lambda x: ", ".join(sorted(x)))
    display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    print("=" * 90)
    print(" TOP 10 ASSOCIATION RULES (sorted by lift)")
    print("=" * 90)
    pd.set_option("display.max_colwidth", 45)
    pd.set_option("display.float_format", "{:.4f}".format)
    print(top[display_cols].to_string(index=True))
    print("=" * 90 + "\n")


# ── 6. Save rules CSV ──────────────────────────────────────────────────────────
def save_rules(rules: pd.DataFrame, out_path: str) -> None:
    """Save full rules dataframe to CSV, converting frozensets to strings."""
    out = rules.copy()
    out["antecedents"] = out["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    out["consequents"] = out["consequents"].apply(lambda x: ", ".join(sorted(x)))
    out.to_csv(out_path, index=False)
    print(f"  Saved -> {out_path}  ({len(out):,} rules)")


# ── 7. Scatter plot: support vs confidence, coloured by lift ──────────────────
def plot_scatter(rules: pd.DataFrame, out_path: str) -> None:
    """Scatter plot of support vs confidence with lift as colour and size."""
    lift_vals = rules["lift"].values
    norm_size = (lift_vals - lift_vals.min()) / (lift_vals.max() - lift_vals.min() + 1e-9)
    sizes = 20 + norm_size * 200

    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(
        rules["support"], rules["confidence"],
        c=lift_vals, s=sizes,
        cmap="plasma", alpha=0.7, edgecolors="none"
    )
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("Lift", fontsize=10)
    ax.set_title("Association Rules: Support vs Confidence (colour = Lift)", fontsize=12)
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 8. Top 10 rules horizontal bar chart ──────────────────────────────────────
def plot_top10_rules(rules: pd.DataFrame, out_path: str) -> None:
    """Horizontal bar chart of top 10 rules by lift, labelled as A -> B."""
    top = rules.head(10).copy()
    top["antecedents"] = top["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    top["consequents"] = top["consequents"].apply(lambda x: ", ".join(sorted(x)))
    top["label"] = top["antecedents"].str[:30] + " -> " + top["consequents"].str[:30]
    top = top.sort_values("lift")

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.barh(top["label"], top["lift"], color="mediumpurple")
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in top["lift"]],
                 padding=4, fontsize=8)
    ax.set_title("Top 10 Association Rules by Lift", fontsize=13)
    ax.set_xlabel("Lift")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Load UK data
    df_uk, n_invoices = load_uk(CSV_PATH)

    # 2. Sample if needed
    df_uk = maybe_sample(df_uk, n_invoices)

    # 3. Basket matrix
    basket = build_basket(df_uk)

    # 4. Apriori
    freq = run_apriori(basket)

    # 5. Rules
    rules = get_rules(freq)
    print_top10(rules)

    # 6. Save CSV
    print("Saving association rules CSV...")
    save_rules(rules, os.path.join(RES_DIR, "association_rules.csv"))

    # 7. Scatter plot
    print("Saving scatter plot...")
    plot_scatter(rules, os.path.join(FIG_DIR, "apriori_scatter.png"))

    # 8. Top 10 bar chart
    print("Saving top 10 rules bar chart...")
    plot_top10_rules(rules, os.path.join(FIG_DIR, "top10_rules.png"))

    print("\nDone.")
