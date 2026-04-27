"""
02_eda.py
Exploratory Data Analysis on the cleaned Online Retail II dataset.
Produces six visualisations and a statistics summary table.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.join(os.path.dirname(__file__), "..")
CSV_PATH  = os.path.join(BASE_DIR, "data", "processed", "cleaned.csv")
FIG_DIR   = os.path.join(BASE_DIR, "outputs", "figures")

os.makedirs(FIG_DIR, exist_ok=True)

PALETTE = "steelblue"


# ── Load ───────────────────────────────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    """Load cleaned CSV and parse InvoiceDate."""
    df = pd.read_csv(path, parse_dates=["InvoiceDate"])
    print(f"Loaded {len(df):,} rows from {path}\n")
    return df


# ── 1. Monthly revenue ─────────────────────────────────────────────────────────
def plot_monthly_revenue(df: pd.DataFrame, out_path: str) -> str:
    """
    Line chart of monthly total revenue.
    Annotates the peak month and returns its label.
    """
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")
    monthly = df.groupby("YearMonth")["TotalPrice"].sum().sort_index()

    peak_idx  = monthly.idxmax()
    peak_val  = monthly[peak_idx]
    peak_label = str(peak_idx)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(monthly.index.astype(str), monthly.values, marker="o",
            linewidth=2, color=PALETTE, markersize=4)
    ax.fill_between(range(len(monthly)), monthly.values, alpha=0.15, color=PALETTE)

    peak_pos = list(monthly.index).index(peak_idx)
    ax.annotate(
        f"Peak\n{peak_label}\n£{peak_val:,.0f}",
        xy=(peak_pos, peak_val),
        xytext=(peak_pos - 2, peak_val * 0.92),
        arrowprops=dict(arrowstyle="->", color="crimson"),
        color="crimson", fontsize=9, ha="center"
    )

    ax.set_title("Monthly Total Revenue", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (GBP)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(monthly.index.astype(str), rotation=45, ha="right", fontsize=8)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    return peak_label


# ── 2. Top 10 countries by revenue (excl. UK) ──────────────────────────────────
def plot_top10_countries(df: pd.DataFrame, out_path: str) -> str:
    """
    Horizontal bar chart of top 10 countries by total revenue, excluding UK.
    Returns the name of the top country.
    """
    country_rev = (
        df[df["Country"] != "United Kingdom"]
        .groupby("Country")["TotalPrice"].sum()
        .nlargest(10)
        .sort_values()
    )
    top_country = country_rev.idxmax()

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(country_rev.index, country_rev.values, color=PALETTE)
    ax.bar_label(bars, labels=[f"£{v:,.0f}" for v in country_rev.values],
                 padding=4, fontsize=8)
    ax.set_title("Top 10 Countries by Revenue (excl. United Kingdom)", fontsize=13)
    ax.set_xlabel("Total Revenue (GBP)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    return top_country


# ── 3. Top 10 products by revenue ─────────────────────────────────────────────
def plot_top10_products(df: pd.DataFrame, out_path: str) -> str:
    """
    Horizontal bar chart of top 10 products by total revenue.
    Trims Description labels to 40 characters.
    Returns the best-selling product description.
    """
    prod_rev = (
        df.groupby("Description")["TotalPrice"].sum()
        .nlargest(10)
        .sort_values()
    )
    best_product = prod_rev.idxmax()

    labels = [d[:40] for d in prod_rev.index]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(labels, prod_rev.values, color="seagreen")
    ax.bar_label(bars, labels=[f"£{v:,.0f}" for v in prod_rev.values],
                 padding=4, fontsize=8)
    ax.set_title("Top 10 Products by Revenue", fontsize=13)
    ax.set_xlabel("Total Revenue (GBP)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"£{x:,.0f}"))
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")
    return best_product


# ── 4. Orders per customer histogram ──────────────────────────────────────────
def plot_orders_per_customer(df: pd.DataFrame, out_path: str) -> None:
    """
    Histogram of unique invoices per customer clipped at the 99th percentile.
    Adds vertical lines for mean and median.
    """
    orders_per_cust = df.groupby("CustomerID")["InvoiceNo"].nunique()
    clip_val = orders_per_cust.quantile(0.99)
    clipped  = orders_per_cust.clip(upper=clip_val)

    mean_val   = clipped.mean()
    median_val = clipped.median()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(clipped, bins=50, color=PALETTE, edgecolor="white", linewidth=0.4)
    ax.axvline(mean_val,   color="crimson",  linestyle="--", linewidth=1.5,
               label=f"Mean   {mean_val:.1f}")
    ax.axvline(median_val, color="darkorange", linestyle="-",  linewidth=1.5,
               label=f"Median {median_val:.1f}")
    ax.set_title(f"Orders per Customer (clipped at 99th pct ~ {clip_val:.0f})", fontsize=13)
    ax.set_xlabel("Number of Orders")
    ax.set_ylabel("Number of Customers")
    ax.legend()
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 5. UK vs rest-of-world pie ─────────────────────────────────────────────────
def plot_uk_vs_world(df: pd.DataFrame, out_path: str) -> None:
    """Pie chart comparing UK revenue vs rest-of-world revenue."""
    uk_rev    = df[df["Country"] == "United Kingdom"]["TotalPrice"].sum()
    world_rev = df[df["Country"] != "United Kingdom"]["TotalPrice"].sum()

    fig, ax = plt.subplots(figsize=(7, 7))
    wedges, texts, autotexts = ax.pie(
        [uk_rev, world_rev],
        labels=["United Kingdom", "Rest of World"],
        autopct="%1.1f%%",
        startangle=140,
        colors=["steelblue", "seagreen"],
        wedgeprops=dict(linewidth=1.2, edgecolor="white")
    )
    for at in autotexts:
        at.set_fontsize(11)
    ax.set_title("Revenue: UK vs Rest of World", fontsize=13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── 6. Hourly orders bar chart ─────────────────────────────────────────────────
def plot_hourly_orders(df: pd.DataFrame, out_path: str) -> None:
    """Bar chart of number of unique invoices by hour of day."""
    df["Hour"] = df["InvoiceDate"].dt.hour
    hourly = df.groupby("Hour")["InvoiceNo"].nunique()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(hourly.index, hourly.values, color="mediumpurple", edgecolor="white",
           linewidth=0.4)
    ax.set_title("Orders by Hour of Day", fontsize=13)
    ax.set_xlabel("Hour (0-23)")
    ax.set_ylabel("Number of Orders")
    ax.set_xticks(range(0, 24))
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved -> {out_path}")


# ── Summary statistics ─────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame, peak_month: str,
                  top_country: str, best_product: str) -> None:
    """Print a formatted statistics summary table."""
    total_revenue   = df["TotalPrice"].sum()
    total_orders    = df["InvoiceNo"].nunique()
    total_customers = df["CustomerID"].nunique()
    total_products  = df["Description"].nunique()
    avg_order_val   = df.groupby("InvoiceNo")["TotalPrice"].sum().mean()

    rows = [
        ("Total Revenue",              f"GBP {total_revenue:>15,.2f}"),
        ("Total Orders",               f"    {total_orders:>15,}"),
        ("Total Customers",            f"    {total_customers:>15,}"),
        ("Total Products",             f"    {total_products:>15,}"),
        ("Most Popular Country (excl UK)", f"    {top_country:>15}"),
        ("Best Selling Product",       f"    {best_product[:40]:>40}"),
        ("Peak Revenue Month",         f"    {peak_month:>15}"),
        ("Average Order Value",        f"GBP {avg_order_val:>15,.2f}"),
    ]

    width = 62
    print("\n" + "=" * width)
    print(" STATISTICS SUMMARY")
    print("=" * width)
    for label, value in rows:
        print(f"  {label:<35} {value}")
    print("=" * width + "\n")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data(CSV_PATH)

    print("Generating plots...")

    peak_month  = plot_monthly_revenue(
        df, os.path.join(FIG_DIR, "monthly_revenue.png"))

    top_country = plot_top10_countries(
        df, os.path.join(FIG_DIR, "top10_countries.png"))

    best_product = plot_top10_products(
        df, os.path.join(FIG_DIR, "top10_products.png"))

    plot_orders_per_customer(
        df, os.path.join(FIG_DIR, "orders_per_customer.png"))

    plot_uk_vs_world(
        df, os.path.join(FIG_DIR, "uk_vs_world.png"))

    plot_hourly_orders(
        df, os.path.join(FIG_DIR, "hourly_orders.png"))

    print_summary(df, peak_month, top_country, best_product)

    print("Done.")
