"""
Zomato Bangalore Restaurant Analysis - EDA & Visualization
==========================================================
Dataset: https://www.kaggle.com/datasets/himanshupoddar/zomato-bangalore-restaurants
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

# ── Aesthetics ────────────────────────────────────────────────────────────────
PALETTE   = ["#E23744", "#FC6C3F", "#FFBE0B", "#3A86FF", "#8338EC", "#06D6A0"]
BG_COLOR  = "#0F0F0F"
TEXT_COL  = "#F2F2F2"
GRID_COL  = "#2A2A2A"
ACC_RED   = "#E23744"

plt.rcParams.update({
    "figure.facecolor": BG_COLOR,
    "axes.facecolor":   BG_COLOR,
    "axes.edgecolor":   GRID_COL,
    "axes.labelcolor":  TEXT_COL,
    "xtick.color":      TEXT_COL,
    "ytick.color":      TEXT_COL,
    "text.color":       TEXT_COL,
    "grid.color":       GRID_COL,
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
})

os.makedirs("plots", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(path: str = "zomato.csv") -> pd.DataFrame:
    """Load the Zomato dataset and perform cleaning."""
    print("=" * 60)
    print("  ZOMATO BANGALORE RESTAURANT EDA")
    print("=" * 60)

    df = pd.read_csv(path)
    print(f"\n✔ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")

    # --- column normalisation ---
    df.columns = (df.columns
                    .str.strip()
                    .str.lower()
                    .str.replace(" ", "_")
                    .str.replace("/", "_"))

    # rename common variants
    rename_map = {
        "approx_cost(for_two_people)": "cost_for_two",
        "listed_in(type)":             "listed_type",
        "listed_in(city)":             "listed_city",
        "rate":                        "rating",
    }
    df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns},
              inplace=True)

    # --- rating ---
    if "rating" in df.columns:
        df["rating"] = (df["rating"]
                        .astype(str)
                        .str.replace("/5", "", regex=False)
                        .str.strip())
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        df = df[df["rating"] != 0]          # remove 0-rated entries

    # --- cost ---
    if "cost_for_two" in df.columns:
        df["cost_for_two"] = (df["cost_for_two"]
                              .astype(str)
                              .str.replace(",", "", regex=False)
                              .str.strip())
        df["cost_for_two"] = pd.to_numeric(df["cost_for_two"], errors="coerce")

    # --- votes ---
    if "votes" in df.columns:
        df["votes"] = pd.to_numeric(df["votes"], errors="coerce")

    # --- online_order / book_table ---
    for col in ["online_order", "book_table"]:
        if col in df.columns:
            df[col] = df[col].map({"Yes": True, "No": False})

    df.drop_duplicates(inplace=True)
    df.dropna(subset=["rating"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"✔ After cleaning: {df.shape[0]:,} rows × {df.shape[1]} columns\n")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 2. EXPLORATORY OVERVIEW
# ─────────────────────────────────────────────────────────────────────────────

def print_overview(df: pd.DataFrame) -> None:
    print("─" * 60)
    print("DATASET OVERVIEW")
    print("─" * 60)
    print(df.dtypes.to_string())
    print(f"\nNull values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nBasic stats:\n{df[['rating','cost_for_two','votes']].describe().round(2)}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def _save(fig: plt.Figure, name: str) -> None:
    path = f"plots/{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  ✔ Saved → {path}")


# ── 3a. Rating distribution ──────────────────────────────────────────────────
def plot_rating_distribution(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Restaurant Rating Distribution", fontsize=16,
                 fontweight="bold", color=TEXT_COL, y=1.02)

    # histogram
    ax = axes[0]
    ax.hist(df["rating"].dropna(), bins=30, color=ACC_RED,
            edgecolor=BG_COLOR, linewidth=0.5)
    ax.set_title("Histogram of Ratings", color=TEXT_COL)
    ax.set_xlabel("Rating"); ax.set_ylabel("Count")
    ax.axvline(df["rating"].mean(), color="#FFBE0B", linewidth=2,
               linestyle="--", label=f"Mean: {df['rating'].mean():.2f}")
    ax.legend()
    ax.grid(True, axis="y")

    # box plot by rating bucket
    ax2 = axes[1]
    df["rating_bucket"] = pd.cut(df["rating"],
                                 bins=[0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
                                 labels=["≤2.5","2.5-3","3-3.5","3.5-4","4-4.5","4.5-5"])
    counts = df["rating_bucket"].value_counts().sort_index()
    bars = ax2.bar(counts.index.astype(str), counts.values,
                   color=PALETTE[:len(counts)], edgecolor=BG_COLOR, linewidth=0.5)
    for b in bars:
        ax2.text(b.get_x() + b.get_width()/2, b.get_height() + 50,
                 f"{int(b.get_height()):,}", ha="center", fontsize=8,
                 color=TEXT_COL)
    ax2.set_title("Count per Rating Bucket", color=TEXT_COL)
    ax2.set_xlabel("Rating Bucket"); ax2.set_ylabel("Number of Restaurants")
    ax2.grid(True, axis="y")

    plt.tight_layout()
    _save(fig, "01_rating_distribution")


# ── 3b. Top locations ────────────────────────────────────────────────────────
def plot_top_locations(df: pd.DataFrame, top_n: int = 15) -> None:
    loc_col = next((c for c in ["location", "listed_city"] if c in df.columns), None)
    if loc_col is None:
        print("  ⚠ No location column found – skipping."); return

    top = df[loc_col].value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(top))]
    bars = ax.barh(top.index[::-1], top.values[::-1],
                   color=colors[::-1], edgecolor=BG_COLOR, linewidth=0.4)
    for b in bars:
        ax.text(b.get_width() + 20, b.get_y() + b.get_height()/2,
                f"{int(b.get_width()):,}", va="center", fontsize=8, color=TEXT_COL)
    ax.set_title(f"Top {top_n} Restaurant Locations in Bangalore",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Restaurants")
    ax.grid(True, axis="x")
    plt.tight_layout()
    _save(fig, "02_top_locations")


# ── 3c. Top cuisines ─────────────────────────────────────────────────────────
def plot_top_cuisines(df: pd.DataFrame, top_n: int = 15) -> None:
    if "cuisines" not in df.columns:
        print("  ⚠ No cuisines column – skipping."); return

    # explode multi-cuisine entries
    cuisine_series = (df["cuisines"]
                      .dropna()
                      .str.split(",")
                      .explode()
                      .str.strip())
    top = cuisine_series.value_counts().head(top_n)

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(top.index[::-1], top.values[::-1],
                   color=[PALETTE[i % len(PALETTE)] for i in range(len(top))][::-1],
                   edgecolor=BG_COLOR, linewidth=0.4)
    for b in bars:
        ax.text(b.get_width() + 10, b.get_y() + b.get_height()/2,
                f"{int(b.get_width()):,}", va="center", fontsize=8, color=TEXT_COL)
    ax.set_title(f"Top {top_n} Cuisines in Bangalore",
                 fontsize=14, fontweight="bold")
    ax.set_xlabel("Number of Restaurants")
    ax.grid(True, axis="x")
    plt.tight_layout()
    _save(fig, "03_top_cuisines")


# ── 3d. Online order & table booking ─────────────────────────────────────────
def plot_service_features(df: pd.DataFrame) -> None:
    cols = [c for c in ["online_order", "book_table"] if c in df.columns]
    if not cols:
        print("  ⚠ Service-feature columns not found – skipping."); return

    fig, axes = plt.subplots(1, len(cols), figsize=(6 * len(cols), 5))
    if len(cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, cols):
        counts = df[col].value_counts()
        labels = ["Yes", "No"]
        sizes  = [counts.get(True, 0), counts.get(False, 0)]
        wedge_props = dict(width=0.5, edgecolor=BG_COLOR, linewidth=2)
        ax.pie(sizes, labels=labels, autopct="%1.1f%%",
               colors=[ACC_RED, "#3A86FF"],
               wedgeprops=wedge_props, startangle=90,
               textprops={"color": TEXT_COL, "fontsize": 11})
        title = col.replace("_", " ").title()
        ax.set_title(title, fontsize=13, fontweight="bold")

    fig.suptitle("Online Order & Table Booking Availability",
                 fontsize=15, fontweight="bold", y=1.03)
    plt.tight_layout()
    _save(fig, "04_service_features")


# ── 3e. Cost distribution ────────────────────────────────────────────────────
def plot_cost_distribution(df: pd.DataFrame) -> None:
    if "cost_for_two" not in df.columns:
        print("  ⚠ cost_for_two not found – skipping."); return

    cost = df["cost_for_two"].dropna()
    cost = cost[cost < cost.quantile(0.99)]   # remove extreme outliers

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Cost for Two People (₹)", fontsize=15,
                 fontweight="bold", y=1.02)

    ax = axes[0]
    ax.hist(cost, bins=40, color="#3A86FF", edgecolor=BG_COLOR, linewidth=0.4)
    ax.axvline(cost.median(), color="#FFBE0B", linestyle="--", linewidth=2,
               label=f"Median: ₹{cost.median():,.0f}")
    ax.set_title("Distribution of Cost for Two"); ax.set_xlabel("Cost (₹)")
    ax.set_ylabel("Count"); ax.legend(); ax.grid(True, axis="y")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"₹{int(x):,}"))

    ax2 = axes[1]
    bins = [0, 200, 400, 600, 800, 1000, 1500, 2000, 3000]
    labels_b = ["≤200","200-400","400-600","600-800",
                "800-1k","1k-1.5k","1.5k-2k","2k+"]
    df["cost_bucket"] = pd.cut(cost, bins=bins, labels=labels_b)
    cb = df["cost_bucket"].value_counts().sort_index()
    ax2.bar(cb.index.astype(str), cb.values,
            color=[PALETTE[i % len(PALETTE)] for i in range(len(cb))],
            edgecolor=BG_COLOR, linewidth=0.4)
    ax2.set_title("Restaurants by Cost Bucket")
    ax2.set_xlabel("Cost Bucket"); ax2.set_ylabel("Count")
    ax2.tick_params(axis="x", rotation=30); ax2.grid(True, axis="y")

    plt.tight_layout()
    _save(fig, "05_cost_distribution")


# ── 3f. Rating vs Cost scatter ───────────────────────────────────────────────
def plot_rating_vs_cost(df: pd.DataFrame) -> None:
    needed = {"rating", "cost_for_two"}
    if not needed.issubset(df.columns):
        print("  ⚠ Missing columns for scatter – skipping."); return

    sub = df[["rating", "cost_for_two", "votes"]].dropna()
    sub = sub[sub["cost_for_two"] < sub["cost_for_two"].quantile(0.99)]

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(sub["cost_for_two"], sub["rating"],
                    c=sub["votes"] if "votes" in sub.columns else ACC_RED,
                    cmap="YlOrRd", alpha=0.35, s=15, linewidths=0)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Number of Votes", color=TEXT_COL)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COL)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_COL)

    ax.set_title("Rating vs Cost for Two (colored by votes)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Cost for Two (₹)"); ax.set_ylabel("Rating")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: f"₹{int(x):,}"))
    ax.grid(True)
    plt.tight_layout()
    _save(fig, "06_rating_vs_cost")


# ── 3g. Top rated locations (avg rating) ─────────────────────────────────────
def plot_avg_rating_by_location(df: pd.DataFrame, top_n: int = 15) -> None:
    loc_col = next((c for c in ["location", "listed_city"] if c in df.columns), None)
    if loc_col is None or "rating" not in df.columns:
        return

    avg = (df.groupby(loc_col)["rating"]
             .agg(["mean", "count"])
             .query("count >= 50")
             .sort_values("mean", ascending=False)
             .head(top_n))

    fig, ax = plt.subplots(figsize=(12, 6))
    bars = ax.barh(avg.index[::-1], avg["mean"].values[::-1],
                   color=[PALETTE[i % len(PALETTE)] for i in range(len(avg))][::-1],
                   edgecolor=BG_COLOR, linewidth=0.4)
    for b in bars:
        ax.text(b.get_width() + 0.01, b.get_y() + b.get_height()/2,
                f"{b.get_width():.2f}", va="center", fontsize=8, color=TEXT_COL)
    ax.set_xlim(2.5, 5.0)
    ax.set_title(f"Top {top_n} Locations by Average Rating (min 50 restaurants)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Average Rating")
    ax.grid(True, axis="x")
    plt.tight_layout()
    _save(fig, "07_avg_rating_by_location")


# ── 3h. Restaurant type breakdown ────────────────────────────────────────────
def plot_restaurant_types(df: pd.DataFrame) -> None:
    type_col = next((c for c in ["rest_type", "listed_type"] if c in df.columns), None)
    if type_col is None:
        print("  ⚠ No restaurant-type column – skipping."); return

    top = df[type_col].value_counts().head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(top.index, top.values,
                  color=[PALETTE[i % len(PALETTE)] for i in range(len(top))],
                  edgecolor=BG_COLOR, linewidth=0.4)
    for b in bars:
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 30,
                f"{int(b.get_height()):,}", ha="center", fontsize=8, color=TEXT_COL)
    ax.set_title("Top Restaurant Types", fontsize=13, fontweight="bold")
    ax.set_xlabel("Type"); ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=25); ax.grid(True, axis="y")
    plt.tight_layout()
    _save(fig, "08_restaurant_types")


# ── 3i. Votes vs Rating (top 20 most-voted) ──────────────────────────────────
def plot_top_voted(df: pd.DataFrame, top_n: int = 20) -> None:
    if "votes" not in df.columns or "name" not in df.columns:
        return

    top = df.nlargest(top_n, "votes")[["name", "votes", "rating"]].reset_index(drop=True)
    colors = [ACC_RED if r >= 4.0 else "#3A86FF" for r in top["rating"]]

    fig, ax = plt.subplots(figsize=(12, 7))
    bars = ax.barh(top["name"][::-1], top["votes"][::-1],
                   color=colors[::-1], edgecolor=BG_COLOR, linewidth=0.4)
    for b, r in zip(bars, top["rating"][::-1]):
        ax.text(b.get_width() + 100, b.get_y() + b.get_height()/2,
                f"★{r:.1f}", va="center", fontsize=8, color=TEXT_COL)
    ax.set_title(f"Top {top_n} Most-Voted Restaurants",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Votes")
    ax.grid(True, axis="x")

    # legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=ACC_RED,   label="Rating ≥ 4.0"),
                       Patch(facecolor="#3A86FF", label="Rating < 4.0")]
    ax.legend(handles=legend_elements, loc="lower right")
    plt.tight_layout()
    _save(fig, "09_top_voted_restaurants")


# ── 3j. Correlation heatmap ──────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    num_df = df.select_dtypes(include="number").dropna()
    if num_df.shape[1] < 2:
        return

    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
                annot=True, fmt=".2f", linewidths=0.5,
                linecolor=BG_COLOR, ax=ax,
                annot_kws={"size": 9, "color": TEXT_COL},
                cbar_kws={"shrink": 0.8})
    ax.set_facecolor(BG_COLOR)
    ax.figure.axes[-1].tick_params(colors=TEXT_COL)
    ax.set_title("Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save(fig, "10_correlation_heatmap")


# ─────────────────────────────────────────────────────────────────────────────
# 4. SUMMARY STATS
# ─────────────────────────────────────────────────────────────────────────────

def print_insights(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  KEY INSIGHTS")
    print("=" * 60)

    print(f"\n📊 Total restaurants analysed : {len(df):,}")

    if "rating" in df.columns:
        print(f"⭐ Average rating             : {df['rating'].mean():.2f} / 5")
        print(f"⭐ Median rating              : {df['rating'].median():.2f} / 5")
        top_rated = (df["rating"] >= 4.0).sum()
        print(f"⭐ Restaurants rated ≥ 4.0    : {top_rated:,} "
              f"({top_rated/len(df)*100:.1f}%)")

    if "cost_for_two" in df.columns:
        med_cost = df["cost_for_two"].median()
        print(f"💰 Median cost for two        : ₹{med_cost:,.0f}")

    for col in ["online_order", "book_table"]:
        if col in df.columns:
            yes_pct = df[col].mean() * 100
            label = col.replace("_", " ").title()
            print(f"📱 {label:28s}: {yes_pct:.1f}% available")

    loc_col = next((c for c in ["location", "listed_city"] if c in df.columns), None)
    if loc_col:
        top_loc = df[loc_col].value_counts().idxmax()
        print(f"📍 Most restaurants in       : {top_loc}")

    if "cuisines" in df.columns:
        top_cui = (df["cuisines"].dropna().str.split(",")
                   .explode().str.strip().value_counts().idxmax())
        print(f"🍽️  Most popular cuisine       : {top_cui}")

    print("\n✅ All plots saved to ./plots/\n")


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = load_and_clean("zomato.csv")
    print_overview(df)

    print("\nGenerating visualisations …")
    plot_rating_distribution(df)
    plot_top_locations(df)
    plot_top_cuisines(df)
    plot_service_features(df)
    plot_cost_distribution(df)
    plot_rating_vs_cost(df)
    plot_avg_rating_by_location(df)
    plot_restaurant_types(df)
    plot_top_voted(df)
    plot_correlation_heatmap(df)

    print_insights(df)
