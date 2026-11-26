"""Clean and visualise sales_data.csv.

Usage:
    python clean_and_visualize.py
Outputs:
    sales_data_clean.csv
    charts/*.png
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RAW_FILE = "sales_data.csv"
CLEAN_FILE = "sales_data_clean.csv"
CHART_DIR = Path("charts")

COUNTRY_MAP = {
    "uae": "UAE",
    "in": "India", "india": "India",
    "de": "Germany", "germany": "Germany",
    "uk": "UK", "great britain": "UK", "united kingdom": "UK", "gb": "UK",
    "us": "USA", "usa": "USA", "united states": "USA",
    "eg": "Egypt", "egypt": "Egypt", "eygpt": "Egypt",
}

CATEGORY_MAP = {
    "sport": "Sports", "sports": "Sports",
    "home": "Home",
    "clothing": "Clothing", "clothng": "Clothing",
    "electronics": "Electronics",
}


def parse_date(value):
    """Parse the mixed date formats found in the file."""
    if pd.isna(value):
        return pd.NaT
    s = str(value).strip()
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%d/%m/%Y", "%m-%d-%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return pd.NaT


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    print(f"Raw shape: {df.shape}")

    # Whitespace on all text columns
    for col in df.columns:
        if df[col].dtype == "object" or str(df[col].dtype) == "str":
            df[col] = df[col].str.strip()

    # Duplicates
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset="order_id", keep="first")
    print(f"Removed {before - len(df)} duplicate rows")

    # Dates
    df["order_date"] = df["order_date"].apply(parse_date)
    print(f"Unparseable dates: {df['order_date'].isna().sum()}")

    # Names -> Title Case
    df["customer_name"] = df["customer_name"].str.title()

    # Emails: lowercase, set invalid (e.g. missing '@') to NaN
    df["email"] = df["email"].str.lower()
    valid = df["email"].str.match(r"^[\w.+-]+@[\w-]+\.[\w.]+$", na=False)
    print(f"Invalid/missing emails set to NaN: {(~valid).sum()}")
    df.loc[~valid, "email"] = pd.NA

    # Standardise categoricals
    df["country"] = df["country"].str.lower().map(COUNTRY_MAP).fillna(df["country"])
    df["category"] = df["category"].str.lower().map(CATEGORY_MAP).fillna(df["category"])
    df["payment_method"] = df["payment_method"].str.title()
    df["product"] = df["product"].str.title()

    # Numeric columns
    df["unit_price"] = pd.to_numeric(
        df["unit_price"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )
    for col in ["quantity", "discount_pct", "shipping_days", "rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Invalid values -> NaN
    df.loc[df["quantity"] <= 0, "quantity"] = pd.NA
    df.loc[df["unit_price"] <= 0, "unit_price"] = pd.NA
    df.loc[~df["discount_pct"].between(0, 100), "discount_pct"] = pd.NA
    df.loc[df["shipping_days"] < 0, "shipping_days"] = pd.NA
    df.loc[~df["rating"].between(1, 5), "rating"] = pd.NA

    # Fill gaps: price by product median, discount with 0, quantity with median
    df["unit_price"] = df["unit_price"].fillna(
        df.groupby("product")["unit_price"].transform("median")
    )
    df["discount_pct"] = df["discount_pct"].fillna(0)
    df["quantity"] = df["quantity"].fillna(df["quantity"].median())
    # rating left as NaN on purpose (don't invent customer opinions)

    # Drop rows we cannot use for revenue analysis
    df = df.dropna(subset=["order_date", "unit_price", "quantity"])

    # Final types + revenue
    df["quantity"] = df["quantity"].astype(int)
    df["discount_pct"] = df["discount_pct"].astype(int)
    df["revenue"] = (
        df["quantity"] * df["unit_price"] * (1 - df["discount_pct"] / 100)
    ).round(2)
    df["month"] = df["order_date"].dt.to_period("M").dt.to_timestamp()

    print(f"Clean shape: {df.shape}")
    print("\nRemaining missing values:\n", df.isna().sum()[lambda s: s > 0])
    return df.sort_values("order_date").reset_index(drop=True)


def save(fig, name):
    CHART_DIR.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(CHART_DIR / f"{name}.png", dpi=150)
    plt.close(fig)


def visualize(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Monthly revenue
    monthly = df.groupby("month")["revenue"].sum()
    fig, ax = plt.subplots(figsize=(10, 5))
    monthly.plot(ax=ax, marker="o")
    ax.set(title="Monthly Revenue", xlabel="Month", ylabel="Revenue")
    save(fig, "01_monthly_revenue")

    # 2. Revenue by category
    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("category")["revenue"].sum().sort_values().plot.barh(ax=ax)
    ax.set(title="Revenue by Category", xlabel="Revenue", ylabel="")
    save(fig, "02_revenue_by_category")

    # 3. Revenue by country
    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("country")["revenue"].sum().sort_values().plot.barh(ax=ax)
    ax.set(title="Revenue by Country", xlabel="Revenue", ylabel="")
    save(fig, "03_revenue_by_country")

    # 4. Top 10 products
    fig, ax = plt.subplots(figsize=(8, 5))
    df.groupby("product")["revenue"].sum().nlargest(10).sort_values().plot.barh(ax=ax)
    ax.set(title="Top 10 Products by Revenue", xlabel="Revenue", ylabel="")
    save(fig, "04_top_products")

    # 5. Payment methods
    fig, ax = plt.subplots(figsize=(6, 6))
    df["payment_method"].value_counts().plot.pie(ax=ax, autopct="%1.1f%%")
    ax.set(title="Payment Methods", ylabel="")
    save(fig, "05_payment_methods")

    # 6. Rating distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.countplot(data=df, x="rating", ax=ax)
    ax.set(title="Rating Distribution", xlabel="Rating", ylabel="Orders")
    save(fig, "06_ratings")

    # 7. Shipping days vs rating
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=df, x="rating", y="shipping_days", ax=ax)
    ax.set(title="Shipping Days by Rating", xlabel="Rating", ylabel="Shipping days")
    save(fig, "07_shipping_vs_rating")

    # 8. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7, 6))
    num = df[["quantity", "unit_price", "discount_pct", "shipping_days", "rating", "revenue"]]
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Matrix")
    save(fig, "08_correlation")

    print(f"Charts saved to ./{CHART_DIR}/")


if __name__ == "__main__":
    raw = pd.read_csv(RAW_FILE)
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN_FILE, index=False)
    print(f"Saved {CLEAN_FILE}")
    visualize(cleaned)