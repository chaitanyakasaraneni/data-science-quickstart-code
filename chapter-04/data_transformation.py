"""
Chapter 4: Data Wrangling and Transformation
Section 4.2 - Techniques for Data Transformation

Demonstrates common data transformation techniques:
- Column renaming and standardization
- Date parsing and feature extraction
- Min-max normalization
- One-hot encoding
- Binning continuous variables
"""

import os

import numpy as np
import pandas as pd


def create_raw_data() -> pd.DataFrame:
    """Generate synthetic raw e-commerce data with common issues."""
    rng = np.random.default_rng(42)
    n = 100

    data = {
        "Order ID": range(1001, 1001 + n),
        "Customer Name": rng.choice(
            ["Alice Johnson", "Bob Smith", "Charlie Brown", "Diana Prince",
             "Eve Wilson", "Frank Miller", "Grace Lee", "Henry Davis"], n
        ),
        "Order Date": pd.date_range(
            "2023-01-05", periods=n, freq="3D"
        ).strftime("%m/%d/%Y"),
        "Product Category": rng.choice(
            ["electronics", "CLOTHING", "Home & Garden", "books", "Sports"], n
        ),
        "Amount": rng.uniform(5, 500, n).round(2),
        "Quantity": rng.integers(1, 10, n),
        "Customer Age": rng.integers(18, 70, n),
        "Shipping City": rng.choice(
            ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix",
             "Philadelphia", "San Antonio", "San Diego"], n
        ),
    }

    return pd.DataFrame(data)


def transform_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply a comprehensive transformation pipeline."""
    # Work on a copy so the caller's original data is not changed
    df = df.copy()

    print("=" * 60)
    print("ORIGINAL DATA")
    print("=" * 60)
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(df.head(3).to_string(index=False))

    # --- Step 1: Rename columns to snake_case ---
    print("\n" + "=" * 60)
    print("STEP 1: Standardize Column Names")
    print("=" * 60)
    df.columns = df.columns.str.lower().str.replace(" ", "_").str.replace("&", "and")
    print(f"  New columns: {list(df.columns)}")

    # --- Step 2: Parse dates and extract features ---
    print("\n" + "=" * 60)
    print("STEP 2: Parse Dates and Extract Temporal Features")
    print("=" * 60)
    df["order_date"] = pd.to_datetime(df["order_date"])
    df["order_year"] = df["order_date"].dt.year
    df["order_month"] = df["order_date"].dt.month
    df["order_day_of_week"] = df["order_date"].dt.day_name()
    df["order_quarter"] = df["order_date"].dt.quarter
    print("  Extracted: order_year, order_month, order_day_of_week, order_quarter")
    first_date = df["order_date"].min().date()
    last_date = df["order_date"].max().date()
    print(f"  Date range: {first_date} to {last_date}")

    # --- Step 3: Standardize categorical text ---
    print("\n" + "=" * 60)
    print("STEP 3: Standardize Categorical Text")
    print("=" * 60)
    df["product_category"] = df["product_category"].str.strip().str.title()
    print(f"  Categories: {sorted(df['product_category'].unique())}")

    # --- Step 4: Create derived features ---
    print("\n" + "=" * 60)
    print("STEP 4: Create Derived Features")
    print("=" * 60)
    df["total_value"] = (df["amount"] * df["quantity"]).round(2)
    df["avg_item_price"] = (df["amount"] / df["quantity"]).round(2)
    print("  Added: total_value, avg_item_price")
    lowest = df["total_value"].min()
    highest = df["total_value"].max()
    print(f"  Total value range: ${lowest:.2f} to ${highest:.2f}")

    # --- Step 5: Min-Max Normalization ---
    print("\n" + "=" * 60)
    print("STEP 5: Normalize Numeric Features (Min-Max Scaling)")
    print("=" * 60)
    for col in ["amount", "quantity", "customer_age"]:
        col_min = df[col].min()
        col_max = df[col].max()
        col_range = col_max - col_min
        if col_range == 0:
            # Every value is the same, so avoid dividing by zero
            df[f"{col}_normalized"] = 0.0
            print(f"  {col}: constant value {col_min} → 0.0")
        else:
            df[f"{col}_normalized"] = ((df[col] - col_min) / col_range).round(4)
            print(f"  {col}: [{col_min} to {col_max}] → [0.0 to 1.0]")

    # --- Step 6: Bin continuous variable ---
    print("\n" + "=" * 60)
    print("STEP 6: Bin Continuous Variables")
    print("=" * 60)
    df["age_group"] = pd.cut(
        df["customer_age"],
        bins=[0, 18, 26, 36, 51, float("inf")],
        labels=["Under 18", "18-25", "26-35", "36-50", "51+"],
        right=False,  # each bin includes its left edge, so 18 falls in "18-25"
    )
    print("  Age group distribution:")
    print(df["age_group"].value_counts().sort_index().to_string())

    df["spending_tier"] = pd.cut(
        df["total_value"],
        bins=[0, 100, 500, 1000, float("inf")],
        labels=["Low", "Medium", "High", "Premium"],
        include_lowest=True,  # keep $0 orders in the "Low" tier
    )
    print("\n  Spending tier distribution:")
    print(df["spending_tier"].value_counts().sort_index().to_string())

    # --- Step 7: One-Hot Encoding ---
    print("\n" + "=" * 60)
    print("STEP 7: One-Hot Encode Categorical Features")
    print("=" * 60)
    df_encoded = pd.get_dummies(
        df, columns=["product_category"], prefix="cat", dtype=int
    )
    new_cols = [c for c in df_encoded.columns if c.startswith("cat_")]
    print(f"  Created dummy columns: {new_cols}")

    return df_encoded


def summarize_transformations(
    df_original: pd.DataFrame, df_transformed: pd.DataFrame
) -> None:
    """Print a summary of all transformations applied."""
    print("\n" + "=" * 60)
    print("TRANSFORMATION SUMMARY")
    print("=" * 60)
    rows_before, cols_before = df_original.shape
    rows_after, cols_after = df_transformed.shape
    print(f"  Original: {rows_before} rows × {cols_before} columns")
    print(f"  Transformed: {rows_after} rows × {cols_after} columns")
    print(f"  New columns added: {cols_after - cols_before}")
    print("\n  Final columns:")
    for i, col in enumerate(df_transformed.columns, 1):
        print(f"    {i:2d}. {col} ({df_transformed[col].dtype})")


if __name__ == "__main__":
    raw_df = create_raw_data()
    transformed_df = transform_data(raw_df)
    summarize_transformations(raw_df, transformed_df)

    # Save transformed data
    os.makedirs("sample-outputs/chapter-04", exist_ok=True)
    output_path = "sample-outputs/chapter-04/transformed_data.csv"
    transformed_df.to_csv(output_path, index=False)
    print(f"\nTransformed data saved to '{output_path}'")
