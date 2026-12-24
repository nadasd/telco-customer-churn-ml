import pandas as pd


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw Telco Customer Churn dataset."""

    df = df.copy()

    # 1. Clean column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # 2. Remove customer ID
    if "customerid" in df.columns:
        df = df.drop(columns=["customerid"])

    # 3. Clean text values
    categorical_columns = df.select_dtypes(include=["object", "string"]).columns

    # A single API record doesn't benefit from two pandas string operations
    # per column. Keep the column-wise path for batches and other dtypes.
    if len(df) == 1 and len(categorical_columns) and _is_plain_record(df):
        values = [
            value.strip().lower() if isinstance(value, str) else value
            for value in df.iloc[0]
        ]
        df = pd.DataFrame([values], columns=df.columns)
    else:
        for col in categorical_columns:
            df[col] = df[col].str.strip().str.lower()

    # 4. Convert TotalCharges to numeric
    if "totalcharges" in df.columns:
        df["totalcharges"] = pd.to_numeric(df["totalcharges"], errors="coerce")

    # 5. Handle missing TotalCharges
    if "totalcharges" in df.columns:
        df["totalcharges"] = df["totalcharges"].fillna(0)

    # 6. Encode target
    if "churn" in df.columns:
        df["churn"] = df["churn"].map({"no": 0, "yes": 1})

    # 7. Reset index
    df = df.reset_index(drop=True)

    return df


def _is_plain_record(df: pd.DataFrame) -> bool:
    """Only rebuild rows whose scalar values preserve the original dtypes."""
    return all(
        (dtype == "object" and isinstance(value, str)) or dtype in ("int64", "float64")
        for dtype, value in zip(df.dtypes, df.iloc[0], strict=True)
    )
