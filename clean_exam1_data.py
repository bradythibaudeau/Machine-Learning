# Author: Brady Thibaudeau
# Date: 2026-03-25
# Description: Cleans raw exam data, encodes categorical fields, imputes missing values, and writes a model-ready CSV.

from pathlib import Path

import numpy as np
import pandas as pd


def clean_exam1_data(input_csv: Path, output_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    original_column_order = df.columns.tolist()

    categorical_cols = ["cardiac function", "pulmonary function"]
    ordinal_map = {"poor": 1, "fair": 2, "good": 3, "excellent": 4}
    numeric_cols = [
        "blood pressure:systolic",
        "blood pressure:diastolic",
        "CO2",
        "monocytes",
        "neutrophils",
        "cortisol",
        "hemoglobin",
        "triglycerides",
        "glucose",
        "white blood cell count",
        "red blood cell count",
        "cholesterol:HDL",
        "cholesterol:LDL",
        "days hospitalized",
    ]

    # Convert target label to binary
    df["hospitalized"] = df["hospitalized"].map({"Y": 1, "N": 0}).astype("Int64")

    # Clean, ordinal-encode, and impute categorical fields.
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip().str.lower()
        df[col] = df[col].replace(
            {"nan": np.nan, "none": np.nan, "": np.nan, "not measured": np.nan}
        )
        df[col] = df[col].map(ordinal_map)
        mode_val = df[col].mode(dropna=True)
        fill_val = int(mode_val.iloc[0]) if not mode_val.empty else 2
        df[col] = df[col].fillna(fill_val).astype(int)

    # days hospitalized is missing for non-hospitalized rows in the source file.
    # Fill with 0 so the cleaned dataset has no missing values and can be reused directly.
    if "days hospitalized" in df.columns:
        df["days hospitalized"] = pd.to_numeric(df["days hospitalized"], errors="coerce")
        df["days hospitalized"] = df["days hospitalized"].fillna(0)

    # Impute numeric features using robust statistics.
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        median_val = df[col].median()
        df[col] = df[col].fillna(median_val)

    df_clean = df[original_column_order].copy()
    df_clean["hospitalized"] = df_clean["hospitalized"].astype(int)

    df_clean.to_csv(output_csv, index=False)
    return df_clean


def main() -> None:
    input_path = Path("exam1_data.csv")
    output_path = Path("exam1_data_cleaned.csv")
    clean_exam1_data(input_path, output_path)
    print(f"Saved dataset to: {output_path}")


if __name__ == "__main__":
    main()
