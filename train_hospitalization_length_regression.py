# Author: Brady Thibaudeau
# Date: 2026-03-26
# Description: Trains a linear regression model on hospitalized patients to predict days hospitalized and rank feature usefulness

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


def analyze_hospitalization_length():
    df = pd.read_csv("exam1_data_cleaned.csv")
    feature_cols = df.columns[:15]
    hospitalized_df = df[df["hospitalized"] == 1]
    X = hospitalized_df[feature_cols]
    y = hospitalized_df["days hospitalized"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Permutation importance measures the average drop in R^2 when each feature is shuffled.
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="r2",
        n_repeats=50,
        random_state=42,
    )
    perm_importance = pd.DataFrame(
        {
            "feature": list(feature_cols),
            "perm_importance_mean": perm.importances_mean,
            "perm_importance_std": perm.importances_std,
        }
    ).sort_values("perm_importance_mean", ascending=False)

    print("Linear regression for hospitalization length")
    print(f"R^2: {r2_score(y_test, y_pred):.4f}")
    print(f"MAE: {mean_absolute_error(y_test, y_pred):.4f}")
    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.4f}")
    print()

    print("Most useful factors (top 5 by permutation importance):")
    print(perm_importance.head(5).to_string(index=False))
    print()

    print("Least useful factors (bottom 5 by permutation importance):")
    print(
        perm_importance.tail(5)
        .sort_values("perm_importance_mean")
        .to_string(index=False)
    )


if __name__ == "__main__":
    analyze_hospitalization_length()