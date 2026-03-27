# Author: Brady Thibaudeau
# Date: 2026-03-25
# Description: Trains and compares classification models to predict whether a patient is hospitalized.

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


def evaluate_models():
    df = pd.read_csv("exam1_data_cleaned.csv")

    feature_cols = df.columns[:15].tolist()
    X = df[feature_cols]
    y = df["hospitalized"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, solver="liblinear", random_state=42),
        "K Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    }

    rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(y_test, y_pred),
                "recall": recall_score(y_test, y_pred),
            }
        )

    return pd.DataFrame(rows).sort_values(by=["recall", "accuracy"], ascending=False)


def main():
    results = evaluate_models()
    best_model = results.iloc[0]["model"]

    pd.set_option("display.max_columns", None)
    print("Model comparison:")
    print(results.round(2).to_string(index=False))
    print()
    print(f"Best model based on recall (tie-break: accuracy): {best_model}")


if __name__ == "__main__":
    main()
