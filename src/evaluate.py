"""Evaluate a saved ranker model: precision, recall, F1, ROC-AUC."""
import argparse
import joblib
import pandas as pd
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

from .preprocess import make_pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    df = pd.read_csv(args.data)
    X = make_pairs(df["resume"].tolist(), df["jd"].tolist())
    y = df["label"].astype(int).tolist()

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds, digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
    print("Confusion matrix:")
    print(confusion_matrix(y_test, preds))


if __name__ == "__main__":
    main()
