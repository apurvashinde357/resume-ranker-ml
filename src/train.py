"""Train a resume-ranker model and persist it to disk."""
import argparse
import os
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from .preprocess import make_pairs


def build_model(kind: str = "gbm") -> Pipeline:
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000)
    if kind == "lr":
        clf = LogisticRegression(max_iter=1000)
    else:
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=3)
    return Pipeline([("tfidf", vec), ("clf", clf)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", default="models/ranker.joblib")
    parser.add_argument("--model", choices=["lr", "gbm"], default="gbm")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X = make_pairs(df["resume"].tolist(), df["jd"].tolist())
    y = df["label"].astype(int).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = build_model(args.model)
    model.fit(X_train, y_train)
    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    print(f"Train acc: {train_acc:.3f}  Test acc: {test_acc:.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(model, args.out)
    print(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
