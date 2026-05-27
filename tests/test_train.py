"""End-to-end smoke test: train a tiny model and score with it."""
import os
import tempfile
import joblib
from src.train import build_model
from src.preprocess import make_pairs


def test_train_and_predict_smoke():
    resumes = ["python django api", "graphic design photoshop", "react typescript frontend"]
    jds = ["backend python engineer", "data engineer spark", "frontend react engineer"]
    labels = [1, 0, 1]
    X = make_pairs(resumes, jds)

    model = build_model("lr")
    model.fit(X, labels)

    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "m.joblib")
        joblib.dump(model, path)
        loaded = joblib.load(path)
        proba = loaded.predict_proba(make_pairs(["python flask api"], ["python backend"]))[0, 1]
        assert 0.0 <= proba <= 1.0
