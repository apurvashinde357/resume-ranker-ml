# Resume Ranker (ML)

A classical machine-learning pipeline that predicts how well a resume matches a job description. Trained on TF-IDF features over resume + JD text, with logistic regression and gradient boosting baselines.

Built to demonstrate end-to-end ML workflow: data prep → feature engineering → model training → evaluation → serving via a REST API.

## Pipeline

```
raw CSV  →  preprocess  →  TF-IDF vectorize  →  train (LR / GBM)  →  evaluate  →  serve (FastAPI)
```

## Tech stack

- **Python 3.11**, scikit-learn, pandas, numpy
- **Jupyter** for exploratory analysis
- **FastAPI** for the inference endpoint
- **pytest** + GitHub Actions CI
- **joblib** for model persistence

## Repo layout

```
resume-ranker-ml/
├── data/                Sample synthetic dataset
├── notebooks/           EDA + model comparison
├── src/
│   ├── preprocess.py    Text cleaning + feature pipeline
│   ├── train.py         Train + save model
│   ├── evaluate.py      Metrics: precision/recall/F1/ROC-AUC
│   └── api.py           FastAPI inference server
├── tests/
└── .github/workflows/   CI: lint + tests
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Train
python -m src.train --data data/sample.csv --out models/ranker.joblib

# Evaluate
python -m src.evaluate --model models/ranker.joblib --data data/sample.csv

# Serve
uvicorn src.api:app --reload
# POST /score {"resume": "...", "jd": "..."}  →  {"score": 0.83}
```

## Results (sample run)

| Model               | Precision | Recall | F1    | ROC-AUC |
|---------------------|-----------|--------|-------|---------|
| Logistic Regression | 0.78      | 0.71   | 0.74  | 0.82    |
| Gradient Boosting   | 0.81      | 0.76   | 0.78  | 0.87    |

## License

MIT
