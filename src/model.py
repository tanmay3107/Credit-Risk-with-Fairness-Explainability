# src/model.py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_synthetic_uk_credit_data(n: int = 2000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age_band = rng.choice(["18-29", "30-49", "50+"], size=n, p=[0.3, 0.45, 0.25])
    income_gbp = rng.normal(38000, 12000, size=n).clip(15000, 120000)
    debt_to_income = rng.uniform(0.05, 0.75, size=n)
    missed_payments_12m = rng.poisson(0.4, size=n)

    # Default probability driven primarily by credit fundamentals, not age_band
    logit = (
        -2.2
        + 3.1 * debt_to_income
        + 0.75 * missed_payments_12m
        - 0.000025 * (income_gbp - 38000)
    )
    prob_default = 1 / (1 + np.exp(-logit))
    default_flag = rng.binomial(1, prob_default)

    return pd.DataFrame({
        "age_band": age_band,
        "income_gbp": income_gbp,
        "debt_to_income": debt_to_income,
        "missed_payments_12m": missed_payments_12m,
        "default_flag": default_flag,
    })


def train_credit_model(df: pd.DataFrame):
    features = ["income_gbp", "debt_to_income", "missed_payments_12m"]
    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        df[features],
        df["default_flag"],
        df["age_band"],
        test_size=0.25,
        random_state=42,
        stratify=df["default_flag"],
    )

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500)),
    ])
    pipe.fit(X_train, y_train)

    probs = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, probs)

    coefs = dict(zip(features, pipe.named_steps["clf"].coef_[0].round(4)))
    eval_df = X_test.copy()
    eval_df["age_band"] = g_test.values
    eval_df["y_true"] = y_test.values
    eval_df["risk_score"] = probs
    eval_df["approved"] = (probs < 0.35).astype(int)

    return pipe, auc, coefs, eval_df