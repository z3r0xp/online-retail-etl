#!/usr/bin/env python3
"""Repeat-purchase model: dataset, model comparison, best model, SHAP.

    python train.py               # full run: compare, evaluate, explain, save
    python train.py --no-shap     # metrics only, no figures

Reads db/retail.db from pipeline.py. Writes models/best_model.joblib,
reports/model_metrics.json, reports/model_comparison.csv,
reports/shap_importance.csv and three SHAP figures.

1. one row per identified customer; target = bought again in the last 70 days
2. stratified train / test split (seed 42)
3. three candidates, 5-fold CV, preprocessing inside the pipeline so nothing leaks
4. winner chosen on CV ROC-AUC, then evaluated once on the held-out test set
5. SHAP: global drivers and one individual customer
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.feature_selection import SelectKBest, f_classif  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "db" / "retail.db"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = BASE_DIR / "models"

RANDOM_STATE = 42
N_SPLITS = 5

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 130,
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

BLUE = "#1f4e79"


# =========================================================================== #
# 1. DATASET - one row per identified customer, forward-looking target
# =========================================================================== #
# The three dates that define the split. They come from the data itself:
# the file runs 2010-12-01 .. 2011-12-09, so the last 70 days become the label.
FEATURE_END = "2011-09-30"
LABEL_START = "2011-10-01"
LABEL_END = "2011-12-09"

TARGET = "will_repeat"
TARGET_LABEL = "bought again in the last 70 days of the file"

# Countries kept as their own column; everything else becomes "Other".
TOP_COUNTRIES = 8

# A customer who ordered once has no gap between orders. 999 is a sentinel that
# reads as "never repeated yet" and keeps the column numeric.
NO_GAP_SENTINEL = 999


def _sales_window(conn: sqlite3.Connection) -> pd.DataFrame:
    """Sales lines for identified customers inside the feature window."""
    return pd.read_sql_query(
        """
        SELECT f.customer_key,
               f.invoice_no,
               f.product_key,
               d.full_date,
               d.is_weekend,
               f.hour,
               f.quantity,
               f.unit_price,
               f.revenue
        FROM fact_sales f
        JOIN dim_date d      ON d.date_key = f.date_key
        JOIN dim_customer c  ON c.customer_key = f.customer_key
        WHERE c.is_identified = 1
          AND d.full_date <= :feature_end
        """,
        conn,
        params={"feature_end": FEATURE_END},
        parse_dates=["full_date"],
    )


def _returns_window(conn: sqlite3.Connection) -> pd.DataFrame:
    """Returned value per customer inside the feature window (value is negative)."""
    return pd.read_sql_query(
        """
        SELECT f.customer_key,
               COUNT(*)          AS returns_count,
               SUM(f.revenue)    AS returns_value
        FROM fact_returns f
        JOIN dim_date d      ON d.date_key = f.date_key
        JOIN dim_customer c  ON c.customer_key = f.customer_key
        WHERE c.is_identified = 1
          AND d.full_date <= :feature_end
        GROUP BY f.customer_key
        """,
        conn,
        params={"feature_end": FEATURE_END},
    )


def _repeat_customers(conn: sqlite3.Connection) -> set[int]:
    """Customers who bought at least once inside the label window."""
    rows = pd.read_sql_query(
        """
        SELECT DISTINCT f.customer_key
        FROM fact_sales f
        JOIN dim_date d      ON d.date_key = f.date_key
        JOIN dim_customer c  ON c.customer_key = f.customer_key
        WHERE c.is_identified = 1
          AND d.full_date BETWEEN :label_start AND :label_end
        """,
        conn,
        params={"label_start": LABEL_START, "label_end": LABEL_END},
    )
    return set(rows["customer_key"].astype(int))


def _customer_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the feature window into one row per customer."""
    end = pd.Timestamp(FEATURE_END)
    sales = sales.copy()
    sales["revenue"] = sales["revenue"].astype(float)
    sales["is_recent_30"] = sales["full_date"] > end - pd.Timedelta(days=30)
    sales["is_recent_60"] = sales["full_date"] > end - pd.Timedelta(days=60)

    g = sales.groupby("customer_key", sort=True)
    feat = pd.DataFrame(
        {
            "recency_days": (end - g["full_date"].max()).dt.days,
            "frequency_orders": g["invoice_no"].nunique(),
            "monetary": g["revenue"].sum(),
            "total_lines": g["revenue"].size(),
            "total_units": g["quantity"].sum(),
            "distinct_products": g["product_key"].nunique(),
            "active_months": g["full_date"].apply(lambda s: s.dt.to_period("M").nunique()),
            "tenure_days": (g["full_date"].max() - g["full_date"].min()).dt.days,
            "weekend_share": g["is_weekend"].mean(),
            "avg_hour": g["hour"].mean(),
            "first_order": g["full_date"].min(),
            "last_order": g["full_date"].max(),
        }
    )

    feat["avg_order_value"] = feat["monetary"] / feat["frequency_orders"]
    feat["avg_basket_lines"] = feat["total_lines"] / feat["frequency_orders"]
    feat["avg_unit_price"] = feat["monetary"] / feat["total_units"].replace(0, np.nan)
    feat["avg_gap_days"] = np.where(
        feat["frequency_orders"] > 1,
        feat["tenure_days"] / (feat["frequency_orders"] - 1),
        NO_GAP_SENTINEL,
    )
    feat["orders_per_month"] = feat["frequency_orders"] / feat["active_months"].clip(lower=1)

    # Momentum: how much of the customer's money came in the last 30 / 60 days.
    # A customer who just bought is a different bet from one who spent in March.
    recent_30 = sales[sales["is_recent_30"]].groupby("customer_key")
    recent_60 = sales[sales["is_recent_60"]].groupby("customer_key")
    feat["revenue_last_30d"] = recent_30["revenue"].sum().reindex(feat.index).fillna(0.0)
    feat["revenue_last_60d"] = recent_60["revenue"].sum().reindex(feat.index).fillna(0.0)
    feat["orders_last_30d"] = recent_30["invoice_no"].nunique().reindex(feat.index).fillna(0)
    feat["momentum_30d"] = feat["revenue_last_30d"] / feat["monetary"].replace(0, np.nan)

    return feat.reset_index()


def build_modelling_dataset(
    db_path: str | Path,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    """Return (X, y, meta, info) for the repeat-purchase model.

    X     raw feature frame (numeric + one text column); the Pipeline cleans it
    y     TARGET, 1 = bought again in the label window
    meta  customer_key / customer_id / country / segment, kept out of the model
    info  window dates, row counts, base rate, feature names
    """
    conn = sqlite3.connect(db_path)
    try:
        sales = _sales_window(conn)
        returns = _returns_window(conn)
        repeaters = _repeat_customers(conn)
        customers = pd.read_sql_query(
            "SELECT customer_key, customer_id, country FROM dim_customer WHERE is_identified = 1",
            conn,
        )
        segments = pd.read_sql_query(
            "SELECT customer_key, segment FROM customer_rfm", conn
        )
    finally:
        conn.close()

    feat = _customer_features(sales)

    # Returns: a customer with no returns gets 0, not NULL, because "no return"
    # is a real value here and the tree models should not see a missing flag.
    feat = feat.merge(returns, on="customer_key", how="left")
    feat["returns_count"] = feat["returns_count"].fillna(0).astype(int)
    feat["returns_value"] = feat["returns_value"].fillna(0.0).abs()
    feat["has_return"] = (feat["returns_count"] > 0).astype(int)

    feat = feat.merge(customers, on="customer_key", how="left")
    feat = feat.merge(segments, on="customer_key", how="left")
    feat["country"] = feat["country"].fillna("Unknown")

    feat[TARGET] = feat["customer_key"].isin(repeaters).astype(int)

    # Country stays as ONE text column (the UK, the biggest export markets, "Other").
    # The one-hot encoding happens later, inside the scikit-learn Pipeline, so the
    # category list is learned on training rows only.
    top = feat["country"].value_counts().head(TOP_COUNTRIES).index.tolist()
    feat["country_group"] = np.where(feat["country"].isin(top), feat["country"], "Other")

    # Domain features that combine the raw aggregates (computed row by row, so they
    # cannot leak between customers).
    # overdue_ratio : how long since the last order, in units of the customer's own
    #                 usual gap. > 1 means "later than they normally are".
    gap = feat["avg_gap_days"].where(feat["frequency_orders"] > 1)
    feat["overdue_ratio"] = feat["recency_days"] / gap.replace(0, np.nan)
    # return_rate   : returned value as a share of spend.
    feat["return_rate"] = feat["returns_value"] / feat["monetary"].replace(0, np.nan)
    # trend_60_vs_all: share of all spend that fell in the last 60 days.
    feat["share_spend_60d"] = feat["revenue_last_60d"] / feat["monetary"].replace(0, np.nan)

    numeric_cols = [
        "recency_days",
        "frequency_orders",
        "monetary",
        "avg_order_value",
        "total_lines",
        "total_units",
        "distinct_products",
        "active_months",
        "tenure_days",
        "avg_gap_days",
        "avg_basket_lines",
        "avg_unit_price",
        "orders_per_month",
        "revenue_last_30d",
        "revenue_last_60d",
        "orders_last_30d",
        "momentum_30d",
        "weekend_share",
        "avg_hour",
        "returns_count",
        "returns_value",
        "has_return",
        "overdue_ratio",
        "return_rate",
        "share_spend_60d",
    ]

    # Missing values are left as NaN on purpose (avg_unit_price, momentum_30d,
    # overdue_ratio, ...): the Pipeline imputes them with training-fold medians.
    X = feat[numeric_cols + ["country_group"]].reset_index(drop=True)
    X[numeric_cols] = X[numeric_cols].astype(float)

    y = feat[TARGET].astype(int).reset_index(drop=True)
    meta = feat[["customer_key", "customer_id", "country", "segment",
                 "recency_days", "frequency_orders", "monetary", TARGET]].reset_index(drop=True)

    info = {
        "feature_window": f"2010-12-01 .. {FEATURE_END}",
        "label_window": f"{LABEL_START} .. {LABEL_END}",
        "customers": int(len(X)),
        "features": int(X.shape[1]),
        "feature_names": X.columns.tolist(),
        "repeaters": int(y.sum()),
        "base_rate": round(float(y.mean()), 4),
        "target": TARGET,
        "target_definition": (
            f"1 if the customer placed at least one sale line between {LABEL_START} "
            f"and {LABEL_END}, else 0"
        ),
        "excluded": {
            "guest_customers": "customer_key with is_identified = 0 (no customer id in the file)",
            "first_time_buyers_in_label_window": "customers with no history before 2011-10-01",
        },
    }
    return X, y, meta, info
# =========================================================================== #
# 2. PREPROCESSING - leak-free ColumnTransformer, fitted on training rows only
# =========================================================================== #
SKEWED_COLS = [
    "monetary", "avg_order_value", "total_lines", "total_units", "distinct_products",
    "revenue_last_30d", "revenue_last_60d", "returns_value", "returns_count",
    "avg_unit_price", "avg_basket_lines",
]
BINARY_COLS = ["has_return"]
CATEGORICAL_COLS = ["country_group"]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to the [lower, upper] quantiles seen during `fit`.

    The bounds are learned on the training data only, so an extreme value in the
    test set is clipped to a training-set bound rather than shaping the bound.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.lower, axis=0)
        self.high_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def _signed_log1p(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))


# --- keep the saved bundle loadable -----------------------------------------
# The bundle pickles the fitted Pipeline, and the Pipeline holds Winsorizer and
# _signed_log1p from this file. Pickled by reference they record their module
# name; run as `python train.py` that name is __main__, and a bundle saved that
# way loads back only from that exact script. Aliasing the running module as
# "train" means `import train; joblib.load("models/best_model.joblib")` works
# from any script or notebook in this folder.
if __name__ == "__main__":
    sys.modules.setdefault("train", sys.modules[__name__])
for _obj in (Winsorizer, _signed_log1p):
    _obj.__module__ = "train"


def split_columns(columns) -> dict[str, list[str]]:
    """Group the feature frame's columns by the treatment each one gets."""
    columns = list(columns)
    skewed = [c for c in SKEWED_COLS if c in columns]
    binary = [c for c in BINARY_COLS if c in columns]
    categorical = [c for c in CATEGORICAL_COLS if c in columns]
    numeric = [c for c in columns if c not in skewed + binary + categorical]
    return {"skewed": skewed, "numeric": numeric, "binary": binary, "categorical": categorical}


def make_preprocessor(columns, linear: bool) -> ColumnTransformer:
    """ColumnTransformer for the given feature columns.

    linear=True  adds the log transform and standard scaling the logistic baseline needs.
    linear=False keeps the original units (trees do not care about scale), which also
                 keeps the SHAP plots readable in pounds and days.
    """
    groups = split_columns(columns)

    def numeric_steps(log: bool) -> Pipeline:
        steps = [
            ("impute", SimpleImputer(strategy="median", add_indicator=False)),
            ("clip", Winsorizer(0.01, 0.99)),
        ]
        if linear and log:
            steps.append(("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")))
        if linear:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    transformers = [
        ("skewed", numeric_steps(log=True), groups["skewed"]),
        ("numeric", numeric_steps(log=False), groups["numeric"]),
        ("binary", "passthrough", groups["binary"]),
        ("country", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False,
                                     min_frequency=5)),
        ]), groups["categorical"]),
    ]
    transformers = [t for t in transformers if len(t[2]) > 0]
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def make_pipeline(columns, estimator, linear: bool) -> Pipeline:
    """preprocess -> select -> model. `select__k` and `model__*` are tuned by the search."""
    return Pipeline([
        ("prep", make_preprocessor(columns, linear=linear)),
        ("select", SelectKBest(score_func=f_classif, k="all")),
        ("model", estimator),
    ])


def transformed_frame(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Apply every step before the estimator and keep readable column names.

    Used by SHAP: it explains the estimator on the columns that actually reach it
    (after clipping / encoding / selection), under their real names.
    """
    pre = pipe[:-1]
    names = pre.get_feature_names_out()
    return pd.DataFrame(np.asarray(pre.transform(X), dtype=float), columns=names, index=X.index)


def selected_features(pipe: Pipeline) -> pd.DataFrame:
    """Every candidate column after encoding, with its ANOVA F-score and whether it was kept."""
    names = pipe.named_steps["prep"].get_feature_names_out()
    select = pipe.named_steps["select"]
    return pd.DataFrame({
        "feature": names,
        "f_score": np.round(select.scores_, 3),
        "kept": select.get_support(),
    }).sort_values("f_score", ascending=False).reset_index(drop=True)
# =========================================================================== #
# 3. CANDIDATES, TUNING, EVALUATION
# =========================================================================== #
@dataclass
class Candidate:
    """One model family plus the search it gets."""

    name: str
    role: str                      # "baseline" or "ensemble"
    estimator: object
    param_distributions: dict
    search: str = "randomized"     # "grid" or "randomized"
    n_iter: int = 20
    description: str = ""
    results: dict = field(default_factory=dict)


def make_candidates(columns) -> list[Candidate]:
    """The three models as full Pipelines, with search spaces sized for ~3,600 rows."""
    k_options = [10, 15, 20, "all"]

    baseline = Candidate(
        name="baseline_logreg",
        role="baseline",
        estimator=make_pipeline(
            columns,
            LogisticRegression(max_iter=2000, solver="lbfgs", random_state=RANDOM_STATE),
            linear=True,
        ),
        param_distributions={
            "select__k": k_options,
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
        search="grid",
        description="Logistic regression on clipped, log-scaled, standardised features - the honest baseline",
    )

    forest = Candidate(
        name="random_forest",
        role="ensemble",
        estimator=make_pipeline(
            columns,
            RandomForestClassifier(n_estimators=300, max_features="sqrt", n_jobs=1,
                                   random_state=RANDOM_STATE),
            linear=False,
        ),
        param_distributions={
            "select__k": k_options,
            "model__n_estimators": [200, 300, 400],
            "model__max_depth": [3, 4, 6, 8, None],
            "model__min_samples_leaf": [1, 2, 3, 5],
            "model__max_features": ["sqrt", 0.5],
            "model__class_weight": [None, "balanced_subsample"],
        },
        search="randomized",
        n_iter=20,
        description="Bagged decision trees, averaged - the classic ensemble",
    )

    boosted = Candidate(
        name="xgboost",
        role="ensemble",
        estimator=make_pipeline(
            columns,
            XGBClassifier(n_estimators=300, learning_rate=0.05, tree_method="hist",
                          eval_metric="logloss", n_jobs=1, random_state=RANDOM_STATE,
                          verbosity=0),
            linear=False,
        ),
        param_distributions={
            "select__k": k_options,
            "model__n_estimators": [200, 350, 500],
            "model__max_depth": [2, 3, 4, 5],
            "model__learning_rate": [0.02, 0.05, 0.1],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 3, 5],
            "model__reg_lambda": [1.0, 3.0, 10.0],
        },
        search="randomized",
        n_iter=20,
        description="Gradient-boosted trees, built in sequence - the strong tabular model",
    )
    return [baseline, forest, boosted]


def tune(candidate: Candidate, X_train: pd.DataFrame, y_train: pd.Series) -> Candidate:
    """Run the candidate's search with stratified 5-fold CV on ROC-AUC."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    common = dict(
        scoring={"roc_auc": "roc_auc", "average_precision": "average_precision"},
        refit="roc_auc",
        cv=cv,
        n_jobs=-1,
        error_score="raise",
    )
    if candidate.search == "grid":
        search = GridSearchCV(candidate.estimator, candidate.param_distributions, **common)
    else:
        search = RandomizedSearchCV(
            candidate.estimator,
            candidate.param_distributions,
            n_iter=candidate.n_iter,
            random_state=RANDOM_STATE,
            **common,
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        search.fit(X_train, y_train)

    idx = search.best_index_
    candidate.results = {
        "best_params": {k: (None if v is None else v) for k, v in search.best_params_.items()},
        "cv_roc_auc_mean": float(search.cv_results_["mean_test_roc_auc"][idx]),
        "cv_roc_auc_std": float(search.cv_results_["std_test_roc_auc"][idx]),
        "cv_ap_mean": float(search.cv_results_["mean_test_average_precision"][idx]),
        "cv_ap_std": float(search.cv_results_["std_test_average_precision"][idx]),
        "cv_folds": N_SPLITS,
        "combinations_tried": int(len(search.cv_results_["params"])),
        "search": candidate.search,
        "estimator": search.best_estimator_,
    }
    sel = selected_features(search.best_estimator_)
    candidate.results["features_kept"] = int(sel["kept"].sum())
    candidate.results["features_before_selection"] = int(len(sel))
    candidate.results["selected_features"] = sel.loc[sel["kept"], "feature"].tolist()
    return candidate


def pick_threshold(y_true: pd.Series, probs: np.ndarray) -> tuple[float, float]:
    """Threshold that maximises F1 on out-of-fold training predictions.

    Chosen on the training split only. The test set never decides it.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best]), float(f1[best])


def evaluate(y_true: pd.Series, probs: np.ndarray, threshold: float = 0.5) -> dict:
    """Classification metrics for one set of predictions."""
    y_true = np.asarray(y_true)
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()

    order = np.argsort(-probs)
    n = len(y_true)

    def capture(fraction: float) -> float:
        k = max(1, int(round(n * fraction)))
        top = y_true[order[:k]]
        total = y_true.sum()
        return float(top.sum() / total) if total else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "average_precision": round(float(average_precision_score(y_true, probs)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1])), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "capture_top_10pct": round(capture(0.10), 4),
        "capture_top_20pct": round(capture(0.20), 4),
        "lift_top_10pct": round(capture(0.10) / 0.10, 2),
        "base_rate": round(float(y_true.mean()), 4),
    }
# =========================================================================== #
# 4. SHAP - global importance, one local customer
# =========================================================================== #
def shap_values_for(model, X: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """Positive-class SHAP values (n, features), base value and the transformed frame.

    SHAP explains the estimator on the columns that actually reach it: after
    imputing, clipping, encoding and feature selection, under their real names.
    """
    import shap

    est = model.named_steps["model"]
    Xt = transformed_frame(model, X)      # already restricted to the SelectKBest survivors

    if hasattr(est, "get_booster"):
        # XGBoost's own exact TreeSHAP. shap 0.49 cannot read the booster config
        # written by xgboost 3.x (base_score is stored as a bracketed string), so
        # the contributions come from the booster directly: same values, same
        # margin space, with the bias in the last column.
        import xgboost as xgb

        contribs = np.asarray(est.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True))
        return contribs[:, :-1], float(contribs[0, -1]), Xt

    if hasattr(est, "estimators_"):
        explainer = shap.TreeExplainer(est)
        raw = explainer.shap_values(Xt)
    else:
        explainer = shap.LinearExplainer(est, Xt)
        raw = explainer.shap_values(Xt)

    base = explainer.expected_value
    if isinstance(raw, list):                      # older shap: [class0, class1]
        values = np.asarray(raw[1] if len(raw) > 1 else raw[0])
        base = float(np.ravel(base)[1]) if np.ndim(base) else float(base)
    else:
        values = np.asarray(raw)
        if values.ndim == 3:                       # newer shap: (n, f, classes)
            values = values[:, :, 1]
            base = float(np.ravel(base)[1]) if np.ndim(base) else float(base)
        else:
            base = float(np.ravel(base)[-1])
    return values, base, Xt


def shap_global_plots(values: np.ndarray, X: pd.DataFrame, bar_path: Path,
                      beeswarm_path: Path) -> pd.DataFrame:
    import shap

    frame = pd.DataFrame(values, columns=X.columns, index=X.index)
    mean_abs = frame.abs().mean().sort_values(ascending=False)

    top = mean_abs.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.barh(top.index, top.values, color=BLUE, alpha=0.9)
    ax.set(xlabel="mean |SHAP value| (average push on the log-odds)",
           title="Global feature importance (SHAP)")
    fig.tight_layout()
    fig.savefig(bar_path)
    plt.close(fig)

    fig = plt.figure(figsize=(8.4, 5.0))
    shap.summary_plot(values, X, show=False, max_display=12, plot_size=None)
    plt.title("SHAP summary - each dot is a customer", fontsize=10)
    plt.tight_layout()
    plt.savefig(beeswarm_path)
    plt.close(fig)

    return mean_abs.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})


def shap_local_plots(values: np.ndarray, base: float, X: pd.DataFrame,
                     rows: list[int], labels: dict[int, str],
                     figures_dir: Path) -> list[dict]:
    """Waterfall plots plus a plain-language record for a few customers."""
    import shap

    out = []
    for rank, i in enumerate(rows):
        explanation = shap.Explanation(
            values=values[i],
            base_values=base,
            data=X.iloc[i].values,
            feature_names=list(X.columns),
        )
        tag = labels[i]
        path = figures_dir / f"{12 + rank:02d}_shap_local_{tag}.png"
        fig = plt.figure(figsize=(8.2, 4.4))
        shap.plots.waterfall(explanation, max_display=8, show=False)
        plt.title(f"Local explanation - {tag.replace('_', ' ')} customer", fontsize=10)
        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight")
        plt.close(fig)

        contrib = pd.DataFrame({
            "feature": X.columns,
            "value": X.iloc[i].values,
            "shap": values[i],
        })
        contrib["abs"] = contrib["shap"].abs()
        contrib = contrib.sort_values("abs", ascending=False).head(6)
        out.append({"row": int(i), "tag": tag, "figure": path.name,
                    "top_features": contrib[["feature", "value", "shap"]].to_dict("records")})
    return out
# =========================================================================== #
# 5. RUN
# =========================================================================== #
def rule(title: str) -> None:
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> int:
    parser = argparse.ArgumentParser(description="Repeat-purchase model: compare, pick, explain")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="SQLite warehouse to read")
    parser.add_argument("--test-size", type=float, default=0.2, help="held-out fraction")
    parser.add_argument("--no-shap", action="store_true", help="skip SHAP")
    args = parser.parse_args()

    if not args.db.exists():
        print(f"database not found: {args.db}\nrun `python pipeline.py` first")
        return 1

    t0 = time.time()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- dataset
    rule("1. MODELLING DATASET")
    X, y, meta, info = build_modelling_dataset(args.db)
    print(f"  feature window   : {info['feature_window']}")
    print(f"  label window     : {info['label_window']}")
    print(f"  target           : {info['target']} = {info['target_definition']}")
    print(f"  customers        : {info['customers']:,}   features: {info['features']}")
    print(f"  came back        : {info['repeaters']:,} ({info['base_rate']:.1%}), "
          f"did not: {info['customers'] - info['repeaters']:,} ({1 - info['base_rate']:.1%})")
    print("  excluded         : guest orders (no customer id) and customers whose first")
    print("                     order falls inside the label window (no history to score)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=RANDOM_STATE
    )
    print(f"  train / test     : {len(X_train):,} / {len(X_test):,} customers "
          f"(stratified, seed {RANDOM_STATE})")

    # floor: what "no model" scores
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    dummy = DummyClassifier(strategy="prior")
    dummy_probs = cross_val_predict(dummy, np.zeros((len(X_train), 1)), y_train,
                                    cv=cv, method="predict_proba")[:, 1]
    dummy_auc = roc_auc_score(y_train, dummy_probs)
    dummy_ap = average_precision_score(y_train, dummy_probs)
    print(f"  no-skill floor   : ROC-AUC {dummy_auc:.3f}, average precision {dummy_ap:.3f}")

    # --------------------------------------------------------------- tuning
    rule("2. THREE CANDIDATES, 5-FOLD CV")
    print("  each candidate: ColumnTransformer (impute -> clip p1/p99 -> encode -> scale)")
    print("                  -> SelectKBest (k tuned) -> estimator, refit inside every fold")
    candidates = make_candidates(X_train.columns)
    for cand in candidates:
        t1 = time.time()
        tune(cand, X_train, y_train)
        r = cand.results
        print(f"  {cand.name:<16} {r['search']:<10} {r['combinations_tried']:>3} combinations"
              f"  ->  CV ROC-AUC {r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_std']:.4f}"
              f"   AP {r['cv_ap_mean']:.4f}   ({time.time() - t1:.0f}s)")
        print(f"  {'':<16} best: {r['best_params']}")

    # ------------------------------------------------------------ comparison
    rule("3. MODEL COMPARISON AND WINNER")
    rows = []
    test_results = {}
    for cand in candidates:
        model = cand.results["estimator"]
        probs = model.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, probs, threshold=0.5)
        test_results[cand.name] = {"probs": probs, "metrics": metrics, "model": model}
        rows.append({
            "model": cand.name,
            "role": cand.role,
            "search": cand.results["search"],
            "combinations_tried": cand.results["combinations_tried"],
            "cv_roc_auc_mean": round(cand.results["cv_roc_auc_mean"], 4),
            "cv_roc_auc_std": round(cand.results["cv_roc_auc_std"], 4),
            "cv_ap_mean": round(cand.results["cv_ap_mean"], 4),
            "test_roc_auc": metrics["roc_auc"],
            "test_ap": metrics["average_precision"],
            "test_f1_at_0.5": metrics["f1"],
            "best_params": json.dumps(cand.results["best_params"]),
        })
    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    comparison.insert(0, "chosen", ["yes" if i == 0 else "" for i in range(len(comparison))])
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    print(f"  {'model':<16}{'CV AUC':>9}{'sd':>7}{'CV AP':>8}{'test AUC':>10}"
          f"{'test AP':>9}{'test F1':>9}")
    for _, r in comparison.iterrows():
        print(f"  {r['model']:<16}{r['cv_roc_auc_mean']:>9.4f}{r['cv_roc_auc_std']:>7.3f}"
              f"{r['cv_ap_mean']:>8.4f}{r['test_roc_auc']:>10.4f}{r['test_ap']:>9.4f}"
              f"{r['test_f1_at_0.5']:>9.3f}")

    winner_name = comparison.iloc[0]["model"]
    winner = next(c for c in candidates if c.name == winner_name)
    best_model = winner.results["estimator"]
    print(f"\n  winner: {winner_name} ({winner.description})")
    fs = selected_features(best_model)
    print(f"  feature selection: kept {int(fs['kept'].sum())} of {len(fs)} encoded columns "
          f"(SelectKBest, ANOVA F)")

    # ---------------------------------------------------------- test metrics
    rule("4. HELD-OUT TEST SET")
    cv_probs = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, cv_f1 = pick_threshold(y_train, cv_probs)
    probs = test_results[winner_name]["probs"]
    metrics = evaluate(y_test, probs, threshold=threshold)
    metrics_at_half = evaluate(y_test, probs, threshold=0.5)

    print(f"  threshold {threshold:.2f} chosen on out-of-fold TRAIN predictions "
          f"(max F1 = {cv_f1:.3f}), not on the test set")
    print(f"  test customers   : {len(y_test):,}  ({int(y_test.sum())} came back, "
          f"{int((1 - y_test).sum())} did not)")
    print()
    print(f"  ROC-AUC          : {metrics['roc_auc']:.4f}   (0.5 = coin flip, "
          f"no-skill floor {dummy_auc:.3f})")
    print(f"  average precision: {metrics['average_precision']:.4f}   "
          f"(base rate {metrics['base_rate']:.3f}, no-skill floor {dummy_ap:.3f})")
    print(f"  accuracy         : {metrics['accuracy']:.4f}")
    print(f"  precision        : {metrics['precision']:.4f}")
    print(f"  recall           : {metrics['recall']:.4f}")
    print(f"  F1               : {metrics['f1']:.4f}")
    print(f"  Brier score      : {metrics['brier']:.4f}   (lower is better)")
    cm = metrics["confusion"]
    print(f"  confusion        : TN {cm['tn']}  FP {cm['fp']}  FN {cm['fn']}  TP {cm['tp']}")
    print(f"  top 10% of scores contains {metrics['capture_top_10pct']:.1%} of all "
          f"returning customers  ({metrics['lift_top_10pct']:.1f}x lift)")
    print(f"  top 20% of scores contains {metrics['capture_top_20pct']:.1%} of them")
    print(f"  at threshold 0.50: F1 {metrics_at_half['f1']:.4f}, "
          f"precision {metrics_at_half['precision']:.4f}, recall {metrics_at_half['recall']:.4f}")

    # A few hundred test rows make one 5-fold estimate noisy, so repeat it and report the
    # spread. A stability check on the winner, not a second selection.
    repeated = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)
    rep_scores = cross_val_score(best_model, X_train, y_train, cv=repeated, scoring="roc_auc")
    print(f"  repeated 5x2 CV  : ROC-AUC {rep_scores.mean():.4f} ± {rep_scores.std():.4f} "
          f"over {len(rep_scores)} folds")

    # --------------------------------------------------------------- artifact
    rule("5. ARTIFACTS")
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump({
        "model_name": winner_name,
        "model": best_model,
        "feature_names": info["feature_names"],
        "threshold": threshold,
        "target": info["target"],
        "target_definition": info["target_definition"],
        "feature_window": info["feature_window"],
        "label_window": info["label_window"],
        "cv": {k: v for k, v in winner.results.items() if k != "estimator"},
        "test_metrics": metrics,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }, model_path)
    print(f"  model            : {model_path}")
    print(f"  comparison       : {REPORTS_DIR / 'model_comparison.csv'}")

    # ---------------------------------------------------------- explainability
    shap_rank = None
    local_records = []
    if not args.no_shap:
        rule("6. SHAP")
        values, base, Xt_test = shap_values_for(best_model, X_test)
        shap_rank = shap_global_plots(
            values, Xt_test,
            FIGURES_DIR / "10_shap_global_importance.png",
            FIGURES_DIR / "11_shap_beeswarm.png",
        )
        shap_rank.to_csv(REPORTS_DIR / "shap_importance.csv", index=False)
        print("  global drivers (mean |SHAP|):")
        for _, r in shap_rank.head(8).iterrows():
            print(f"    {r['feature']:<22}{r['mean_abs_shap']:.3f}")

        # one customer to explain: the highest score. The plot shows the customer's
        # real numbers (GBP, days), not the clipped values the model saw.
        i = int(np.argmax(probs))
        shown = Xt_test.copy()
        for col in shown.columns:
            if col in X_test.columns:
                shown[col] = X_test[col].astype(float).values
        local_records = shap_local_plots(values, base, shown, [i], {i: "highest_risk"}, FIGURES_DIR)
        rec = local_records[0]
        cust_id = meta.loc[X_test.index[i], "customer_id"]
        print(f"  local explanation: customer {cust_id}, score {probs[i]:.3f}, actual "
              f"{'came back' if y_test.iloc[i] == 1 else 'did not come back'}")
        for tf in rec["top_features"]:
            print(f"    {tf['feature']:<22}{tf['value']:>12,.2f}   SHAP {tf['shap']:+.3f}")
        figures = ["10_shap_global_importance.png", "11_shap_beeswarm.png", rec["figure"]]
        print(f"  figures           : {', '.join(figures)}")

    # ------------------------------------------------------------------ report
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": {k: v for k, v in info.items() if k != "feature_names"},
        "split": {
            "train": int(len(X_train)),
            "test": int(len(X_test)),
            "test_size": args.test_size,
            "stratified": True,
            "random_state": RANDOM_STATE,
        },
        "no_skill_floor": {"roc_auc": round(float(dummy_auc), 4),
                           "average_precision": round(float(dummy_ap), 4)},
        "candidates": [
            {
                "model": c.name,
                "role": c.role,
                "search": c.results["search"],
                "combinations_tried": c.results["combinations_tried"],
                "best_params": c.results["best_params"],
                "cv_roc_auc_mean": round(c.results["cv_roc_auc_mean"], 4),
                "cv_roc_auc_std": round(c.results["cv_roc_auc_std"], 4),
                "cv_average_precision_mean": round(c.results["cv_ap_mean"], 4),
                "features_kept": c.results["features_kept"],
                "features_before_selection": c.results["features_before_selection"],
            }
            for c in candidates
        ],
        "preprocessing": {
            "pipeline": "ColumnTransformer(impute median -> winsorize p1/p99 -> "
                        "[log1p + scale for the linear model]; one-hot for country_group) "
                        "-> SelectKBest(f_classif, k tuned) -> estimator",
            "fitted_on": "training folds only (inside GridSearchCV / RandomizedSearchCV)",
            "selected_features": winner.results["selected_features"],
        },
        "winner": winner_name,
        "winner_threshold": round(threshold, 4),
        "winner_repeated_cv": {"splits": "5x2",
                               "roc_auc_mean": round(float(rep_scores.mean()), 4),
                               "roc_auc_std": round(float(rep_scores.std()), 4)},
        "test_metrics": metrics,
        "test_metrics_at_0_5": metrics_at_half,
        "top_shap_features": [] if shap_rank is None else
            shap_rank.head(10).round(4).to_dict("records"),
        "local_explanations": [
            {"tag": r["tag"], "figure": r["figure"], "drivers": r["top_features"]}
            for r in local_records
        ],
        "artifacts": {
            "model": "models/best_model.joblib",
            "comparison": "reports/model_comparison.csv",
            "shap_importance": "reports/shap_importance.csv",
        },
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "model_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"  metrics json     : {REPORTS_DIR / 'model_metrics.json'}")

    rule("DONE")
    print(f"  winning model    : {winner_name}")
    print(f"  test ROC-AUC     : {metrics['roc_auc']:.4f}   "
          f"average precision {metrics['average_precision']:.4f}")
    print(f"  runtime          : {time.time() - t0:.1f}s")
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
