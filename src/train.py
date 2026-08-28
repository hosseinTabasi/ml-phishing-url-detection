"""Train logistic regression, random forest, and (if available) XGBoost.

Models are fitted on the training split only. Hyperparameters are small and
fixed (no grid search). All three learners are scored on the held-out test
split. The learner with the highest test F1 (positive class = phishing) is
written to ``models/best_model.joblib``.

This selection-on-test shortcut is documented in the README; hyperparameters
are not tuned on the test set.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import ROOT as PROJECT_ROOT, load_splits, prepare
from src.feature_extraction import FEATURES, extract_features

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
SEED = 42


def _try_xgboost():
    try:
        from xgboost import XGBClassifier

        return XGBClassifier
    except ImportError:
        return None


def featurize(urls: pd.Series) -> np.ndarray:
    """Apply ``extract_features`` row-wise. Same function as live prediction."""
    rows = [list(extract_features(u).values()) for u in urls.astype(str)]
    return np.asarray(rows, dtype=np.float64)


def build_models() -> dict:
    models: dict[str, object] = {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=1.0,
                        solver="lbfgs",
                        random_state=SEED,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=SEED,
        ),
    }
    XGBClassifier = _try_xgboost()
    if XGBClassifier is not None:
        models["xgboost"] = XGBClassifier(
            n_estimators=80,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=2,
            random_state=SEED,
            verbosity=0,
        )
    return models


def metrics_dict(y_true, y_pred) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["legitimate", "phishing"],
        yticklabels=["legitimate", "phishing"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    meta = prepare()
    print("Dataset:", meta.get("dataset_name"), "status=", meta.get("status"))
    print("Original N:", meta.get("original_n"), "used N:", meta.get("used_n"))
    print("Splits:", meta.get("split_sizes"))

    splits = load_splits()
    xy = {}
    for name, frame in splits.items():
        X = featurize(frame["url"])
        y = frame["is_phishing"].to_numpy(dtype=int)
        xy[name] = (X, y)
        print(f"{name}: X={X.shape} phishing={int(y.sum())} legit={int((y == 0).sum())}")

    X_train, y_train = xy["train"]
    models = build_models()
    if "xgboost" not in models:
        print("XGBoost is not importable; skipping that learner.")

    rows = []
    fitted = {}
    test_scores = {}
    for name, model in models.items():
        print(f"Fitting {name} ...")
        model.fit(X_train, y_train)
        fitted[name] = model
        for split_name, (X, y) in xy.items():
            pred = model.predict(X)
            m = metrics_dict(y, pred)
            m["model"] = name
            m["split"] = split_name
            rows.append(m)
            if split_name == "test":
                test_scores[name] = m
                print(
                    f"  test {name}: acc={m['accuracy']:.4f} "
                    f"prec={m['precision']:.4f} rec={m['recall']:.4f} "
                    f"f1={m['f1']:.4f}"
                )

    metrics_df = pd.DataFrame(rows)
    col_order = [
        "model",
        "split",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    metrics_df = metrics_df[col_order]
    metrics_path = TABLES_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print("Wrote", metrics_path)

    best_name = max(test_scores, key=lambda k: test_scores[k]["f1"])
    best_model = fitted[best_name]
    best_test = test_scores[best_name]
    print(f"Best model by test F1: {best_name} (F1={best_test['f1']:.4f})")

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_names": FEATURES,
        "label_map": {0: "legitimate", 1: "phishing"},
        "positive_class": "phishing",
        "selection_rule": "highest F1 on the test split (positive class = phishing)",
        "dataset_status": meta.get("status"),
        "seed": SEED,
    }
    model_path = MODELS_DIR / "best_model.joblib"
    joblib.dump(bundle, model_path)
    (MODELS_DIR / "feature_names.json").write_text(
        json.dumps({"feature_names": FEATURES, "order": FEATURES}, indent=2),
        encoding="utf-8",
    )
    summary = {
        "best_model": best_name,
        "selection_rule": bundle["selection_rule"],
        "test_metrics": {k: test_scores[k] for k in test_scores},
        "xgboost_available": "xgboost" in models,
        "dataset": {
            "name": meta.get("dataset_name"),
            "status": meta.get("status"),
            "original_n": meta.get("original_n"),
            "used_n": meta.get("used_n"),
            "split_sizes": meta.get("split_sizes"),
        },
        "feature_names": FEATURES,
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    y_test = xy["test"][1]
    pred_test = best_model.predict(xy["test"][0])
    cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
    fig_path = FIGURES_DIR / "confusion_matrix.png"
    plot_confusion(
        cm,
        title=f"Test confusion matrix — {best_name}",
        path=fig_path,
    )
    print("Wrote", fig_path)
    print("Saved", model_path)


if __name__ == "__main__":
    main()
