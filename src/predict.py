"""Load the saved model and score one URL or a list of URLs.

Uses the same ``extract_features`` function as training.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_extraction import (
    FEATURES,
    extract_features,
    features_to_vector,
    suspicious_reasons,
)

DEFAULT_MODEL = ROOT / "models" / "best_model.joblib"


def load_bundle(model_path: Path | None = None) -> dict:
    path = Path(model_path) if model_path else DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"No saved model at {path}. Run: python -m src.train"
        )
    bundle = joblib.load(path)
    saved_names = bundle.get("feature_names") or FEATURES
    if list(saved_names) != list(FEATURES):
        raise ValueError(
            "Saved feature_names do not match FEATURES in feature_extraction.py. "
            "Retrain after changing the feature list."
        )
    return bundle


def predict_url(url: str, bundle: dict | None = None) -> dict:
    """Return a JSON-serialisable prediction for a single URL."""
    if bundle is None:
        bundle = load_bundle()
    model = bundle["model"]
    feats = extract_features(url)
    vec = np.asarray([features_to_vector(feats)], dtype=np.float64)
    pred = int(model.predict(vec)[0])
    proba = None
    if hasattr(model, "predict_proba"):
        proba = float(model.predict_proba(vec)[0, 1])
    label = bundle.get("label_map", {0: "legitimate", 1: "phishing"}).get(
        pred, str(pred)
    )
    return {
        "url": url,
        "prediction": label,
        "is_phishing": pred,
        "phishing_probability": proba,
        "suspicious": suspicious_reasons(url),
        "features": feats,
        "model_name": bundle.get("model_name"),
    }


def predict_urls(urls, bundle: dict | None = None) -> pd.DataFrame:
    if bundle is None:
        bundle = load_bundle()
    records = [predict_url(u, bundle=bundle) for u in urls]
    rows = []
    for rec in records:
        rows.append(
            {
                "url": rec["url"],
                "prediction": rec["prediction"],
                "phishing_probability": rec["phishing_probability"],
                "suspicious": "; ".join(rec["suspicious"]),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("Usage: python -m src.predict <url> [<url> ...]")
        sys.exit(2)
    bundle = load_bundle()
    for url in argv:
        rec = predict_url(url, bundle=bundle)
        print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
