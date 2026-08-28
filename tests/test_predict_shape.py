"""Shape and interface tests for prediction helpers. No network."""

from pathlib import Path

import numpy as np
import pytest

from src.feature_extraction import FEATURES, extract_feature_vector, extract_features

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_urls.csv"


def test_extract_features_vector_length():
    vec = extract_feature_vector("https://example.com/a/b")
    assert len(vec) == len(FEATURES)
    assert all(isinstance(x, float) for x in vec)


def test_extract_features_all_keys():
    feats = extract_features("http://10.0.0.1/update")
    assert set(feats) == set(FEATURES)
    assert list(feats) == FEATURES


def test_batch_matrix_shape():
    urls = [
        "https://www.example.com",
        "http://192.168.0.1/login",
        "http://bit.ly/x",
        "www.no-scheme.example",
    ]
    mat = np.asarray([extract_feature_vector(u) for u in urls], dtype=np.float64)
    assert mat.shape == (4, len(FEATURES))


def test_sample_csv_optional_shape():
    """If the tiny sample CSV is present, featurise it without a model."""
    if not SAMPLE.exists():
        pytest.skip("data/sample_urls.csv not shipped in this checkout")
    import pandas as pd

    df = pd.read_csv(SAMPLE)
    assert "url" in df.columns
    mat = np.asarray(
        [extract_feature_vector(u) for u in df["url"].astype(str)],
        dtype=np.float64,
    )
    assert mat.shape[1] == len(FEATURES)
    assert mat.shape[0] == len(df)


def test_predict_interface_if_model_present():
    model_path = ROOT / "models" / "best_model.joblib"
    if not model_path.exists():
        pytest.skip("trained model not present")
    from src.predict import load_bundle, predict_url, predict_urls

    bundle = load_bundle(model_path)
    rec = predict_url("https://www.example.com", bundle=bundle)
    assert rec["prediction"] in {"phishing", "legitimate"}
    assert rec["is_phishing"] in {0, 1}
    assert rec["features"].keys() == set(FEATURES)
    assert isinstance(rec["phishing_probability"], float)
    frame = predict_urls(
        ["https://www.example.com", "http://192.168.0.1/login"],
        bundle=bundle,
    )
    assert list(frame.columns) == [
        "url",
        "prediction",
        "phishing_probability",
        "suspicious",
    ]
    assert len(frame) == 2
