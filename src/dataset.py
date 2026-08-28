"""Download, subsample, and split the PhiUSIIL phishing URL dataset.

The public CSV contains many precomputed page features. This project uses
only the URL string and the binary label; page content is never fetched.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)
ZIP_NAME = "phiusiil+phishing+url+dataset.zip"
CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"

# Laptop-sized working sample. Original N is recorded in dataset_meta.json.
SUBSAMPLE_N = 40_000
SEED = 42
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

DATASET_CITATION = (
    "Prasad, A. and Chandra, S. (2024). PhiUSIIL Phishing URL (Website) "
    "[Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5B338  "
    "Paper: https://doi.org/10.1016/j.cose.2023.103545"
)


def download_zip(dest: Path | None = None, timeout: int = 120) -> Path:
    """Download the UCI zip if it is not already on disk."""
    import requests

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = dest or (RAW_DIR / ZIP_NAME)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest
    response = requests.get(UCI_ZIP_URL, timeout=timeout)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


def extract_csv(zip_path: Path, dest_dir: Path | None = None) -> Path:
    dest_dir = dest_dir or RAW_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / CSV_NAME
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path
    with zipfile.ZipFile(zip_path) as zf:
        zf.extract(CSV_NAME, path=dest_dir)
    return csv_path


def load_url_label_frame(csv_path: Path) -> pd.DataFrame:
    """Read URL + original label; map to ``is_phishing`` (1 = phishing).

    PhiUSIIL coding (UCI documentation): label 1 = legitimate, 0 = phishing.
    This project uses the opposite polarity so that the positive class is
    phishing, which matches a detection task.
    """
    df = pd.read_csv(csv_path, usecols=["URL", "label"])
    df = df.rename(columns={"URL": "url", "label": "source_label"})
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"].str.len() > 0].copy()
    df["is_phishing"] = (df["source_label"] == 0).astype(int)
    df["row_id"] = df.index.astype(int)
    return df.reset_index(drop=True)


def subsample_and_split(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Stratified subsample then 70/15/15 train/val/test, seed 42."""
    n_orig = len(df)
    if n_orig > SUBSAMPLE_N:
        df_use, _ = train_test_split(
            df,
            train_size=SUBSAMPLE_N,
            stratify=df["is_phishing"],
            random_state=SEED,
        )
        df_use = df_use.reset_index(drop=True)
    else:
        df_use = df.reset_index(drop=True)

    train, temp = train_test_split(
        df_use,
        test_size=(VAL_FRAC + TEST_FRAC),
        stratify=df_use["is_phishing"],
        random_state=SEED,
    )
    relative_test = TEST_FRAC / (VAL_FRAC + TEST_FRAC)
    val, test = train_test_split(
        temp,
        test_size=relative_test,
        stratify=temp["is_phishing"],
        random_state=SEED,
    )
    splits = {
        "train": train.reset_index(drop=True),
        "val": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }
    return splits


def _balance(frame: pd.DataFrame) -> dict:
    vc = frame["is_phishing"].value_counts().to_dict()
    return {
        "n": int(len(frame)),
        "n_phishing": int(vc.get(1, 0)),
        "n_legitimate": int(vc.get(0, 0)),
    }


def write_splits(splits: dict[str, pd.DataFrame], original_n: int) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["row_id", "url", "is_phishing", "source_label"]
    for name, frame in splits.items():
        out = PROCESSED_DIR / f"{name}.csv"
        frame[cols].to_csv(out, index=False)

    used = pd.concat(splits.values(), ignore_index=True)
    meta = {
        "dataset_name": "PhiUSIIL Phishing URL (Website)",
        "source_url": UCI_ZIP_URL,
        "uci_page": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
        "citation": DATASET_CITATION,
        "status": "FULL-public",
        "original_n": int(original_n),
        "used_n": int(len(used)),
        "subsample_n": SUBSAMPLE_N,
        "seed": SEED,
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "label_coding": {
            "source_label": "1=legitimate, 0=phishing (PhiUSIIL/UCI)",
            "is_phishing": "1=phishing, 0=legitimate (this project)",
        },
        "original_class_balance": None,
        "used_class_balance": _balance(used),
        "split_sizes": {k: _balance(v) for k, v in splits.items()},
        "features": "URL-string only; page HTML/JS never downloaded",
    }
    meta_path = PROCESSED_DIR / "dataset_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    index_payload = {
        name: frame["row_id"].astype(int).tolist() for name, frame in splits.items()
    }
    (PROCESSED_DIR / "split_indices.json").write_text(
        json.dumps({k: {"n": len(v), "row_ids_head": v[:20]} for k, v in index_payload.items()}, indent=2),
        encoding="utf-8",
    )
    # Full indices as CSV (smaller / easier to git than a huge JSON list).
    idx_rows = []
    for name, frame in splits.items():
        part = frame[["row_id"]].copy()
        part["split"] = name
        idx_rows.append(part)
    pd.concat(idx_rows, ignore_index=True).to_csv(
        PROCESSED_DIR / "split_indices.csv", index=False
    )
    return meta_path


def write_tiny_sample(splits: dict[str, pd.DataFrame], n_per_class: int = 40) -> Path:
    """A small CSV for tests and README examples (not used for metrics)."""
    train = splits["train"]
    parts = []
    for label in (0, 1):
        part = train[train["is_phishing"] == label]
        k = min(n_per_class, len(part))
        parts.append(part.sample(n=k, random_state=SEED))
    sample = pd.concat(parts, ignore_index=True)
    path = DATA_DIR / "sample_urls.csv"
    sample[["url", "is_phishing"]].to_csv(path, index=False)
    return path


def _locate_source_csv() -> Path:
    """Return the full PhiUSIIL CSV, copying or downloading if needed."""
    import shutil

    csv_path = RAW_DIR / CSV_NAME
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path

    zip_path = RAW_DIR / ZIP_NAME
    tmp_csv = Path("/tmp/phish-dl") / CSV_NAME
    tmp_zip = Path("/tmp/phish-dl/phiusiil.zip")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if tmp_csv.exists():
        shutil.copy2(tmp_csv, csv_path)
        return csv_path
    if zip_path.exists():
        return extract_csv(zip_path)
    if tmp_zip.exists():
        shutil.copy2(tmp_zip, zip_path)
        return extract_csv(zip_path)
    return extract_csv(download_zip())


def prepare(force: bool = False) -> dict:
    """Ensure processed splits exist. Returns the loaded metadata dict."""
    meta_path = PROCESSED_DIR / "dataset_meta.json"
    train_path = PROCESSED_DIR / "train.csv"
    if (
        not force
        and meta_path.exists()
        and train_path.exists()
        and (PROCESSED_DIR / "val.csv").exists()
        and (PROCESSED_DIR / "test.csv").exists()
    ):
        return json.loads(meta_path.read_text(encoding="utf-8"))

    csv_path = _locate_source_csv()

    df = load_url_label_frame(csv_path)
    original_n = int(len(df))
    original_balance = _balance(df)
    splits = subsample_and_split(df)
    meta_path = write_splits(splits, original_n=original_n)
    write_tiny_sample(splits)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["original_class_balance"] = original_balance
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def load_splits() -> dict[str, pd.DataFrame]:
    prepare()
    return {
        name: pd.read_csv(PROCESSED_DIR / f"{name}.csv")
        for name in ("train", "val", "test")
    }


if __name__ == "__main__":
    meta = prepare()
    print(json.dumps(meta, indent=2))
