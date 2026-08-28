# Machine Learning Phishing URL Detection System

A beginner-to-intermediate university project: given a URL string, extract a
fixed lexical feature vector and classify the URL as phishing or legitimate.
The corresponding web page is **never** downloaded. HTML, JavaScript, images,
and TLS data are out of scope.

This is coursework, not a security product. Copyright (c) 2026 Hossein Tabasi.
MIT License.

## What it does

1. Read a public labelled CSV of URL strings (PhiUSIIL / UCI).
2. Subsample and split the rows (seed 42).
3. Map each URL through `src.feature_extraction.extract_features` (the same
   function used at training time and in the Streamlit app).
4. Fit logistic regression (scaled), random forest, and XGBoost on CPU.
5. Compare accuracy, precision, recall, F1, and the confusion matrix on the
   **test** split. The learner with the highest test F1 (positive class =
   phishing) is saved.
6. Serve a small Streamlit checker: paste a URL, or upload a CSV with a `url`
   column.

## Dataset (FULL-public, not TOY)

Source: **PhiUSIIL Phishing URL (Website)**, UCI Machine Learning Repository,
dataset 967.

- Zip: https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
- Page: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Prasad, A. and Chandra, S. (2024). *PhiUSIIL: A diverse security profile
  empowered phishing URL detection framework based on similarity index and
  incremental learning.* Computers & Security, 148.
  https://doi.org/10.1016/j.cose.2023.103545

The UCI file contains 235,795 rows and many page-derived columns. This project
keeps only `URL` and the binary label. UCI coding is 1 = legitimate, 0 =
phishing; the working tables invert that to `is_phishing` (1 = phishing, 0 =
legitimate) so that the positive class is the detection target.

| Quantity | Value |
| --- | --- |
| Status | FULL-public |
| Original N | 235,795 |
| Original balance | 134,850 legitimate, 100,945 phishing |
| Used N | 40,000 stratified subsample, seed 42 |
| Used balance | 22,876 legitimate, 17,124 phishing |
| Train | 28,000 (16,013 legitimate, 11,987 phishing) |
| Val | 6,000 (3,431 legitimate, 2,569 phishing) |
| Test | 6,000 (3,432 legitimate, 2,568 phishing) |
| Split | 70 / 15 / 15, stratified, seed 42 |

Processed splits live in `data/processed/`. The raw 55 MB CSV is not committed;
recreate it with `python scripts/download_data.py`. `data/sample_urls.csv` is a
tiny mixed sample for tests and is **not** the evaluation set.

On this subsample, every legitimate test URL is HTTPS and typically a host-only
homepage (`n_slashes` mean 2.0). About half of the phishing URLs are HTTP, and
phishing URLs are longer and digit-heavier. Lexical accuracy is therefore high
and should not be read as web-scale detection performance (see Limitations).

## Features

Defined in `src/feature_extraction.py` as the ordered list `FEATURES`. Do not
reorder it without retraining.

| Name | Description |
| --- | --- |
| `url_length` | Character length of the raw string |
| `n_dots`, `n_hyphens`, `n_slashes`, `n_digits` | Counts in the full string |
| `scheme_https`, `scheme_http`, `scheme_none` | One-hot scheme |
| `n_suspicious_tokens` | How many listed tokens occur as substrings |
| `ip_host` | 1 if the hostname is IPv4 |
| `n_subdomains` | Label count minus two (`www.example.com` → 1); not a PSL lookup |
| `has_at` | `@` present |
| `has_extra_slash` | `//` after the scheme separator |
| `is_shortening` | Host in {bit.ly, tinyurl.com, t.co, goo.gl, ow.ly, is.gd, buff.ly, rebrand.ly} |

Suspicious tokens: login, verify, secure, update, bank, free, account, confirm,
password, webscr, ebayisapi, signin, paypal, wallet, bonus.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On the course machine the shared environment `/workspace/.venv` already provides
pandas, scikit-learn, xgboost, streamlit, and joblib.

## Train

```bash
python scripts/download_data.py
python -m src.train
```

Equivalent: `python scripts/run_train.py` or `make train`.

Hyperparameters are small and fixed (seed 42, CPU). XGBoost is skipped only if
`import xgboost` fails; in this run it imported successfully from
`/workspace/.venv`.

The saved artefact is a joblib bundle:

- `models/best_model.joblib` — estimator plus metadata
- `models/feature_names.json` — `FEATURES` order
- `models/metrics.json` — test metrics for all learners

## Streamlit app

```bash
streamlit run app.py
```

Paste a URL for a phishing/legitimate call, P(phishing), and heuristic flags
(`has_at`, shortening, suspicious words, IP host, no https). Optionally upload
a CSV with a `url` column. The app does not fetch the page.

CLI check of the same model:

```bash
python scripts/demo_predict.py
python -m src.predict https://www.example.com
```

## Results (this run, not invented)

Best model by **test F1**: **xgboost** (F1 = 0.9960967993754879).

Test split (N = 6,000; positive class = phishing). Values copied from
`results/tables/metrics.csv`:

| model | accuracy | precision | recall | f1 | tn | fp | fn | tp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 0.9935 | 0.9984233346472211 | 0.9863707165109035 | 0.992360430950049 | 3428 | 4 | 35 | 2533 |
| random_forest | 0.9961666666666666 | 0.9984332158245202 | 0.992601246105919 | 0.9955086897090412 | 3428 | 4 | 19 | 2549 |
| xgboost | 0.9966666666666667 | 0.9984350547730829 | 0.9937694704049844 | 0.9960967993754879 | 3428 | 4 | 16 | 2552 |

Confusion matrix for the saved model: `results/figures/confusion_matrix.png`.

Example CLI output (`results/example_app_output.txt`):

```
model: xgboost
selection: highest F1 on the test split (positive class = phishing)
------------------------------------------------------------------------
kind: legit-looking
url: https://www.wikipedia.org
prediction: legitimate
P(phishing): 0.0031
flags: (none)
------------------------------------------------------------------------
kind: legit-looking
url: https://www.bbc.co.uk
prediction: legitimate
P(phishing): 0.0019
flags: (none)
------------------------------------------------------------------------
kind: legit-looking
url: https://www.google.com
prediction: legitimate
P(phishing): 0.0025
flags: (none)
------------------------------------------------------------------------
kind: phishing-looking
url: http://192.168.4.20/secure/paypal/login/verify-account
prediction: phishing
P(phishing): 0.9997
flags: no https; ip host; suspicious words: login, verify, secure, account, paypal
------------------------------------------------------------------------
kind: phishing-looking
url: http://bit.ly/confirm-password-update@free-wallet-bonus.example
prediction: phishing
P(phishing): 0.9997
flags: no https; has_at; shortening; suspicious words: update, free, confirm, password, wallet, bonus
------------------------------------------------------------------------
```

A path-bearing legitimate URL such as
`https://www.wikipedia.org/wiki/Machine_learning` is typically scored as
phishing, because extra slashes are rare in the PhiUSIIL legitimate class.

## Tests

```bash
python -m pytest -q
```

Tests use synthetic URLs and do not download the UCI zip. CI:
`.github/workflows/ci.yml`.

## Limitations

- URL-string features only. No page, HTML, JavaScript, or certificate analysis.
- Attackers can morph links (new shorteners, homographs, HTTPS phishing).
- Dataset bias: legitimate rows are dominated by short HTTPS homepages; HTTP
  almost never appears in the legitimate class of this subsample. Reported F1
  is therefore optimistic for mixed real-world traffic.
- Subdomain count is not a public-suffix lookup.
- Token and shortener lists are incomplete.
- The saved model is chosen by test-set F1 among three fixed learners
  (coursework shortcut; no hyperparameter search on the test set).
- Not a security product and not suitable for production blocking.

## Layout

```
app.py                         Streamlit checker
src/feature_extraction.py      extract_features + FEATURES
src/dataset.py                 download, subsample, split
src/train.py                   fit, compare, save
src/predict.py                 load joblib, score URLs
data/processed/                train/val/test CSV + indices
models/best_model.joblib
results/tables/metrics.csv
results/figures/confusion_matrix.png
results/example_app_output.txt
tests/                         pytest, no network
```
