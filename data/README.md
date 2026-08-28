# Data

## Source (FULL-public)

PhiUSIIL Phishing URL (Website), UCI Machine Learning Repository, dataset 967.

- Direct zip: https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip
- UCI page: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- Prasad, A. and Chandra, S. (2024). Paper: https://doi.org/10.1016/j.cose.2023.103545

The original file `PhiUSIIL_Phishing_URL_Dataset.csv` has 235,795 labelled URLs
(134,850 legitimate with source label 1, 100,945 phishing with source label 0)
and many precomputed page-derived columns. This project **does not use** those
columns and **does not fetch** the HTTP pages. Only the `URL` string and the
binary label are kept.

## Working sample

A stratified subsample of 40,000 rows (seed 42) is written to
`data/processed/{train,val,test}.csv` with a 70/15/15 split (seed 42).
`is_phishing` is 1 for phishing and 0 for legitimate (the UCI polarity is
inverted so that the positive class is phishing).

The raw zip/CSV (tens of megabytes) is not committed. Recreate it with:

```bash
python scripts/download_data.py
```

`data/sample_urls.csv` is a tiny mixed sample for tests and demos. It is **not**
the evaluation set.
