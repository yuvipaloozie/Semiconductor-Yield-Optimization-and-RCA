"""Input contract and training-only transformations."""
from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer

ROOT = Path(__file__).resolve().parents[1]


def load_records():
    data = pd.read_csv(ROOT / 'data/uci-secom.csv')
    ref = pd.read_csv(ROOT / 'data/secom_labels.data', sep=' ', header=None)
    dates = pd.to_datetime(ref[1], format='%d/%m/%Y %H:%M:%S')
    labels = data['Pass/Fail']
    if not (labels.equals(ref[0]) and dates.is_monotonic_increasing):
        raise ValueError('UCI labels or ordering changed. Revalidate row alignment.')
    raw = data['Time']
    mismatch = raw.ne(dates.dt.strftime('%Y-%m-%d %H:%M:%S'))
    swapped = dates.dt.strftime('%Y-%d-%m %H:%M:%S')
    if not raw[mismatch].equals(swapped[mismatch]):
        raise ValueError('Unrecognized timestamp mismatch')
    return data.drop(columns=['Time', 'Pass/Fail']), labels.eq(1).astype(int), dates, int(mismatch.sum())


def fit_preprocessor(x):
    keep = x.columns[(x.notna().mean() >= .5) & (x.nunique() > 1)]
    return KNNImputer(n_neighbors=5).fit(x[keep])


def transform(imputer, x):
    cols = imputer.feature_names_in_
    return pd.DataFrame(imputer.transform(x.loc[:, cols]), columns=cols, index=x.index)
