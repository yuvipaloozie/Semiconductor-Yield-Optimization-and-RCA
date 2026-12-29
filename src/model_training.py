"""Fit one deterministic detector for a historical cutoff."""
from xgboost import XGBClassifier

from .preprocessing import fit_preprocessor, transform

SEED = 42


def train(x, y):
    imputer = fit_preprocessor(x)
    weight = (y == 0).sum() / y.sum()
    model = XGBClassifier(n_estimators=100, learning_rate=.1, max_depth=5,
                          scale_pos_weight=weight, random_state=SEED, eval_metric='logloss', n_jobs=2)
    model.fit(transform(imputer, x), y)
    return imputer, model
