"""Use exactly the training schema and fitted KNN for scoring."""
from .preprocessing import transform


def score(detector, x):
    imputer, model = detector
    return model.predict_proba(transform(imputer, x))[:, 1]
