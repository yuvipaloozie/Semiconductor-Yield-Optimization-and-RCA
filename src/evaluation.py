"""Two decisions on identical frozen, out-of-time scores."""
import json

import numpy as np
import pandas as pd
import xgboost as xgb
from .preprocessing import transform
from sklearn.metrics import average_precision_score, roc_auc_score

from .inference import score
from .model_training import train
from .preprocessing import load_records, ROOT

FP_COST, FN_COST = 500, 10000
EDGES = pd.to_datetime(['2008-09-01', '2008-09-16', '2008-10-01', '2008-10-18'])
POLICIES = {'alarm': 'Adaptive alarm', 'fixed': 'Fixed cutoff'}


def counts(y, flag):
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    tp, fp = int(sum(y & flag)), int(sum(~y & flag))
    tn, fn = int(sum(~y & ~flag)), int(sum(y & ~flag))
    return dict(records=len(y), failures=tp+fn, reviews=tp+fp, tp=tp, fp=fp, tn=tn, fn=fn,
                accuracy=(tp+tn)/len(y), alarm_rate=(tp+fp)/len(y),
                recall=tp/(tp+fn) if tp+fn else 0., precision=tp/(tp+fp) if tp+fp else 0.,
                loss=FP_COST*fp+FN_COST*fn)


def select_cutoff(y_val, scores):
    """Fixed comparator. Prefer fewer reviews on equal validation cost."""
    feasible = (h for h in np.r_[np.unique(scores), 1.01] if (scores >= h).mean() <= .10)
    return float(min(feasible, key=lambda h: (counts(y_val, scores >= h)['loss'], -h)))


def replay(validation, scores):
    """Return the rolling threshold, available capacity and decision at each step."""
    if len(validation) < 100:
        raise ValueError("Need 100 historical scores to start the replay")
    history = list(validation[-100:])
    used = 0
    for n, score_now in enumerate(scores, 1):
        # Preserve benchmark rank 90 of 100 (ascending, zero-based index 89).
        threshold = np.partition(history, 89)[89]
        available = 10 * (used + 1) < n
        alarm = available and score_now > threshold
        yield threshold, available, alarm
        used += int(alarm)
        history.pop(0)
        history.append(score_now)


def run():
    x, y, time, corrected = load_records()
    frames, folds = [], []
    for start, end in zip(EDGES, EDGES[1:]):
        split = start - pd.Timedelta(days=21)
        fit, val = time < split, (time >= split) & (time < start)
        test = (time >= start) & (time < end)
        assert time[fit].max() < time[val].min() <= time[val].max() < time[test].min()
        detector = train(x[fit], y[fit])
        validation = score(detector, x[val])
        cut = select_cutoff(y[val], validation)
        s = score(detector, x[test])
        # Native tree contributions explain the margin, not the outcome.
        test_x = transform(detector[0], x[test])
        tree = detector[1]
        contrib = tree.get_booster().predict(xgb.DMatrix(test_x), pred_contribs=True)[:, :-1]
        importance = np.abs(contrib).mean(axis=0)
        top = np.argsort(-importance)[:5]
        drivers = {str(test_x.columns[i]): float(importance[i]) for i in top}
        # Fixed historical hypothesis, no control limit inferred.
        grid = np.linspace(-.018, -.003, 40)
        pdp = []
        if '103' in test_x:
            for value in grid:
                probe = test_x.copy()
                probe['103'] = value
                pdp.append(float(tree.predict_proba(probe)[:, 1].mean()))
        frame = pd.DataFrame(dict(row=x.index[test], time=time[test], period=str(start.date()),
                                  score=s, fixed=s >= cut, actual=y[test]))
        frame["cutoff"], frame["available"], frame["alarm"] = zip(*replay(validation, s))
        frame['driver'] = test_x.columns[np.abs(contrib).argmax(axis=1)]
        frame['effect'] = contrib[np.arange(len(test_x)), np.abs(contrib).argmax(axis=1)]
        frames.append(frame)
        folds.append(dict(period=str(start.date()), train=int(fit.sum()), validation=int(val.sum()),
                          validation_fails=int(y[val].sum()), test=int(test.sum()), fixed_cutoff=cut,
                          drivers=drivers, grid=grid.tolist(), pdp=pdp, features=len(detector[0].feature_names_in_),
                          auc=roc_auc_score(y[test], s), ap=average_precision_score(y[test], s),
                          **{p: counts(y[test], frame[p]) for p in POLICIES}))
    rows = pd.concat(frames, ignore_index=True)
    assert rows.row.is_unique and rows.time.is_monotonic_increasing
    report = dict(corrected=corrected, total=len(x), failures=int(y.sum()), sensors=x.shape[1],
                  fp_cost=FP_COST, fn_cost=FN_COST, folds=folds,
                  **{p: counts(rows.actual, rows[p]) for p in POLICIES})
    out = ROOT / 'reports'
    out.mkdir(exist_ok=True)
    rows.to_csv(out/'predictions.csv', index=False)
    (out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf8')
    return report, rows
