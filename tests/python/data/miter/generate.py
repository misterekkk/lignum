"""Writes the miter fixtures of test_miter.py: small miter models (.bin, written by miter's lignum
bridge), the test rows (JSON) and miter's own raw scores and predictions for them.

miter depends on lignum, so lignum's tests cannot train miter models; these files stand in for
them. Run again (with a miter built against this lignum) when the model format or miter's encoding
of inputs changes:

    python tests/python/data/miter/generate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import miter
from miter import _core

HERE = Path(__file__).resolve().parent
N_TRAIN, N_TEST = 1500, 200


def frame(n: int, seed: int, tails: bool) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    num = rng.normal(size=(n, 4))
    if tails:
        num = np.sign(num) * np.expm1(np.abs(num) * 2.5)
    num[:, 3] = np.round(num[:, 3], 1)  # repeated values: rows exactly on thresholds
    num[rng.random(n) < 0.05, 1] = np.nan
    lo = rng.integers(0, 6, n)
    hi = rng.integers(0, 80, n)
    X = pd.DataFrame(num, columns=["x0", "x1", "x2", "x3"])
    X["colour"] = pd.Categorical(np.array(["red", "green", "blue", "żółty", "鳥", "n/a"])[lo])
    X["code"] = (hi % 30).astype(float)  # numbers declared categorical: miter's text is "3", not "3.0"
    X["shop"] = pd.Categorical([f"shop-{v}" for v in hi])
    score = (np.tanh(num[:, 0]) + 0.5 * np.nan_to_num(np.tanh(num[:, 1] - num[:, 2]))
             + (lo % 3 - 1) * 0.6 + np.sin(hi) * 0.8 + rng.normal(scale=0.4, size=n))
    return X, score


def perturb(X: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Missing values, categories not seen in training and extreme numbers."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    n = len(X)
    for c in ("colour", "shop"):
        v = X[c].astype(object).to_numpy().copy()
        v[rng.random(n) < 0.06] = "never seen"
        v[rng.random(n) < 0.04] = None
        X[c] = pd.Categorical(v)
    code = X["code"].to_numpy().copy()
    code[rng.random(n) < 0.05] = 999.0
    code[rng.random(n) < 0.04] = np.nan
    X["code"] = code
    for c in ("x0", "x2"):
        v = X[c].to_numpy().copy()
        v[rng.random(n) < 0.03] = np.nan
        v[rng.random(n) < 0.01] = rng.choice([np.inf, -np.inf, 1e300], 1)[0]
        X[c] = v
    return X


CASES = {
    # name: (task, tails, estimator parameters)
    "binary_leafwise": ("binary", False, dict(grow_policy="leafwise", quantizer="quantile")),
    "multiclass_symmetric_ctr": ("multiclass", True, dict(grow_policy="symmetric", quantizer="auto_dataset",
                                                         max_ctr_complexity=2)),
    "regression_symmetric": ("regression", False, dict(grow_policy="symmetric", quantizer="linear")),
}


def to_json_value(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, float):
        return {"float": float(v).hex()}  # exact, and inf survives
    return v


def main() -> None:
    for name, (task, tails, params) in CASES.items():
        X, score = frame(N_TRAIN + N_TEST, 7, tails)
        if task == "binary":
            y = (score > 0).astype(int)
        elif task == "multiclass":
            y = np.digitize(score, [-0.5, 0.5])
        else:
            y = score
        Est = miter.MiterRegressor if task == "regression" else miter.MiterClassifier
        est = Est(n_estimators=12, random_state=1, n_jobs=1, early_stopping_rounds=None, **params)
        est.fit(X.iloc[:N_TRAIN], y[:N_TRAIN], categorical_feature=["colour", "code", "shop"])
        Xt = perturb(X.iloc[N_TRAIN:].reset_index(drop=True), 11)
        _core.LignumPredictor(est._model, 0).save(str(HERE / f"{name}.bin"))
        raw = np.asarray(est._predict_raw(Xt), dtype=np.float64).reshape(len(Xt), -1)
        pred = np.asarray(est.predict(Xt) if task == "regression" else est.predict_proba(Xt), dtype=np.float64)
        rows = {c: [to_json_value(v) for v in Xt[c].astype(object).tolist()] for c in Xt.columns}
        doc = {
            "task": task,
            "categorical": ["colour", "shop"],  # pandas category columns; "code" is a float column
            "columns": list(Xt.columns),
            "rows": rows,
            "raw": [[float(v).hex() for v in r] for r in raw],
            "pred": [[float(v).hex() for v in np.atleast_1d(r)] for r in pred.reshape(len(Xt), -1)],
            "n_ctr_tables": est._model.n_ctr_tables,
        }
        (HERE / f"{name}.json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
        print(name, task, "ctr tables", est._model.n_ctr_tables, "quantile features", est._model.n_quantile_features)


if __name__ == "__main__":
    main()
