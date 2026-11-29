"""miter models (fixtures written by miter, data/miter/generate.py): predictions equal miter's bit for
bit for inputs as users pass them. lignum encodes categorical columns as miter does: the code of the
category in training, OTHER for a category not seen in training, MISSING for a missing value, and
the 32-bit category hashes of miter's CTR tables. Every test runs on the three kernels (conftest.py)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import lignum

DATA = Path(__file__).resolve().parent / "data" / "miter"
CASES = ["binary_leafwise", "multiclass_symmetric_ctr", "regression_symmetric"]


def _value(v):
    return float.fromhex(v["float"]) if isinstance(v, dict) else v


def _fixture(name: str):
    doc = json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))
    X = pd.DataFrame({c: [_value(v) for v in doc["rows"][c]] for c in doc["columns"]})
    for c in X.columns:
        X[c] = pd.Categorical(X[c]) if c in doc["categorical"] else X[c].astype(np.float64)
    raw = np.array([[float.fromhex(v) for v in r] for r in doc["raw"]])
    pred = np.array([[float.fromhex(v) for v in r] for r in doc["pred"]])
    return doc, X, raw, pred


def _squeeze(a: np.ndarray) -> np.ndarray:
    return a[:, 0] if a.shape[1] == 1 else a


@pytest.mark.parametrize("name", CASES)
def test_dataframe_equals_miter(name):
    doc, X, raw, pred = _fixture(name)
    model = lignum.load(DATA / f"{name}.bin")
    assert model.source == "miter"
    np.testing.assert_array_equal(model.predict(X, raw_score=True), _squeeze(raw))
    # Transformed outputs go through the platform's exp (sigmoid, softmax): the fixtures were
    # written on macOS, and glibc's or MSVC's exp may differ by an ulp. On one machine lignum and
    # miter share exp and agree bit for bit; miter's CI checks that on every platform
    # (tests/python/test_lignum_parity.py there). Here: raw scores exact, transforms within 2 ulp.
    out = model.predict(X)
    expected = pred[:, 1] if doc["task"] == "binary" else _squeeze(pred)  # lignum: P(class 1) only
    np.testing.assert_array_max_ulp(out, expected, maxulp=2)


@pytest.mark.parametrize("name", CASES)
def test_other_inputs_equal_miter(name):
    _, X, raw, _ = _fixture(name)
    model = lignum.load(DATA / f"{name}.bin")
    expected = _squeeze(raw)
    # Object array and lists of rows: the same values without pandas dtypes.
    np.testing.assert_array_equal(model.predict(X.astype(object).to_numpy(), raw_score=True), expected)
    rows = X.iloc[:20].astype(object).values.tolist()
    np.testing.assert_array_equal(np.vstack([np.atleast_2d(model.predict(r, raw_score=True)) for r in rows]).reshape(expected[:20].shape),
                                  expected[:20])
    # Categories as plain object columns, in another order than in training, and a Series as one row.
    Y = X.copy()
    for c in Y.columns:
        if isinstance(Y[c].dtype, pd.CategoricalDtype):
            Y[c] = Y[c].astype(object)
    np.testing.assert_array_equal(model.predict(Y, raw_score=True), expected)
    Z = X.copy()
    for c in Z.columns:
        if isinstance(Z[c].dtype, pd.CategoricalDtype):
            Z[c] = Z[c].cat.reorder_categories(list(reversed(Z[c].cat.categories)))
    np.testing.assert_array_equal(model.predict(Z, raw_score=True), expected)
    np.testing.assert_array_equal(np.atleast_1d(model.predict(X.iloc[3], raw_score=True)).ravel(),
                                  np.atleast_1d(expected[3]).ravel())
    # Integers instead of integral floats in the numeric-valued categorical column: same text ("3").
    W = X.copy()
    W["code"] = [None if np.isnan(v) else int(v) for v in X["code"]]
    np.testing.assert_array_equal(model.predict(W, raw_score=True), expected)


def test_feature_names_are_checked():
    _, X, _, _ = _fixture("multiclass_symmetric_ctr")
    model = lignum.load(DATA / "multiclass_symmetric_ctr.bin")
    assert model.feature_names[: X.shape[1]] == list(X.columns)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(X[list(reversed(X.columns))])


@pytest.mark.parametrize("name", CASES)
def test_arrow_equals_miter(name):
    pa = pytest.importorskip("pyarrow")
    _, X, raw, _ = _fixture(name)
    model = lignum.load(DATA / f"{name}.bin")
    expected = _squeeze(raw)
    table = pa.Table.from_pandas(X, preserve_index=False)  # category columns: dictionaries of strings
    np.testing.assert_array_equal(model.predict(table, raw_score=True), expected)
    reader = pa.RecordBatchReader.from_batches(table.schema, table.to_batches(max_chunksize=37))
    np.testing.assert_array_equal(model.predict(reader, raw_score=True), expected)
    Y = X.copy()  # plain string columns, and the numeric-valued categorical column as integers
    for c in Y.columns:
        if isinstance(Y[c].dtype, pd.CategoricalDtype):
            Y[c] = Y[c].astype(object)
    Y["code"] = pd.array([None if np.isnan(v) else int(v) for v in X["code"]], dtype="Int64")
    np.testing.assert_array_equal(model.predict(pa.Table.from_pandas(Y, preserve_index=False), raw_score=True), expected)
    large = pa.table({c: (table[c].cast(pa.large_string()) if pa.types.is_dictionary(table[c].type) else table[c])
                      for c in table.column_names})
    np.testing.assert_array_equal(model.predict(large, raw_score=True), expected)


def test_polars_equals_miter():
    pl = pytest.importorskip("polars")
    _, X, raw, _ = _fixture("multiclass_symmetric_ctr")
    model = lignum.load(DATA / "multiclass_symmetric_ctr.bin")
    np.testing.assert_array_equal(model.predict(pl.from_pandas(X), raw_score=True), raw)


def test_arrow_categories_miter_cannot_name_are_rejected():
    pa = pytest.importorskip("pyarrow")
    _, X, _, _ = _fixture("binary_leafwise")
    model = lignum.load(DATA / "binary_leafwise.bin")
    Y = X.copy()
    Y.loc[0, "code"] = 2.5  # miter turns such a number into text with Python (str): no exact C++ match
    with pytest.raises(ValueError, match="pandas DataFrame"):
        model.predict(pa.Table.from_pandas(Y, preserve_index=False))
    # The same frame through pandas is encoded as miter does.
    model.predict(Y)
    table = pa.Table.from_pandas(X, preserve_index=False)
    with pytest.raises(ValueError, match="feature names"):
        model.predict(table.select(list(reversed(table.column_names))))


def test_save_keeps_the_categories(tmp_path):
    _, X, raw, _ = _fixture("multiclass_symmetric_ctr")
    model = lignum.load(DATA / "multiclass_symmetric_ctr.bin")
    path = tmp_path / "again.bin"
    model.save(path)
    again = lignum.load(path)
    assert again._c_model.training_categories == model._c_model.training_categories
    np.testing.assert_array_equal(again.predict(X, raw_score=True), raw)
