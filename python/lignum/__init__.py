"""
lignum: bit-exact, fast inference for LightGBM, XGBoost and CatBoost models.

`lignum.load(path)` reads LightGBM (`model.txt`, JSON), XGBoost (JSON, UBJSON) and CatBoost
(`.cbm`, JSON) models or lignum's own `.bin` file; `Model.predict` takes numpy arrays, pandas DataFrames or Arrow
data. Predictions equal the library's `predict` bit for bit, with the interpreter or with trees
compiled to native code (`Model.compile`).
"""

from __future__ import annotations

import os
import statistics
import sys
import time
import warnings
from typing import Any

import numpy as np

from . import _core

__all__ = ["Model", "load", "catboost_hash", "cache_dir", "clear_cache"]
__version__ = "0.6.0"


def cache_dir() -> str:
    """
    Folder where `Model.compile()` keeps compiled libraries: `LIGNUM_CACHE_DIR` if set, otherwise
    `~/.cache/lignum` (Linux, or `$XDG_CACHE_HOME/lignum`), `~/Library/Caches/lignum` (macOS) or
    `%LOCALAPPDATA%\\lignum\\Cache` (Windows).
    """
    return _core.cache_dir()


def clear_cache() -> int:
    """
    Remove the compiled libraries from `cache_dir()` and return how many were removed. Models that
    already use one keep working; on Windows a library loaded by a running process stays.
    Libraries written with `compile(library=...)` are not in the cache and are not touched.
    """
    return _core.clear_cache()


def _is_pandas(X) -> bool:
    mod = type(X).__module__
    return mod == "pandas" or mod.startswith("pandas.")


def catboost_hash(category) -> int:
    """
    CatBoost's hash of a category: a string, or an integer (hashed as its decimal text, like
    CatBoost). `Model.predict` hashes categorical columns itself; this is the value the kernel
    sees, and what C and C++ callers put in the categorical columns of a float64 matrix.
    """
    return _core.catboost_hash(category)


# From this many rows, CatBoost models predict pandas frames through Arrow (parallel hashing and
# binning); below, pyarrow's fixed cost per frame (~0.3-1 ms) is more than it saves.
_ARROW_MIN_ROWS = 50_000


_MITER_MISSING_HASH = float(0x9E3779B9)  # miter's hash of a missing category (kMissingCatHash)


def _miter_categories(c_model, tc):
    """(input columns, CTR hash columns?, feature -> list, list -> hash column offset, list -> {category: code})
    of a miter model with categories of training, or None."""
    if tc is None:
        return None
    if tc["by_position"] or tc["unseen_is_missing"] or len(tc["features"]) != len(tc["lists"]):
        raise ValueError("This miter model's categories are malformed.")
    hashed = c_model.n_ctr_tables > 0
    # The hash columns follow the inputs, then the freq columns (filled by lignum itself).
    n_input = c_model.n_features - (len(tc["lists"]) if hashed else 0) - c_model.n_freq_columns
    where = {int(f): k for k, f in enumerate(tc["features"])}
    if any(f >= n_input for f in where):
        raise ValueError("This miter model's categories are malformed.")
    order = sorted(where)  # miter appends one hash column per categorical feature, in feature order
    sub = {where[f]: s for s, f in enumerate(order)}
    index = [{str(v): i for i, v in enumerate(values)} for values in tc["lists"]]
    return n_input, hashed, where, sub, index


def _miter_text(value) -> str:
    """miter's text form of a category: integral floats lose their '.0' (3.0 is "3")."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _object_factorize(raw, isna):
    """Row by row, for object columns: each value's own text (True stays "True", 1 is "1")."""
    vocab: list[str] = []
    seen: dict[str, int] = {}
    codes = np.empty(len(raw), dtype=np.intp)
    for i in range(len(raw)):
        if isna[i]:
            codes[i] = -1
            continue
        key = _miter_text(raw[i])
        idx = seen.get(key)
        if idx is None:
            idx = seen[key] = len(vocab)
            vocab.append(key)
        codes[i] = idx
    return vocab, codes


def _by_distinct_value(dtype) -> bool:
    """Whether a column of this dtype can be turned into text once per distinct value, with the
    text of each row: integers, booleans, strings and float64. Not float32/float16 (a Python float
    prints more digits than numpy's float32), object columns (True == 1 == 1.0 for hashing, while
    miter keeps "True" apart from "1") nor dates (a Timestamp prints differently from datetime64)."""
    kind = getattr(dtype, "kind", "O")
    return kind in "iubUS" or (kind == "f" and getattr(dtype, "itemsize", 0) == 8)


def _miter_factorize(values, is_pandas: bool):
    """(distinct categories as miter's text, codes into them; -1 = missing), as miter factorizes a column."""
    if is_pandas:
        pd = sys.modules["pandas"]
        if isinstance(values.dtype, pd.CategoricalDtype):
            raw_cats = values.cat.categories.tolist()
            raw_codes = np.asarray(values.cat.codes.to_numpy(), dtype=np.intp)
        elif _by_distinct_value(values.dtype) or isinstance(values.dtype, pd.StringDtype):
            raw_codes, uniques = pd.factorize(values, sort=False, use_na_sentinel=True)
            raw_cats = uniques.tolist()
            raw_codes = np.asarray(raw_codes, dtype=np.intp)
        else:
            return _object_factorize(values.to_numpy(), pd.isna(values).to_numpy(dtype=bool))
    else:
        raw = np.asarray(values)
        if raw.size == 0:
            return [], np.empty(0, dtype=np.intp)
        if np.issubdtype(raw.dtype, np.floating):
            isna = np.isnan(raw)
        else:
            isna = np.array([v is None or (isinstance(v, float) and v != v) for v in raw], dtype=bool)
        if not _by_distinct_value(raw.dtype):
            return _object_factorize(raw, isna)
        valid = ~isna
        uniques, inv = np.unique(raw[valid], return_inverse=True)
        raw_cats = uniques.tolist()
        raw_codes = np.full(len(raw), -1, dtype=np.intp)
        raw_codes[valid] = inv

    # Canonicalize distinct values (only O(K) where K = cardinality, never O(N))
    # and collapse any duplicates after _miter_text (e.g. 3 and 3.0 -> "3").
    vocab: list[str] = []
    seen: dict[str, int] = {}
    remap = np.empty(len(raw_cats) + 1, dtype=np.intp)
    need_remap = False
    for k, v in enumerate(raw_cats):
        key = _miter_text(v)
        idx = seen.get(key)
        if idx is None:
            idx = seen[key] = len(vocab)
            vocab.append(key)
        if idx != k:
            need_remap = True
        remap[k] = idx
    remap[-1] = -1
    if need_remap:
        raw_codes = remap[raw_codes]
    return vocab, raw_codes


def _arrow_table(frame):
    """A pandas DataFrame as a pyarrow Table, or None (no pyarrow, or columns Arrow cannot convert).
    CatBoost models predict large frames through Arrow: columns are hashed and binned per block
    in parallel, instead of a float64 matrix built column by column in Python first."""
    try:
        import pyarrow as pa
    except ImportError:
        return None
    try:
        return pa.Table.from_pandas(frame, preserve_index=False)
    except (pa.ArrowException, TypeError, ValueError):
        return None


def _has_category_columns(frame) -> bool:
    """Whether a DataFrame has a pandas `category` column: through pandas' blocks (~0.2 µs), as
    `frame.dtypes` costs ~10 µs per call, which a one-row prediction would feel."""
    categorical = sys.modules["pandas"].CategoricalDtype  # a frame is here, so pandas is imported
    try:
        return any(isinstance(block.dtype, categorical) for block in frame._mgr.blocks)
    except AttributeError:  # pandas internals changed: the public way
        return any(isinstance(dtype, categorical) for dtype in frame.dtypes)


def _category_hashes(column) -> np.ndarray:
    """Hashes of one categorical column (a 1-D array) as float64."""
    return _core._catboost_hashes(np.asarray(column, dtype=object))


class Model:
    """
    A loaded LightGBM, XGBoost or CatBoost model.

    Create it with `lignum.load()`. Predictions use the interpreter, or the compiled trees after
    `compile()` / `load(..., compiled=...)`; both give the same, bit-identical results.
    """

    def __init__(self, _c_model, validate_features: bool = True):
        self._c_model = _c_model
        self._categorical = frozenset(_c_model.categorical_features)
        self._cat_mask = [1 if j in self._categorical else 0 for j in range(_c_model.n_features)] if self._categorical else []
        self._category_cache: dict[int, tuple[Any, np.ndarray]] = {}  # id(categories) -> (categories, hashes)
        self._feature_names = list(_c_model.feature_names)
        self._names_index: Any = None     # pandas Index of the feature names, made on first use
        self._checked_columns: Any = None  # the last columns object that passed the check
        # LightGBM's / XGBoost's categories of training (see _frame_with_training_codes), or None.
        self._training_categories: dict | None = _c_model.training_categories
        self._tc_has = self._training_categories is not None
        self._tc_by_pos = bool(self._training_categories["by_position"]) if self._tc_has else False
        self._tc_n_lists = len(self._training_categories["lists"]) if self._tc_has else 0
        self._tc_where = (
            {feature: k for k, feature in enumerate(self._training_categories["features"])}
            if (self._tc_has and not self._tc_by_pos) else {}
        )
        self._training_index: dict[int, Any] = {}  # list -> pandas Index of its categories, made on first use
        self._recode_cache: dict[tuple[int, int], tuple[Any, np.ndarray | None]] = {}
        # miter models with categorical features: inputs are encoded as miter does (_miter_matrix).
        self._miter = _c_model.source == "miter"
        self._miter_cats = _miter_categories(_c_model, self._training_categories) if self._miter else None
        # A miter model saved without its categories (lignum < 0.5.1) cannot encode categories itself.
        self._miter_uncoded = (self._miter and self._miter_cats is None
                               and (_c_model.has_categorical_splits or _c_model.n_ctr_tables > 0))
        self._n_input_names = self._miter_cats[0] if self._miter_cats is not None else len(self._feature_names)
        # Only models that split on categories read pandas category columns as codes: the others
        # skip the check (~1-3 µs a call) and convert frames with numpy as before.
        self._codes_from_frames = (not _c_model.is_catboost and not self._miter
                                   and (self._training_categories is not None or _c_model.has_categorical_splits))
        self.validate_features = validate_features

    @property
    def feature_names(self) -> list[str] | None:
        """Names of the columns the model was trained on, in order, or None when the model has no
        names (trained on a matrix). `X[model.feature_names]` puts a DataFrame's columns in the
        model's order."""
        return list(self._feature_names) if self._feature_names else None

    def _check_columns(self, columns) -> None:
        """Raise ValueError when a DataFrame's columns do not start with the model's feature names.
        Frames without names (e.g. built from a numpy array: integer column labels) are used by
        position, like numpy arrays."""
        if columns is self._checked_columns or columns.dtype.kind not in "OU":
            return
        if self._names_index is None:
            import pandas as pd

            self._names_index = pd.Index(self._feature_names[:self._n_input_names])
        n = len(self._names_index)
        if not (columns if len(columns) == n else columns[:n]).equals(self._names_index):
            if self._miter_cats is not None:  # the names of the hash columns are lignum's, not the user's
                raise ValueError(f"The input's columns {list(columns[:n])} are not the model's feature names "
                                 f"{list(self._names_index)}; select them with X[model.feature_names].")
            # Mismatch, or a LightGBM name with spaces (stored with '_'): C++ decides and explains.
            self._c_model.check_feature_names([str(c) for c in columns])
        self._checked_columns = columns

    def _miter_matrix(self, X) -> np.ndarray:
        """float64 matrix of any input for a miter model with categorical features, as miter's
        predict sees it: numeric columns as numbers; a categorical column as the code of its
        category in training (miter's text form of the value: 3.0 is "3"), OTHER (the number of
        categories) for a category not seen in training, MISSING (that number + 1) for a missing
        value; with CTR tables, the 32-bit hashes of the categories in the columns after the inputs."""
        assert self._miter_cats is not None  # only called for miter models with categories
        n_input, hashed, where, sub, index = self._miter_cats
        is_frame = _is_pandas(X)
        if is_frame and X.ndim == 1:  # a Series is one row
            X = X.to_frame().T
        if not is_frame:
            X = np.asarray(X) if isinstance(X, np.ndarray) else np.asarray(X, dtype=object)
            if X.ndim == 1:  # one row
                X = X.reshape(1, -1)
            if X.ndim != 2:
                raise ValueError("Input must be 2-D (rows x features), or one row.")
        n_rows, n_cols = X.shape
        if n_cols < n_input:
            raise ValueError(f"The input has {n_cols} columns but the model has {n_input} features.")
        out = np.empty((n_rows, self.n_features), dtype=np.float64)
        for j in range(n_input):
            col = X.iloc[:, j] if is_frame else X[:, j]
            k = where.get(j)
            if k is None:
                out[:, j] = (col.to_numpy(dtype=np.float64, na_value=np.nan) if is_frame
                             else np.asarray(col, dtype=np.float64))
                continue
            vocab, codes = _miter_factorize(col, is_frame)
            n_cats = len(index[k])
            table = np.array([index[k].get(v, n_cats) for v in vocab] + [n_cats + 1], dtype=np.float64)
            out[:, j] = table[codes]  # code -1 (missing) takes the trailing MISSING
            if hashed:
                hashes = _core._catboost_hashes(np.array(vocab, dtype=object)) if vocab else np.empty(0)
                out[:, n_input + sub[k]] = np.append(hashes, _MITER_MISSING_HASH)[codes]
        return out

    def _catboost_frame(self, X) -> np.ndarray:
        """float64 matrix of a pandas DataFrame, column by column: categorical columns as the
        hashes of their categories (cached per categories object) indexed by their codes."""
        mgr = getattr(X, "_mgr", None)
        blocks = getattr(mgr, "blocks", None) if mgr is not None else None
        if blocks is not None:
            n_rows, n_cols = X.shape
            fast = _core._catboost_blocks(
                blocks, n_rows, n_cols, self.n_features,
                self._cat_mask, self._category_cache, self._category_table, X.columns,
            )
            if fast is not None:
                return fast
        out_cols = min(X.shape[1], self.n_features)
        out = np.empty((X.shape[0], out_cols), dtype=np.float64)
        iter_arrays = getattr(X, "_iter_column_arrays", None)  # pandas internals: ~1 µs per column
        arrays = iter_arrays() if iter_arrays is not None else (X.iloc[:, j].array for j in range(out_cols))
        for j, a in enumerate(arrays):
            if j >= out_cols:
                break
            if j not in self._categorical:
                out[:, j] = a if isinstance(a, np.ndarray) else a.to_numpy(dtype=np.float64, na_value=np.nan)
            elif hasattr(a, "codes") and hasattr(a, "categories"):  # pandas Categorical
                codes = np.asarray(a.codes)
                if (codes < 0).any():
                    raise ValueError(f"Categorical column {X.columns[j]!r} has missing values; CatBoost needs a category "
                                     "(e.g. the string 'nan') in every row.")
                out[:, j] = self._category_table(a.categories)[codes]
            else:
                out[:, j] = _core._catboost_hashes(a if isinstance(a, np.ndarray) and a.dtype == object else np.asarray(a, dtype=object))
        return out

    def _category_table(self, categories) -> np.ndarray:
        """Hashes of a pandas categories Index. Cached (bounded to 256 entries, holding references to
        the cached Index objects for fast identity hits), so small frames do not rehash categories."""
        cache = self._category_cache
        entry = cache.get(id(categories))
        if entry is not None and entry[0] is categories:
            return entry[1]
        if len(cache) >= 256:
            cache.clear()
        hashes = _core._catboost_hashes(categories.to_numpy(dtype=object))
        cache[id(categories)] = (categories, hashes)
        return hashes

    def _recode_table(self, categories, k: int, name) -> np.ndarray | None:
        """Codes of training of a column's categories (an Index), as float64 with NaN for missing and
        one trailing NaN (code -1, a missing value, indexes it); None when every category keeps its
        code. Cached (bounded to 256 entries, holding references to the cached Index objects)."""
        cache = self._recode_cache
        key = (id(categories), k)
        entry = cache.get(key)
        if entry is not None and entry[0] is categories:
            return entry[1]
        tc = self._training_categories
        assert tc is not None  # only called for models with categories of training
        index = self._training_index.get(k)
        if index is None:
            import pandas as pd

            index = self._training_index[k] = pd.Index(tc["lists"][k])
        positions = index.get_indexer_for(categories)  # what Categorical.set_categories(index) does
        unseen = positions < 0
        if unseen.any() and not tc["unseen_is_missing"]:
            raise ValueError(f"Category {categories[int(np.argmax(unseen))]!r} of column {name!r} is not one of the categories the "
                             "model was trained with (XGBoost rejects it too).")
        if len(positions) <= len(index) and np.array_equal(positions, np.arange(len(positions))):
            table = None
        else:
            table = np.append(np.where(unseen, np.nan, positions.astype(np.float64)), np.nan)
        if len(cache) >= 256:
            cache.clear()
        cache[key] = (categories, table)
        return table

    def _frame_with_training_codes(self, X) -> np.ndarray:
        """float64 matrix of a DataFrame with pandas `category` columns, as LightGBM's and XGBoost's
        predict see it: each category column gives the code its category had in training (the
        model's lists of categories: LightGBM's k-th list for the k-th category column, XGBoost's
        per column), missing (LightGBM) or an error (XGBoost) for a category not in it, NaN for a
        missing value; without lists of training, the column's own codes."""
        mgr = getattr(X, "_mgr", None)
        blocks = getattr(mgr, "blocks", None) if mgr is not None else None
        if blocks is not None:
            n_rows, n_cols = X.shape
            fast = _core._coded_blocks(
                blocks, n_rows, n_cols, self.n_features,
                self._tc_has, self._tc_by_pos, self._tc_n_lists, self._tc_where,
                self._recode_cache, self._recode_table, X.columns,
            )
            if fast is not None:
                return fast
        from pandas import CategoricalDtype

        tc = self._training_categories
        out_cols = min(X.shape[1], self.n_features)
        dtypes = X.dtypes
        all_categorical = [j for j in range(X.shape[1]) if isinstance(dtypes.iloc[j], CategoricalDtype)]
        lists: dict[int, int] = {}
        if tc is not None and all_categorical:
            if tc["by_position"]:
                if len(all_categorical) != len(tc["lists"]):
                    raise ValueError(f"The input has {len(all_categorical)} category columns, but the model was trained on "
                                     f"{len(tc['lists'])} pandas category columns (LightGBM rejects this too: \"train and "
                                     "valid dataset categorical_feature do not match\").")
                for k, j in enumerate(all_categorical):
                    if j < out_cols:
                        lists[j] = k
            else:
                where = {feature: k for k, feature in enumerate(tc["features"])}
                for j in all_categorical:
                    if j >= out_cols:
                        continue
                    if j not in where:
                        raise ValueError(f"Column {X.columns[j]!r} is categorical, but feature {j} of the model is numeric "
                                         "(XGBoost rejects this too).")
                    lists[j] = where[j]
        out = np.empty((X.shape[0], out_cols), dtype=np.float64)
        iter_arrays = getattr(X, "_iter_column_arrays", None)  # pandas internals: ~1 µs per column
        arrays = iter_arrays() if iter_arrays is not None else (X.iloc[:, j].array for j in range(out_cols))
        for j, a in enumerate(arrays):
            if j >= out_cols:
                break
            if not isinstance(a.dtype, CategoricalDtype):
                out[:, j] = a if isinstance(a, np.ndarray) else a.to_numpy(dtype=np.float64, na_value=np.nan)
                continue
            codes = np.asarray(a.codes)
            table = self._recode_table(a.categories, lists[j], X.columns[j]) if j in lists else None
            if table is None:
                out[:, j] = codes
                out[codes < 0, j] = np.nan  # -1: a missing value
            else:
                out[:, j] = table[codes]  # -1 takes the trailing NaN
        return out

    def _catboost_matrix(self, X) -> np.ndarray:
        """float64 matrix with category hashes in the categorical columns (CatBoost models)."""
        categorical = self._c_model.categorical_features
        if isinstance(X, (list, tuple)):
            return _core._catboost_rows(X, categorical)
        if _is_pandas(X):
            if X.ndim == 1:  # a Series is one row
                return _core._catboost_rows(X.tolist(), categorical)
            return self._catboost_frame(X)
        if isinstance(X, np.ndarray) and X.dtype.kind in "fc" and self._categorical:
            raise ValueError("This CatBoost model has categorical features; pass them as strings or integers "
                             "(an object array, a list or a pandas DataFrame), not floats.")
        A = np.asarray(X, dtype=object if not (isinstance(X, np.ndarray) and X.dtype.kind in "iu") else X.dtype)
        if A.ndim == 1:  # one row
            A = A.reshape(1, -1)
        if A.ndim != 2:
            raise ValueError("Input must be 2-D (rows x features), or one row.")
        out = np.empty(A.shape, dtype=np.float64)
        for j in range(A.shape[1]):
            out[:, j] = _category_hashes(A[:, j]) if j in self._categorical else A[:, j].astype(np.float64)
        return out

    def predict(self, X: Any, raw_score: bool = False, n_jobs: int = -1, strategy: str = "auto",
                validate_features: bool | None = None) -> np.ndarray:
        """
        Predict values for the given input data.

        For optimal performance, ensure `X` is a C-contiguous float64 array.
        Otherwise, an internal copy will be triggered, which may degrade performance.

        Parameters
        ----------
        X : array-like or Arrow data, shape (n_samples, n_features)
            The input samples to predict: anything numpy converts to a float64 matrix, or Arrow
            data through the PyCapsule interface (`pyarrow.RecordBatch` / `Table` /
            `RecordBatchReader`, polars `DataFrame`, ...). Arrow columns are used by position;
            float64, float32, integer, boolean and null columns are read without copying the
            table, nulls are NaN and dictionary (categorical) columns give their category codes.
            Predictions equal those for the same float64 matrix. pandas DataFrames are converted
            with numpy. pandas `category` columns and Arrow dictionary columns give the codes
            their categories had in training, as the library's `predict(df)` does (LightGBM: a
            category not seen in training is missing; XGBoost: `ValueError`). A 1-D
            array or a flat list is one row. CatBoost models predict pandas frames of 50,000 rows
            or more through pyarrow when it is installed (faster, same results). miter models with
            categorical features encode every input (DataFrame, numpy array, list, Series) as
            miter's predict does and give its predictions bit for bit. Arrow input of such models
            takes categorical columns as strings, integers, booleans or dictionaries of them
            (numbers with a fraction raise ValueError: miter turns them into text with Python).
            CatBoost models with categorical features take their categories as strings or
            integers: a pandas DataFrame, a numpy object array, or a list (one row) or list of
            rows; see `categorical_features` and `catboost_hash`.
        raw_score : bool, default=False
            Whether to output raw scores (leaf values) instead of transformed predictions.
        n_jobs : int, default=-1
            Number of OpenMP threads to use. `-1` means using all available logical cores.
        strategy : {'auto', 'serial', 'rows'}, default='auto'
            How the work is spread across threads. All strategies return identical results;
            only speed differs. `'serial'` runs on the calling thread (lowest latency for a
            few rows), `'rows'` splits rows between threads. `'auto'` uses `'serial'` below
            8 rows or with one thread, `'rows'` otherwise.
        validate_features : bool, optional
            Check that the column names of a pandas DataFrame or Arrow data start with
            `feature_names`, in the same order, and raise `ValueError` otherwise (a reordered or
            missing column would silently give other predictions). Default: the model's
            `validate_features` (True unless set with `load(..., validate_features=False)`).
            numpy arrays have no names and are always used by position, as are frames without
            column names and models without feature names. The check costs about 1-5 µs per call.

        Returns
        -------
        preds : ndarray, shape (n_samples,) or (n_samples, n_classes)
            The predicted values. Multiclass models return one column per class
            (probabilities, or margins with `raw_score=True`), except XGBoost
            `multi:softmax`, which returns the predicted class index.

        Examples
        --------
        ```python
        import numpy as np
        import lignum

        model = lignum.load("model.bin")
        X = np.ascontiguousarray(np.array([[1.2, 3.4], [5.6, 7.8]], dtype=np.float64))
        model.predict(X, n_jobs=2)
        # array([0.45, 0.89])
        ```
        """
        if self._miter_cats is not None:
            validate = (self.validate_features if validate_features is None else validate_features) and bool(self._feature_names)
            if not isinstance(X, np.ndarray) and not _is_pandas(X):
                # Arrow (pyarrow, polars, ...): C++ encodes the categories as miter does (src/arrow.cpp).
                if hasattr(X, "__arrow_c_array__"):
                    schema, array = X.__arrow_c_array__()
                    return self._c_model.predict_arrow(schema, array, raw_score, n_jobs, strategy, validate)
                if hasattr(X, "__arrow_c_stream__"):
                    return self._c_model.predict_arrow_stream(X.__arrow_c_stream__(), raw_score, n_jobs, strategy, validate)
            if validate and _is_pandas(X) and X.ndim == 2:
                self._check_columns(X.columns)
            return self._c_model.predict(self._miter_matrix(X), raw_score, n_jobs, strategy)
        if self._miter_uncoded and not (isinstance(X, np.ndarray) and X.dtype.kind == "f"):
            raise ValueError("This miter model was saved without its categories (miter with lignum < 0.5.1), so lignum "
                             "cannot encode categorical inputs; save it again with a newer miter, or pass miter's codes "
                             "(and CTR hash columns) as a float matrix.")
        if isinstance(X, np.ndarray) and not self._categorical:
            if X.dtype == np.float64 and X.flags.c_contiguous:
                if X.ndim == 2:
                    return self._c_model.predict(X, raw_score, n_jobs, strategy)
                if X.ndim == 1:
                    return self._c_model.predict(X.reshape(1, -1), raw_score, n_jobs, strategy)
            X_arr = np.ascontiguousarray(X, dtype=np.float64)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            return self._c_model.predict(X_arr, raw_score, n_jobs, strategy)
        validate = (self.validate_features if validate_features is None else validate_features) and bool(self._feature_names)
        is_pandas = _is_pandas(X)
        if not isinstance(X, np.ndarray) and not is_pandas:
            # Arrow PyCapsule interface: pyarrow, polars, duckdb, nanoarrow... (no pyarrow needed here).
            if hasattr(X, "__arrow_c_array__"):
                schema, array = X.__arrow_c_array__()
                return self._c_model.predict_arrow(schema, array, raw_score, n_jobs, strategy, validate)
            if hasattr(X, "__arrow_c_stream__"):
                return self._c_model.predict_arrow_stream(X.__arrow_c_stream__(), raw_score, n_jobs, strategy, validate)
        if validate and is_pandas:
            if X.ndim == 2:
                self._check_columns(X.columns)
            elif X.ndim == 1 and hasattr(X, "index"):
                self._check_columns(X.index)
        if self._categorical:
            if is_pandas and X.ndim == 2 and len(X) >= _ARROW_MIN_ROWS:
                table = _arrow_table(X)
                if table is not None:
                    try:
                        return self._c_model.predict_arrow_stream(table.__arrow_c_stream__(), raw_score, n_jobs, strategy)
                    except ValueError:
                        pass  # e.g. a column Arrow typed differently: the pandas path decides
            return self._c_model.predict(self._catboost_matrix(X), raw_score, n_jobs, strategy)
        if self._codes_from_frames and is_pandas and X.ndim == 2 and _has_category_columns(X):
            return self._c_model.predict(self._frame_with_training_codes(X), raw_score, n_jobs, strategy)
        if is_pandas and X.ndim == 2:
            mgr = getattr(X, "_mgr", None)
            blocks = getattr(mgr, "blocks", None) if mgr is not None else None
            if blocks is not None:
                n_rows, n_cols = X.shape
                fast = _core._numeric_blocks(blocks, n_rows, n_cols, self.n_features)
                if fast is not None:
                    return self._c_model.predict(fast, raw_score, n_jobs, strategy)
        if is_pandas and X.ndim == 2 and X.shape[1] > self.n_features:
            X = X.iloc[:, :self.n_features]
        X_arr = np.ascontiguousarray(X, dtype=np.float64)
        if X_arr.ndim == 1:  # one row
            X_arr = X_arr.reshape(1, -1)
        return self._c_model.predict(X_arr, raw_score, n_jobs, strategy)

    def __repr__(self) -> str:
        source = f"{self.source} " if self.source else ""
        objective = f"{self.objective}, " if self.objective else ""
        return f"<lignum.Model {source}{objective}{self.n_trees} trees, {self.n_features} features>"

    @property
    def n_outputs(self) -> int:
        """Number of model outputs: the number of classes for multiclass models, otherwise 1."""
        return self._c_model.n_outputs

    def compile(self, compiler: str = "auto", flags: str = "", *, library: str | os.PathLike | None = None,
                jobs: int = 0, block_trees: int = 16, fallback: bool = False,
                autotune: np.ndarray | None = None) -> dict:
        """
        Experimental: compile the trees to native code with the system C compiler.

        Each tree becomes C code with constant thresholds; leaves are read from per-block
        tables. Trees are grouped in blocks of `block_trees`, and a block is walked for a whole
        chunk of rows before the next one; binning of categorical features, threads and
        transforms stay in lignum and every row sums its trees in model order, so predictions
        are unchanged (bit-identical).

        Without `library`, the library is kept in a per-user cache (`lignum.cache_dir()`) and
        compiling the same model again only loads it; `lignum.clear_cache()` empties the cache.
        The code is built in a temporary folder that is always removed. Where the library is:
        `model.compiled_library`, and `library` in the returned dict.

        Parameters
        ----------
        compiler : str, default='auto'
            C compiler. `'auto'` uses `cc` on Linux and macOS; on Windows `cl` if it is on PATH,
            otherwise the newest Visual Studio with C++ tools (found with vswhere), then `gcc`
            (MinGW) and `clang`. MSVC-style compilers (`cl`, `clang-cl`) are driven with their
            own options.
        flags : str, default=''
            Optimisation flags; empty means `-O2` (gcc, clang) or `/O2` (MSVC).
        library : path, optional
            Write the library here instead of the cache, e.g. next to the `.bin` model, so
            production can attach it with `lignum.load(model_path, compiled=library)` without a
            compiler. A file path, or a folder (an existing one, or a path ending in `/`) that
            gets `lignum_<model fingerprint>_<platform>.so` (`.dll` on Windows); one folder can
            hold the libraries of several models and platforms. Always compiled anew.
        jobs : int, default=0
            Source files compiled in parallel; 0 means one per CPU core.
        block_trees : int, default=16
            Trees per generated function; larger blocks compile slower and run about the same.
        fallback : bool, default=False
            When the compiler is missing or fails, warn and keep the interpreter instead of
            raising. The returned dict then has `compiled=False` and the `error`.
        autotune : array, optional
            Sample of the data to predict on; after compiling, `autotune(sample)` picks the
            batch size from which the compiled trees are used (result under `autotune`).

        Returns
        -------
        dict
            `compiled`, timings (`codegen_ms`, `compile_ms`, `load_ms`), `source_bytes`,
            `cached`, the `library` path and the `compiler` used (empty for a cached library).

        Examples
        --------
        ```python
        model = lignum.load("model.json", format="lightgbm")
        model.save("model.bin")
        model.compile(library="model.so")      # build machine: needs a C compiler

        model = lignum.load("model.bin", compiled="model.so")  # production: no compiler
        ```
        """
        try:
            stats = dict(self._c_model.compile(compiler, flags, jobs, block_trees,
                                               "" if library is None else os.fspath(library)))
        except RuntimeError as error:
            if not fallback:
                raise
            warnings.warn(f"lignum: compiled mode unavailable, using the interpreter ({error})", RuntimeWarning, stacklevel=2)
            return {"compiled": False, "error": str(error)}
        stats["compiled"] = True
        if autotune is not None:
            stats["autotune"] = self.autotune(autotune)
        return stats

    def autotune(self, X: Any, n_jobs: int = -1, budget: float = 1.0) -> dict:
        """
        Measure the interpreter and the compiled trees on a sample and use each where it is faster.

        Which one wins depends on the model, the data and the CPU: compiled code is usually faster,
        but on data whose splits are hard to predict the branch-free interpreter can win, mostly
        for small batches. Batches of 1, 4, 16, ... rows up to the sample size are timed with
        both (about `budget` seconds in total), and `compiled_min_rows` is set to the smallest
        size from which the compiled trees win at every larger size (`sys.maxsize`: never).
        Predictions are identical either way.

        Parameters
        ----------
        X : array-like or Arrow data, shape (n_samples, n_features)
            Representative rows (a few thousand are enough).
        n_jobs : int, default=-1
            Threads, as in `predict`.
        budget : float, default=1.0
            Approximate time to spend measuring, in seconds.

        Returns
        -------
        dict
            `compiled_min_rows` and `timings`: {rows: (interpreter_us, compiled_us)}, median per call.
        """
        if not self.uses_compiled:
            raise RuntimeError("autotune needs compiled trees: call compile() or load(..., compiled=...) first.")
        budget = max(float(budget), 0.0)
        is_arrow = (not isinstance(X, np.ndarray) and not _is_pandas(X) and
                    (hasattr(X, "__arrow_c_array__") or hasattr(X, "__arrow_c_stream__")))
        if is_arrow:
            if not hasattr(X, "slice") or not hasattr(X, "__len__"):
                import pyarrow as pa

                X = pa.Table.from_batches(X) if hasattr(X, "read_next_batch") else pa.table(X)
            n_rows = len(X)
            batch_of = lambda rows: X.slice(0, rows)
        else:
            if self.validate_features and self._feature_names and _is_pandas(X):
                if X.ndim == 2:
                    self._check_columns(X.columns)
                elif X.ndim == 1 and hasattr(X, "index"):
                    self._check_columns(X.index)
            if self._codes_from_frames and _is_pandas(X) and X.ndim == 2 and _has_category_columns(X):
                X_mat = self._frame_with_training_codes(X)
            else:
                if _is_pandas(X) and X.ndim == 2 and X.shape[1] > self.n_features:
                    X = X.iloc[:, :self.n_features]
                X_mat = np.ascontiguousarray(X, dtype=np.float64)
                if X_mat.ndim == 1:
                    X_mat = X_mat.reshape(1, -1)
            n_rows = len(X_mat)
            batch_of = lambda rows: X_mat[:rows]
        if n_rows == 0:
            raise ValueError("autotune needs at least one row.")
        sizes = []
        n = 1
        while n < n_rows:
            sizes.append(n)
            n *= 4
        sizes.append(n_rows)
        per_measurement = budget / (2 * len(sizes))

        def median_us(batch, min_rows):
            self._c_model.compiled_min_rows = min_rows
            self.predict(batch, n_jobs=n_jobs)  # warm up
            times = []
            deadline = time.perf_counter() + per_measurement
            while len(times) < 3 or (time.perf_counter() < deadline and len(times) < 10000):
                t0 = time.perf_counter()
                self.predict(batch, n_jobs=n_jobs)
                times.append(time.perf_counter() - t0)
            return statistics.median(times) * 1e6

        timings = {}
        prev_min_rows = self._c_model.compiled_min_rows
        try:
            for rows in sizes:
                batch = batch_of(rows)
                timings[rows] = (median_us(batch, sys.maxsize), median_us(batch, 0))
        finally:
            self._c_model.compiled_min_rows = prev_min_rows
        threshold = sys.maxsize
        for rows in reversed(sizes):
            interpreter, compiled = timings[rows]
            if compiled > interpreter:
                break
            threshold = rows
        self._c_model.compiled_min_rows = threshold
        return {"compiled_min_rows": threshold, "timings": timings}

    @property
    def compiled_min_rows(self) -> int:
        """Batches with fewer rows use the interpreter even when compiled (set by `autotune`)."""
        return self._c_model.compiled_min_rows

    @compiled_min_rows.setter
    def compiled_min_rows(self, rows: int) -> None:
        self._c_model.compiled_min_rows = rows

    def load_compiled(self, library: str | os.PathLike) -> None:
        """
        Attach a library built earlier by `compile(library=...)` for this model: the file, or
        the folder it was written to (the file for this model and platform is picked).

        The library records which model it was generated from and the lignum ABI; a library
        for another model or lignum version raises `RuntimeError`. Loading runs the library's
        native code, so only load libraries you trust (like a pickle).
        """
        self._c_model.load_compiled(os.fspath(library))

    def decompile(self) -> None:
        """Go back to the interpreter."""
        self._c_model.decompile()

    @property
    def uses_compiled(self) -> bool:
        """Whether predictions use compiled trees."""
        return self._c_model.uses_compiled

    @property
    def compiled_library(self) -> str | None:
        """Path of the compiled library the model uses (in the cache, or where it was written or
        loaded from), or None when it uses the interpreter."""
        return self._c_model.compiled_library

    @property
    def uses_binned(self) -> bool:
        """Whether batches use the binned kernel (False when disabled or unsupported by the model)."""
        return self._c_model.uses_binned

    @property
    def categorical_features(self) -> list[int]:
        """Columns that hold categories (CatBoost models with categorical features), in order."""
        return list(self._c_model.categorical_features)

    @property
    def n_features(self) -> int:
        """Minimum number of columns the input must have."""
        return self._c_model.n_features

    @property
    def n_trees(self) -> int:
        """Number of trees. Multiclass models have one tree per class and iteration, all counted
        (like LightGBM's `num_trees()`)."""
        return self._c_model.n_trees

    @property
    def source(self) -> str | None:
        """Library the model was trained with: "lightgbm", "xgboost", "catboost" or "miter"."""
        return self._c_model.source or None

    @property
    def objective(self) -> str | None:
        """Objective as the source library names it ("binary", "multi:softprob", "Logloss"), or None
        when the file does not say."""
        return self._c_model.objective or None

    def info(self) -> dict:
        """
        Summary of the model, for logs and checks before serving it.

        Returns
        -------
        dict
            `source`, `objective`, `transform` (from raw scores to predictions: "identity",
            "sigmoid", "exp", "log1p_exp", "softmax", "argmax", "signed_square" for LightGBM's
            `reg_sqrt` or "hinge" for XGBoost's `binary:hinge`), `n_trees`, `n_leaves`,
            `n_features`, `n_outputs`, `feature_names`, `categorical_features`,
            `kernel` ("catboost", "compiled", "binned" or "direct"), `compiled_library` and
            `written_by` (lignum version that wrote a `.bin` file, otherwise None).

        Examples
        --------
        >>> lignum.load("model.txt").info()["n_trees"]
        500
        """
        c = self._c_model
        if c.is_catboost:
            kernel = "catboost"
        elif c.uses_compiled:
            kernel = "compiled"
        else:
            kernel = "binned" if c.uses_binned else "direct"
        return {
            "source": self.source,
            "objective": self.objective,
            "transform": c.transform,
            "n_trees": c.n_trees,
            "n_leaves": c.n_leaves,
            "n_features": c.n_features,
            "n_outputs": c.n_outputs,
            "feature_names": self.feature_names,
            "categorical_features": self.categorical_features,
            "kernel": kernel,
            "compiled_library": c.compiled_library,
            "written_by": c.written_by or None,
        }

    def save(self, filepath: str | os.PathLike) -> None:
        """
        Save the model in lignum's binary format (`.bin`), which loads by memory mapping in well
        under a millisecond. The compiled trees are not part of it: ship the library written by
        `compile(library=...)` next to it.

        Parameters
        ----------
        filepath : path-like
            Destination path of the `.bin` file.

        Examples
        --------
        ```python
        model.save("optimized_model.bin")
        ```
        """
        self._c_model.save(os.fspath(filepath))


def load(filepath: str | os.PathLike, format: str = "auto", binned: bool = True,
         compiled: str | os.PathLike | None = None, validate_features: bool = True) -> Model:
    """
    Load a trained model: LightGBM, XGBoost or CatBoost files, or a lignum `.bin`.

    Parameters
    ----------
    filepath : path-like
        Path to the model file on disk.
    format : {'auto', 'lignum', 'lightgbm', 'xgboost', 'catboost'}, default='auto'
        Library of the model. The file's own bytes tell which of its formats it is, so 'auto'
        loads a lignum `.bin`, a LightGBM `model.txt` (`save_model`) or `dump_model()` JSON,
        an XGBoost `.json` or `.ubj` (`save_model`) and a CatBoost `.cbm` (`save_model`) or JSON
        (`save_model(..., format="json")`). Naming the library only adds a check. Objectives
        lignum does not know are rejected (`RuntimeError`), so as not to predict without the
        library's output transform.
    binned : bool, default=True
        Prepare the binned kernel: inputs are mapped once per row to integer bin codes and
        categorical decisions are precomputed, so the tree walk compares small integers. Results are identical either way; False keeps
        only the direct traversal (lower memory use).
    compiled : path, optional
        Library written by `Model.compile(library=...)` for this model, or the folder it was
        written to (the file for this model and platform is picked); predictions then use the
        compiled trees without compiling again. Needs `binned=True`. A library for another
        model or lignum version raises `RuntimeError`. Only load libraries you trust.
    validate_features : bool, default=True
        Default of `Model.predict(..., validate_features=...)`: check the column names of pandas
        and Arrow inputs against the model's feature names. Also settable later as
        `model.validate_features`.

    Returns
    -------
    model : lignum.Model
        The loaded model, ready for immediate inference.

    Raises
    ------
    FileNotFoundError
        If the specified `filepath` does not exist.

    Examples
    --------
    ```python
    import lignum

    model = lignum.load("xgboost_model.json", format="xgboost")
    ```
    """
    path = os.fspath(filepath)
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    model = Model(_core.load(path, format, binned), validate_features)
    if compiled is not None:
        model.load_compiled(compiled)
    return model
