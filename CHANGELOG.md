# Changelog

All notable changes to lignum (`pip install pylignum`). The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/) (before 1.0, minor versions may change the API).

## [Unreleased]

### Added

- **Frequency columns for miter models (`Model::freq_columns`, `ir::Forest::freq_columns`)**: an
  input column that lignum fills before prediction from a one-column CTR table keyed by the
  category hash of a miter categorical (miter's FREQ count features). Filled on every path
  (KNode, binned, symmetric, compiled, `predict_columns`, Arrow); validated at build and load.
  Binary format 0.11 (`InfoHeader::freq_columns_bytes`) only for models that have such columns;
  all other models are still written as 0.10.

## [0.6.0] — 2026-12-04

### Added

- **Vector leaves (`tree_output::All`)** across `ir::Forest`, KNode, binned, symmetric, and
  compiled kernels, as well as binary format 0.10 (`ExtensionHeader::n_leaf_widths`). A single
  shared-structure multiclass tree adds `n_outputs` consecutive values per leaf to all K class
  margins in one traversal. `Model::total_leaves()` counts each vector leaf as one leaf.
- **`Model::predict_raw_from` and `lignum::predict_columns_raw_from`**: add tree margins onto
  caller-supplied margins in `inout` without re-adding `base_scores`.
- **Oblivious trees in `ir::Forest`** (`ir::Tree::levels` and `ir::Tree::leaves`): a binned miter
  forest of oblivious trees builds its symmetric kernel straight from the levels
  (`Model::symmetric_only`), without complete trees, KNodes or ONodes; other cases expand the trees
  first. Such models cannot be saved or compiled (`std::logic_error`). Predictions are bit-identical
  to the complete form's. `build_model(ir::Forest&&)` frees the IR's leaves while building.

### Changed

- `build_model` and the binned build allocate their final vectors at their exact size (no growth
  slack), and the symmetric kernel shares `Model::leaf_values` instead of copying the leaf table
  when the trees' leaves are contiguous. A deep miter model's predictor is about half the size.

### Fixed

- Validate vector-leaf `[first, first + n_outputs)` bounds inside `BinnedForest` (BNode and
  ONode trees) at load time before `detect_symmetric_forest` reads leaf vectors.
- Reject `tree_output::All` in binary files older than format 0.10.
- Key compiled leaf-table slots by `(leaf_ref, width)` so scalar and vector trees sharing an
  offset do not alias.
- Pass `margins_from_out` down to kernels instead of copying `Model` in `predict_raw_from` /
  `predict_columns_raw_from`, avoiding a data race with concurrent `compile` / `decompile`.
- Specialize `BinnedKernel` on vector leaves and hoist the per-tree `tree_output::All` check out
  of hot row loops so scalar multiclass models keep full throughput.

## [0.5.2] — 2026-11-30

### Added

- **`lignum::predict_columns` and `lignum::ColumnSource` are public** (`include/lignum/columns.hpp`,
  also through `lignum/lignum.hpp`): columnar input for the binned kernel, which the Arrow path
  already used internally. A caller implements `ColumnSource::read` (a range of rows of one column
  as doubles) and gets the predictions of the same data as a float64 matrix, without building a
  row-major copy. miter uses it to predict DataFrames.

### Changed

- **Faster encoding of miter categories:**
  - Arrow strings are looked up in the category index without a copy per value (`std::string_view`).
  - In Python, integer, boolean, string and float64 columns (pandas or numpy) are turned into
    miter's text once per distinct value instead of once per row.
  - Object, date and float32 columns still go row by row: grouping them by value would merge `True`
    with `1` (pandas' hashing), print dates differently from miter, or print float32 values with a
    Python float's digits (`0.10000000149011612` instead of `0.1`). A new test checks the encoding
    against the row-by-row text for 16 kinds of column.
  Predictions are unchanged.

## [0.5.1] — 2026-11-29

### Fixed

- **miter models with categorical features now predict pandas DataFrames correctly.** Before,
  `Model.predict(df)` gave the frame's own pandas category codes to the trees instead of miter's,
  so predictions were silently wrong (up to 0.57 in probability on a test model), and models with
  CTR splits rejected frames for lacking the hash columns. miter now stores its categories of
  training in the model (`ir::Forest::categories`, saved in `.bin` as the 0.9 categories), and
  `predict` encodes every input as `miter`'s own predict does: the code of the category in training,
  OTHER for an unseen category, MISSING for a missing value, miter's text form of numbers (`3.0` is
  `"3"`), and the 32-bit category hashes of the CTR tables. DataFrames (category or object columns),
  numpy arrays, lists and Series give miter's predictions bit for bit on all three kernels.
- **Arrow input of such models** (pyarrow tables and streams, polars) is encoded the same way in
  C++, instead of giving dictionary codes to the trees: categorical columns as strings (utf8, large,
  views), dictionaries of strings, numbers or booleans, integers, booleans and integral floats.
  Numbers with a fraction in a categorical column raise `ValueError` (miter turns them into text with
  Python, which C++ does not reproduce exactly); so do null rows of a record batch.
- Models saved by an older miter (without categories) reject DataFrames, numpy object arrays and
  lists with an error that explains it, and still take miter's codes as floats.

### Added

- `build_model` validates miter categories (miter source, text values, one list per categorical
  column, at most 253 categories); the Python model has `n_ctr_tables`.
- Tests on real miter models (`tests/python/test_miter.py`, fixtures written by miter with
  `tests/python/data/miter/generate.py`), run on the binned, direct and compiled kernels, from
  pandas, numpy, lists, pyarrow and polars. Two of the models seed the `.bin` fuzzer
  (`tests/fuzz/make_corpus.py`), so it reaches miter's sections of format 0.10.

## [0.5.0] — 2026-11-27

### Added

- **Native support for `miter` models (`model_source::Miter = 4`).**
  - Direct in-memory construction via `lignum::build_model(const ir::Forest&, bool binned)` (no
    disk round-trip needed) with `n_outputs`-wide multiclass outputs (`transform::Softmax`),
    two-branch miter sigmoid, and `num_iteration` sub-forests.
  - **Oblique splits (`k <= 3`)** using miter's exact 16-bit quantizer semantics — both affine
    quantizers and piecewise-linear **quantile Q16 quantizers (`quantizer_knots`)** — bit-exact
    across direct (`KNode`), binned (`ONode`), and `compile()` C codegen (with anti-FMA barriers).
  - **Native online ordered CTR tables (`CtrTableHeader`, `slot_kind::Ctr`, `feature_kind::Ctr`)**:
    1–3 column hashed categorical combinations looked up directly in open-addressed hash tables
    across direct, binned, and compiled modes.
  - **Symmetric (oblivious) miter tree kernel (`SymForest`, `SymBinnedKernel`, compiled `sym_tree`)**:
    automatically detected for level-wise symmetric `miter` forests (`depth <= 10`) for branch-free
    SIMD-friendly evaluation of axis, categorical, CTR, and oblique splits.
- **PEP 561 `py.typed` marker** shipped in `python/lignum/`.

### Changed

- **`.bin` format 0.10.** Adds an optional 64-byte extension header storing oblique splits, Q16
  quantizer parameters and quantile knot tables, native CTR hash tables, and `ONode` binned data.
  Format `0.8` and `0.9` `.bin` files continue to load unchanged; files written by `0.5.0` using
  those extensions require `0.5.0+`.
- **Faster inference and DataFrame handling:** O3 inference hot-path tuning and pandas DataFrame
  block-extraction optimizations (zero regression verified across x86-64 and ARM64).
- **Modularized CatBoost implementation** into focused `catboost.cpp`, `catboost_io.cpp`, and
  `catboost_parsers.cpp` translation units.

### Fixed & Security

- **Hardened parsers, validators, and thread safety:** resolved security, overflow, bounds-checking,
  and thread-safety issues uncovered during codebase audits (including strict validation of
  power-of-2 CTR tables, non-empty slot invariants, `|w| <= 16384` oblique weights, quantizer
  counts, and `tree_kinds` presence).
- **Windows MSVC fixes:** fixed UBJSON big-endian numeric decoding on MSVC and resolved a
  concurrent `compile()` cache file race on Windows; restored compiled deep-tree codegen.

## [0.4.3] — 2026-11-14

### Security

- **Two more crafted files found by the nightly fuzzers.** An XGBoost model with a huge `num_class`
  allocated gigabytes before anything else was checked (666,666,666 classes: 2.7 GB); classes are now
  limited to 65,535, as for LightGBM. A CatBoost `.bin` file whose trees' leaves did not follow each
  other passed the checks but made prediction read past the leaves; the leaves must now be laid out as
  lignum writes them.

## [0.4.2] — 2026-11-10

### Security

- **Damaged `.bin` files could make prediction read outside the file.** An element count in the
  header with high bits set (e.g. the number of leaves plus 2^61) wrapped around when multiplied by
  the element size, so every size check passed and every stored index looked in range. Every count
  is now checked against the file size before it is used, also in the binned sections and for the
  categorical tables' offsets.
- **Crafted XGBoost JSON / UBJSON files could crash or exhaust memory.** A tree deeper than about
  20,000 levels overflowed the stack, and a node shared by two parents was unfolded into every
  path (29 nodes, 2 KB of JSON: 2^28 leaves). Trees are now limited to 1024 levels, like the
  LightGBM parsers, and a node may have only one parent.
- **Large categories in a small file allocated gigabytes.** A LightGBM split on category
  4294967295 allocated a 512 MB bitset, and every further split as much again. Categories that no
  input can match (LightGBM: from 2^31 on; XGBoost: outside [0, 2^24) or negative) are dropped,
  which changes no prediction, and the category sets of a model may take at most about 256 MB.
- **The fallback cache of compiled libraries was shared.** Without `HOME` (and without
  `LIGNUM_CACHE_DIR`), `compile()` cached libraries in the temporary folder, where another user of
  the machine could place a library under the expected name. The fallback is now a folder per user,
  `lignum-cache-<uid>`, used only when it is owned by this user and nobody else can write to it.
- **Further memory errors on crafted files, found by the new fuzzers.** An XGBoost multi-class
  model with a single `base_score` read freed memory; a `.bin` file with a node shared by two parents
  made `predict` hang (every node now has one parent, and unknown header flags are rejected); a UBJSON
  object key was read after the output buffer moved; a `.cbm` file with empty parameters passed a
  null pointer to `memcpy`. All are rejected or handled, with regression tests.

### Added

- **More objectives, bit-exact:** LightGBM models trained with `reg_sqrt=True` (`regression`,
  `regression_l1`, `fair`, `quantile`, `mape`: predict squares the score back, `transform`
  `"signed_square"`), XGBoost `binary:hinge` (`"hinge"`: 0 or 1), and CatBoost's `Focal`,
  `MultiLogloss` and `MultiCrossEntropy` (sigmoid per output, as `predict_proba`).
  `tests/python/test_objectives.py` trains every objective lignum accepts and compares.

### Changed

- **Unknown objectives are rejected at load time.** Before, an objective lignum did not know got
  no output transform, so `predict` silently differed from the library's (`reg_sqrt`,
  `binary:hinge`, `RMSEWithUncertainty`, `MultiLogloss`, `Focal` did). Every objective in the
  documentation of LightGBM 4, XGBoost 3 and CatBoost is now known and tested, except CatBoost's
  `RMSEWithUncertainty`, `QueryCrossEntropy` (GPU only) and CatBoost models trained with a Python
  objective, which are rejected with a message. LightGBM and XGBoost
  models trained with a Python objective predict raw scores, as before and as the libraries do.
- **`.bin` format 0.9.** It adds the categories of training; files of format 0.8 (lignum 0.4.0,
  0.4.1) still load. Files written by 0.4.2 cannot be read by lignum 0.4.1 or older.

### Fixed

- **pandas `category` columns get the codes of training.** LightGBM (`pandas_categorical`) and
  XGBoost 3 (`cats`) store the categories of training, and their `predict(df)` maps a DataFrame's
  categories onto them. lignum used the codes as they came, so a frame whose categories were in
  another order or a subset (e.g. made from the current batch with `astype("category")`) predicted
  differently without an error (80% of the rows in a test), string categories failed to convert,
  and integer categories gave their values instead of codes. lignum now reads the categories and
  maps pandas `category` columns and Arrow dictionary columns (pyarrow, polars) the way the library
  does, bit for bit: a category not in training is missing (LightGBM) or a `ValueError` (XGBoost),
  and other `category` columns than in training are a `ValueError`, as in the libraries. One lookup
  per category and an array read per row; the table is cached per categories object.
- **CatBoost models with more than 65,535 float and one-hot features read the wrong column.** Their
  index was cut to 16 bits, so a split on feature 65,541 used feature 5. Such models are now
  rejected; up to 65,535 load as before (and their `.bin` files load too).
- **XGBoost categories of 2^32 and more were wrapped** to small categories by a 32-bit cast (2^32 + 2
  became category 2). They can never be matched and are dropped.
- **A model without splits crashed Arrow prediction with `binned=False` on x86-64** (an integer
  division by zero).
- **A LightGBM `dump_model()` JSON with a feature named `learner` was read as XGBoost** and failed.
  JSON files are recognised by their first key. Malformed LightGBM and XGBoost JSON files now give
  errors that name the library and the file, instead of only simdjson's error code; a category that
  is not an integer is an error instead of an exception from `std::stoul`.

## [0.4.1] — 2026-10-30

### Changed

- **New benchmarks.** `benchmarks/suite.py` replaces the earlier comparisons: the same models on every
  machine (500 rounds; LightGBM `num_leaves=63`, XGBoost `lossguide` with `max_leaves=63`, CatBoost
  depth 6), seven data sets, batches of 1 to 1,000,000 rows on one thread and all threads, p50 / p99 /
  p99.9 latencies, preparation (compile) times and a bit-exactness check, against LightGBM, XGBoost,
  CatBoost, lleaves and TL2cgen, from numpy and from Arrow. Single rows now differ on every call:
  the earlier latencies predicted the same row again and again, which the branch predictor learns,
  so they were too optimistic for every engine. With that, the new models and another server, one
  California row on x86 went from 2.9 to 11 µs for lignum and from 7.8 to 24.6 µs for lleaves. The benchmarks page, the README and the home page show only the new
  results (Apple M4 and a Hetzner CCX33 with AMD EPYC-Milan); the old reports are removed.

### Fixed

- **`compile()` on macOS compiles in parallel again.** The generated files were compiled from
  several threads through `system()`, which macOS serialises with a global lock, so they ran one
  after another. The compiler is now started with `posix_spawn` on Linux and macOS. Apple M4,
  500 rounds with 63 leaves: California 8.4 -> 2.1 s, Diabetes 7.0 -> 1.7 s; Covertype
  (3,500 trees) 63 -> 13 s. Linux (glibc) already ran them in parallel; Windows is unchanged.

## [0.4.0] — 2026-10-27

### Changed

- **Breaking: column names are checked.** When a model was trained on named columns and the input
  has column names (pandas DataFrame, pyarrow, polars or other Arrow data), `predict` checks that
  the columns start with the model's `feature_names`, in the same order, and raises `ValueError`
  otherwise. Before, a reordered or missing column silently gave other predictions. numpy arrays,
  frames without column names, models without names and the C API are unchanged (by position).
  `predict(..., validate_features=False)`, `load(..., validate_features=False)` or
  `model.validate_features = False` turn the check off; it costs 0-5 µs per call (Apple M4).
- **Breaking: `.bin` format 0.8.** It adds the feature names, the library the model was trained
  with, its objective and the lignum version that wrote the file. Files written by lignum 0.3 are rejected: save
  them again from the original model.

- **Compiled-library files** (`Model.compile()`): without `library=`, libraries go to a per-user
  cache (`~/.cache/lignum`, `~/Library/Caches/lignum`, `%LOCALAPPDATA%\lignum\Cache`, or
  `LIGNUM_CACHE_DIR`) instead of `lignum_compiled` in the temp directory, and the code is built in a
  temporary folder that is always removed: no `.c`, `.o` or log files are left behind (a failed
  build keeps only its log, named in the error together with the compiler's last lines).
  `library=` writes the library exactly there, always compiling it and bypassing the cache.
- **Breaking:** `compile()` has no `work_dir` any more (set `LIGNUM_CACHE_DIR` to move the cache),
  and its options after `flags` are keyword-only. In the C API the fourth argument of
  `LignumModelCompile` is now the cache folder (`NULL`: the per-user cache).

### Added

- Model inspection: `Model.n_trees`, `Model.source` (`"lightgbm"`, `"xgboost"` or `"catboost"`),
  `Model.objective` (the library's name, e.g. `"binary"`, `"multi:softprob"`, `"Logloss"`) and
  `Model.info()`, a dict that adds the output transform, the number of leaves, the kernel in use,
  the compiled library and, for `.bin` files, the lignum version that wrote them. `repr(model)`
  shows the source, objective, trees and features. C API: `LignumModelNumTrees`.
- `Model.feature_names`: the names of the training columns (LightGBM, XGBoost and CatBoost files,
  kept in `.bin`), or `None` for models trained on a matrix.
- `lignum.cache_dir()`, `lignum.clear_cache()` and `Model.compiled_library` (the path of the
  library in use).
- `compile(library=folder)` writes `lignum_<model fingerprint>_<platform>.so` (`.dll` on Windows)
  into the folder, and `load(..., compiled=folder)` picks the file for the model and platform, so one
  folder can hold the libraries of several models and platforms.

### Fixed

- Processes compiling the same model at once no longer write the same files: each builds in its own
  folder and the library is moved into place with an atomic rename.
- The cache key includes the CPU architecture: x86-64 (e.g. under Rosetta) and arm64 processes no
  longer load each other's libraries. The key is also stable across compilers (FNV-1a instead of
  `std::hash`), and a cached library that fails to load is rebuilt.
- Errors when loading a library built for another platform name the platform that is needed.
- XGBoost models that were predicted wrongly without an error are now rejected: linear boosters
  (`booster="gblinear"`, which loaded as an empty forest predicting `base_score`) and DART models
  that dropped trees (`rate_drop > 0`: XGBoost weights each tree, lignum ignored the weights). DART
  files from XGBoost before 3.4 (trees nested under `gbtree`) used to load as an empty forest too;
  they now predict correctly when no tree was dropped. LightGBM DART models were and are exact.

The old `lignum_compiled` folder in the temp directory is no longer used and can be deleted.

## [0.3.1] — 2026-10-27

### Fixed

- **License notices**: `NOTICE` now carries the notices of the third-party code lignum derives
  from, as their licenses require for source and binary copies: CityHash (Copyright (c) 2011
  Google, Inc., MIT License; CatBoost's category hash) and fmath by herumi (BSD 3-Clause; the
  `exp` CatBoost uses on x86). The 0.3.0 wheels lacked them. No change to predictions or the API.
- Two GCC warnings (`-Wall -Wextra`): an unchecked simdjson result for an optional field of CatBoost
  JSON models, and an unused variable on ARM.
- The CatBoost benchmark no longer asks CatBoost to read polars 2.x Categorical columns, which it
  does not support (on Windows CatBoost could crash on them); lignum was not affected.

## [0.3.0] — 2026-10-27

### Added

- **CatBoost models**, bit-identical to CatBoost: symmetric trees of any depth up to 16, float
  features (NaN as `Min` / `Max`), categorical features as one-hot or CTRs (`Borders`, `Buckets`,
  `Counter`, `BinarizedTargetMeanValue`) including combinations of categories with each other and
  with float features; binary, regression, `Poisson`, `Tweedie`, `MultiClass` and
  `MultiClassOneVsAll`. Reads `.cbm` (without the flatbuffers library) and JSON.
- Categorical input as strings or integers from pandas (object, string and category columns),
  numpy object arrays, lists, pyarrow and polars (string and dictionary columns). Large DataFrames
  go through pyarrow when it is installed.
- `lignum.catboost_hash(value)`, `lignum::catboost_hash` in C++ and `LignumCatBoostHash` in the
  C API, for callers that pass category hashes in a float64 matrix.
- The CatBoost kernel is built twice on x86-64 (generic and AVX2) and picks the AVX2 build by cpuid
  at run time; `LIGNUM_ISA=generic` forces the generic one. Linux, macOS and Windows (MSVC).
- Speed, against CatBoost 1.2.10's C API on one thread (500 trees of depth 6): 1.9-2.2x faster on
  models with categories, 1.1-2.4x on numeric models on x86-64 (AMD EPYC 9V45), 2.2-3.6x on ARM
  (Neoverse-N2) and 2.3-2.8x on an Apple M4; one row 7-14x faster with categories. Details on the
  [benchmarks page](https://misterekkk.github.io/lignum/benchmarks/).
- Security policy (`SECURITY.md`), contributing guide, citation file and this changelog.

### Changed

- **License: Apache License 2.0** (was MIT). Releases up to 0.2.0 remain available under MIT.
- The `.bin` format is now version 0.7 (CatBoost models). `.bin` files written by 0.2.0 are
  rejected with a clear error: export them again from the original model.
- A 1-D array or flat list is one row for every model.

### Fixed

- `predict` accepts read-only arrays (pandas 3.1 returns them from `np.asarray(DataFrame)`).

## [0.2.0] — 2026-10-23

First release on PyPI (`pip install pylignum`, `import lignum`).

### Added

- Bit-exact LightGBM and XGBoost semantics: thresholds, NaN and zero-as-missing, categorical
  splits, multiclass models and XGBoost's float32 arithmetic, checked against the real libraries
  in every test.
- Two engines: a binned interpreter for any batch size, and a compiled mode (`model.compile()`)
  that turns the trees into native code with the system C compiler in a few seconds. A compiled
  library ships next to the model and loads in about 2 ms without a compiler;
  `model.autotune(X)` picks the interpreter or the compiled code per batch size.
- Formats: LightGBM `model.txt` and JSON, XGBoost JSON and UBJSON, detected from the file content.
  `model.save("model.bin")` writes a binary file that loads by memory mapping in under a
  millisecond.
- Arrow input without copies: pyarrow tables and batches, polars data frames and any object with
  the Arrow PyCapsule interface; dictionary columns are categories.
- C API for other languages, with Arrow input and the compiled mode.
- Wheels for Linux x86_64 and aarch64 (manylinux_2_28), macOS 15+ (arm64, x86_64) and Windows x64;
  Python 3.10, 3.11 and abi3 for 3.12+.

### Not supported

- LightGBM linear trees and random forests, XGBoost multi-target / vector-leaf models: rejected at
  load time.

## [0.1.0] — 2026-06-10

Initial release of the package (GitHub only).

[Unreleased]: https://github.com/misterekkk/lignum/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/misterekkk/lignum/compare/v0.4.3...v0.5.0
[0.4.3]: https://github.com/misterekkk/lignum/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/misterekkk/lignum/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/misterekkk/lignum/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/misterekkk/lignum/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/misterekkk/lignum/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/misterekkk/lignum/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/misterekkk/lignum/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/misterekkk/lignum/releases/tag/v0.1.0
