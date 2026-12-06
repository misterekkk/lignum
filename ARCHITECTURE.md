# Architecture

## Pipeline

```
model file ──parser──▶ TempBinNode forest (IR) ──Builder──▶ Model ──predict──▶ scores
                       src/ir.hpp                 src/builder.cpp   src/model.cpp
                                                      │
                                        Model::save ──┼──▶ .bin ──mmap──▶ Model (zero-copy)
                                                      │                   src/io.cpp
                                     compile_forest ──┴──▶ C ──cc──▶ shared library (src/compiled.cpp)
```

- **Parsers** (`src/parsers/`) read LightGBM `model.txt` (`lightgbm_text.cpp`) and `dump_model()`
  JSON, XGBoost JSON and UBJSON (`ubjson.cpp` rewrites it as JSON) into a library-neutral binary
  tree. `src/load.cpp` recognises the format from the file's first bytes. All library-specific
  semantics are resolved here (see "Split semantics").
- **Builder** packs two tree levels into one 64-byte `KNode` and stores leaves in a separate array.
- **Model** is a view: raw pointers to nodes/offsets/leaves plus a `shared_ptr<Data>` owning the
  memory, which is either `VectorData` (built from a model file) or `MmapData` (binary file).

## KNode

```
struct alignas(64) KNode {          // one cache line = two levels of a binary tree
    double   thresholds[4];         // slot 0: root split, slot 1: left child, slot 2: right child, [3] unused
    int32_t  children[4];           // four grandchildren; negative = leaf index (-k-1)
    uint16_t features[4];
    uint8_t  dirs[4];               // bit0: missing goes right, bit1: zero is missing (LightGBM)
    uint8_t  kinds[4];              // slot_kind: Numeric, CatMask, CatRange, CatBitset
};
```

If a child of the root is a leaf, both of its grandchild pointers reference that leaf and the slot's
comparison is ignored.

A categorical slot keeps its category set in the 64 bits of `thresholds[slot]`: a mask when every
category is below 64, `[first, last - first]` when the set is contiguous, otherwise
`[offset, words]` into `Model::cat_bitsets` (word 0 is always zero, so branch-free lookups of
non-bitset slots read a valid address).

## miter models and in-memory building (include/lignum/build.hpp, src/build.cpp)

`build_model(const ir::Forest&)` builds a model without a file: flat trees (children after their
parent, checked), lignum's split semantics, validated like a `.bin` file (`validate_model`). The
miter training library uses it directly (supports binary, regression, and multiclass):

- axis splits on miter's 16-bit codes (`u >= t`) arrive as plain numeric thresholds `x >= x_t`, so
  they use the regular numeric path;
- categorical splits arrive as category sets on miter's codes (`LightGBM` semantics);
- **oblique splits** (`slot_kind::Oblique`): the slot's 64 bits index `Model::oblique_splits`
  (`ObliqueSplit`: `k = 2` or `3` columns, `int16` weights `|w| <= 2^14`, `int32` threshold). Each
  input is quantized with `FeatureQuantizer` (affine Q16 or piecewise-linear `quantizer_knots`),
  `P = sum w_q * (code_q - 32768)` in int32, right iff any input is NaN ? default : `P >= thr`.
- **native CTR splits** (`slot_kind::Ctr`): `features[slot]` indexes `Model::ctr_tables`
  (open-addressed hash tables keyed by `combine_cat_hash` of 1-3 categorical hash columns passed as
  doubles, missing/invalid hash mapped to `0x9e3779b9`), right iff `float(val) >= float(thr)`.
- **Binned / ONodes / Symmetric miter**: trees with oblique splits pack into 64-byte `ONode`s (two
  levels, three uniform 16-bit-code slots). If every tree in a `model_source::Miter` forest is
  level-wise symmetric (`depth <= 10`, `max_depth >= 2`), `detect_symmetric_forest` packs them into
  a `SymForest` evaluated branch-free level-by-level (including oblique, axis, categorical, and CTR
  splits, plus multiclass). All paths have matching compiled C codegen (`src/compiled.cpp`).
  The `SymForest` reads its leaves from `Model::leaf_values` in place when every tree's leaves are
  contiguous in index order (they are for miter's trees), and keeps its own copy only otherwise.
- **Oblivious trees** (`ir::Tree::levels` / `ir::Tree::leaves`, `nodes` empty): one split per level
  and `2^depth * width` leaf values, leaf index MSB-first (going right at level `d` sets bit
  `depth - 1 - d`). When every tree of a binned `model_source::Miter` forest comes in this form with
  `2 <= max depth <= 10`, `Builder::build_oblivious` and `build_oblivious_binned` build the
  `SymForest` (and the decision tables) straight from the levels: no complete trees, KNodes, BNodes
  or ONodes are ever made, so the build peak and the model are a fraction of the full form's
  (`Model::symmetric_only`). Such a model is evaluated only by the symmetric binned kernel (also for
  few rows); it cannot be saved (`.bin` needs KNodes) or compiled, both throw `std::logic_error`.
  Every other case (mixed forms, `binned = false`, depth above 10, code limits of the decision
  tables) expands the oblivious trees into complete trees first, so predictions never depend on
  the form. `build_model(ir::Forest&&)` frees each tree's IR leaves once they are copied.
- **Absent categories** (experimental; miter's `MITER_EXP_CATROUTE`, src/fractional.*): a
  categorical split may carry `ir::Node::absent`, the codes it never saw in training, and
  `absent_left` in [0, 1]. A row with such a code goes down both children and gets
  `w * value(left) + (1 - w) * value(right)` (w = `absent_left`), by exactly this recursion, the
  terms rounded one by one (miter's evaluator runs the same one, so both agree bit for bit).
  `build_model` keeps the routes in `Model::fractional` (a plain copy of the trees, plus the absent
  codes per column); every kernel (interpreter, binned, symmetric, compiled, columns,
  `predict_raw_from`) first predicts all rows as before, then the rows holding an absent code at
  some split are walked again with the recursion, then the transform runs. Rows without one are
  bit for bit unchanged. Only miter forests with an Identity, Sigmoid, Softmax, Exp or Log1pExp
  transform take routes (`std::invalid_argument` otherwise). The binary format has no routes yet:
  `save` throws `std::logic_error` for such a model.
- **Inputs of miter models with categorical features**: the kernels read miter's encoding: a
  categorical column holds the category's code in training (0..K-1, OTHER = K, MISSING = K + 1), and
  with CTR tables one more column per categorical feature, after the inputs and in feature order,
  holds its 32-bit hash (low 32 bits of CityHash64 of miter's text form, `lignum.catboost_hash` of
  the text; missing `0x9e3779b9`). `ir::Forest::categories` (miter's lists, saved as the 0.9
  categories of training, `by_position` and `unseen_is_missing` false) lets the Python package
  build that matrix from any input (`Model._miter_matrix`), and `predict_arrow` builds the code and
  hash columns of a record batch in C++ (`miter_encode`, src/arrow.cpp; text as miter's: integers in
  decimal, integral floats without ".0", True / False, inf / -inf; other floats rejected). The C++
  matrix API takes the encoded matrix.

## Kernel (src/model.cpp)

- `Kernel<Acc, ZeroMissing>` predicts a block of rows: trees in tiles of `T_BLOCK` so a tile of
  trees stays in cache while the block walks it. Strategies only decide how blocks are scheduled:
  - `Serial`: blocks of `N_BLOCK` on the calling thread, no OpenMP region.
  - `Rows`: OpenMP over blocks sized `n_samples / (2 * threads)`, rounded to 4, capped at `N_BLOCK`.
  - `Auto`: `Serial` below 8 rows or with one thread, `Rows` otherwise (thresholds from
    `benchmarks/batch_sweep.py`).
- Four rows are interleaved to hide memory latency; leftover rows (fewer than four, e.g. a single
  row) interleave four trees instead. Leaves are still added in tree order.
- Per KNode the three comparisons are evaluated speculatively and the child is selected with
  `children[(r << 1) | (r ? c : l)]`, which removes the dependency between the two levels.
- Template parameters: accumulator type (`double` for LightGBM, `float` for XGBoost) and `Mixed`
  (the model has trees that are not plain numeric). With `Mixed`, the traversal is specialised per
  tree from `tree_kinds[]` (bits `ZeroMissing`, `Categorical`); otherwise there is no per-tree branch.
- In categorical trees each slot branches on its kind (structural, predictable) and the categorical
  test itself is branch-free (`cat_dir`), because NaN/range/category branches depend on the data.
- Two step variants: branch-free (all three comparisons, default for numeric trees in 4-row walks) and
  branchy (branch on the root comparison, evaluate only the taken child). Branchy is used for leftover
  rows (fewer than four, e.g. one row) everywhere and for 4-row walks of categorical trees except on
  Apple (`LIGNUM_BRANCHY_TAIL`, `LIGNUM_BRANCHY_CAT`); choices measured on x86-64, aarch64 and M4. The traversal (`step`, `walk4`, `walk1`) is force-inlined and works
  on local copies of the model pointers; going through `Model&` members cost ~7-13%.
- Leaves are added to a running sum loaded from `out_preds[i]`, in model order, so floating point
  results are identical to the source library.
- Multiclass (`Multi` template parameter): row i's K outputs live in `out[i*K .. i*K+K)`; each tree
  adds either a scalar leaf to `out[i*K + tree_outputs[t]]` or (for vector trees with
  `tree_outputs[t] == tree_output::All`) K consecutive values from `leaf_values` to all K outputs,
  still in model order. Softmax runs per row after the
  last tile. XGBoost `multi:softmax` (argmax) is computed from raw margins in a temporary buffer,
  because narrowing K columns to one in place would race between threads.

## Binned kernel (src/binned.*, default)

Built from the KNode form at load time (or mapped from the binary file):

- Every used feature becomes a *dense feature* with a 16-bit code per row, computed once per row
  block before the tree walk:
  - numeric: `bin(x)` = number of the feature's split thresholds `t` with `t <= x` (branch-free
    binary search over sorted unique thresholds), so `x >= t_k` ⇔ `bin(x) >= k + 1` exactly;
  - categorical: the integer category under LightGBM or XGBoost rules; NaN and invalid values get
    codes that are never in a set;
  - NaN: `0xFFFF`.
- `BNode` (64 bytes) holds **three** tree levels: 7 slots (16-bit threshold or decision-bit index,
  16-bit dense feature) and 8 subtrees. The walk compares only along the path (3 dependent integer
  comparisons per node); evaluating all 7 speculatively was 2x slower.
- NaN without a branch: `0xFFFF` is above every threshold (goes right); slots whose NaN goes left
  add 1 to the code, which wraps `0xFFFF` to 0.
- Categorical splits are decided before the walk: per categorical feature a table maps each
  category to the decision bits of all of that feature's slots in the model; each row copies one
  table row per feature into its decision buffer, and a categorical slot reads one bit from L1.
- LightGBM zero-as-missing: both edges of the zero band are added as cuts, so the band is one bin;
  flagged slots override the comparison for that bin (branch-free).
- Rows outside the 4-row groups (including a single row) walk four trees at once.
- Results are identical to the KNode kernel, which remains for `load(..., binned=False)` and models
  the binned form cannot represent; every Python test runs with both kernels
  (`tests/python/conftest.py`).

## Split semantics

Every split is normalised to: **go right ⇔ `isnan(x) ? default_right : x >= threshold`**.

| Library | Native rule | Translation in the parser |
|---|---|---|
| LightGBM | right iff `z(x) > t`, where dense input with `\|x\| ≤ 1e-35f` becomes 0 | `threshold = nextafter(t, +inf)`; for `t` in the zero band the threshold moves to the band edge |
| LightGBM `missing_type=NaN` | NaN → `default_left` | direct |
| LightGBM `missing_type=None` | NaN → 0.0, compared normally | `default_right = (0 >= threshold)` |
| LightGBM `missing_type=Zero` | NaN → 0.0, and 0 is missing → `default_left` | direct; nodes where this differs from the natural direction of 0 get `ZeroIsMissing` |
| XGBoost | left iff `float(x) < t` (t is float32), NaN → `default_left` | threshold = smallest double that rounds to ≥ `t` in float32 |
| LightGBM categorical (`==`) | NaN → right; x ≤ -1 → right; else `int(x)` in set → left | categorical slot (see KNode) |
| XGBoost categorical (`split_type` 1) | NaN → `default_left`; `c = int(float32(x))`; c < 0 or c ≥ 2^24 → left; c in `categories` → right | categorical slot with `dir_bits::XGBoostCategory` |

XGBoost also accumulates and transforms in float32, and converts `base_score` to margin space with
float32 `log`/logit (`binary:logitraw` uses `base_score` as is; multiclass models store a vector of
per-class base scores already in margin space). XGBoost's softmax takes the max and `expf` in float,
sums in double and divides by `float(sum)`; LightGBM's softmax is all double.

Verified bit-exact by `tests/python/test_parity.py` on inputs with NaNs, zeros, values in the zero
band and values placed exactly on every split threshold.

## Binary format (version 0.10; 0.8 and 0.9 are read too)

64-byte header (`magic "LIGNUM"`, version, transform, flags {float32, special trees}, sigmoid,
n_features, n_outputs, n_cat_words, section sizes), then a 64-byte `InfoHeader` (the lignum version
that wrote the file, taken by CMake from `python/lignum/__init__.py`; the source library; the size of
the feature names, which follow as length-prefixed UTF-8 strings, of the objective's name, which
follows them, and (0.9) of the categories of training, which follow it; 0.8 had padding there, so
it reads as no categories), then 64-byte aligned sections: nodes, tree offsets,
leaves, tree kinds, base scores, tree outputs (multiclass only), categorical bitsets, the format
0.10 `ExtensionHeader` (per-tree leaf width: `n_outputs` for `tree_output::All` vector trees and 1 otherwise, oblique splits, quantizers,
optional quantile knots, and optional native CTR hash tables) and, when the `Binned` flag is set, a
`BinnedFileHeader` followed by the binned kernel's sections (nodes, roots, tree kinds, dense
features, cuts, zero bins, categorical decision tables, and in 0.10 Q16 columns + ONodes).
Feature names are only checked against named inputs (`check_feature_names`: pandas in Python,
Arrow schemas in `predict_arrow`); the kernels read columns by position.
Loading validates the version and the file size, maps the file read-only and then checks every
stored index (`src/validate.cpp`): children must point strictly forward (so a walk always ends),
every node must have one parent (the binned packer and the code generator recurse per reference, so
shared nodes would be expanded once per path), and leaves, features, categorical bitsets and
decision tables must be in range. Element counts are checked against the file size before they are
multiplied. This takes 0.15-0.64 ms for the benchmark models. `tests/cpp/test_fuzz.cpp` corrupts
files at random and runs under ASan/UBSan in CI, and `tests/fuzz/` holds libFuzzer targets for
every format (`.github/workflows/fuzz.yml`). Older versions are rejected; re-export from JSON.

## Compiled mode (src/compiled.*)

`compile_forest` generates C from the `BinnedForest`: `lignum_bin` (numeric binning specialised per
feature: constant cut tables, unrolled binary search, linear count for <= 8 cuts) and one
`lignum_block_<b>` per block of 16 trees. A block walks a chunk of rows (~2 MB of codes, decision bits
and sums, `LIGNUM_COMPILED_CHUNK_KB`) before the next block runs, adding leaves (from a per-block
table) in model order. The `LIGNUM_COMPILED_LOCALS` most used features of a block are read once per
row into locals (int16 codes: NaN = -1, so the NaN-left comparison needs no wrap), kept in registers
by an empty asm; leaf pairs become selects. Categorical decision bits, threads and transforms stay in
the kernel (`BinnedKernel` receives the compiled forest; `Model::compiled_min_rows` sends small
batches to the interpreter). Sources are compiled in parallel (gcc/clang, or one `cl /LD /MP`
command) in a private temp folder that is always removed, linked, and moved into place by a copy
under a unique name plus an atomic rename (concurrent compiles never see a half-written file; on
Windows a library another process loaded first is reused). Without an explicit `library`, it goes to
the per-user cache (`default_cache_dir()`) under an FNV-1a key of the sources, compiler, flags, ABI
and platform (OS + architecture, so Rosetta x86 and arm64 never share a file); a cached file that
fails to load is rebuilt. It is loaded with dlopen / LoadLibrary. The library exports
`lignum_abi` and `lignum_fingerprint` (FNV-1a of trees, cuts, leaves, outputs, precision), checked by
`load_compiled`.

## CatBoost (src/catboost.*)

CatBoost models do not go through the KNode IR. The JSON and `.cbm` readers fill a neutral `Spec`.
`build_model` turns it into an `ObliviousForest` (held by `Model::oblivious`), and `Model::predict`
sends such models to their own kernel.

- **`.cbm`**: `"CBM1"`, a size (`ui32`, or `0xffffffff` + `ui64`), the `TModelCore` FlatBuffer,
  then the CTR tables. The tables are a count, then a size and a `TCtrValueTable` FlatBuffer each:
  packed 12-byte `TBucket {ui64 hash; ui32 index}` plus a blob of int counts, or `{float sum; int
  count}` for mean CTRs. A small bounds-checked reader (`Flat`, `FlatTable`) replaces the
  flatbuffers library.
- **`.bin`**: the `Oblivious` flag marks CatBoost models. The header and `InfoHeader`, the bias,
  then the forest as 64-byte aligned arrays, each with an 8-byte count. Loading copies them and
  checks every index (`validate`).
- **Rows**: fewer than 4 rows take `predict_row` (scalar, no per-split loop over rows; one row is
  2.8 µs instead of 6.4 for 500 trees). Larger batches use the block kernel below.

- **Input**: float features as usual. A categorical column holds the category's CatBoost hash as a
  double: `CityHash64(utf8) & 0xffffffff`, using the CityHash release in CatBoost's
  `util/digest/city.cpp` (later releases differ above 64 bytes). Integer categories are hashed as
  decimal text. The Python layer hashes strings and integers in C++. `predict_arrow` hashes
  `string` / `large_string` / `string_view` and integer columns in place, and dictionaries once
  per batch (nulls are rejected, as CatBoost does).
- **Phase 1, per block of up to 128 rows**: every *source* gets a 16-bit bucket per row, stored
  column-major:
  - float feature: the number of borders below the float32 value; NaN gets 0, or every border with
    `AsTrue` (`nan_mode=Max`);
  - one-hot feature: 1 + index of the matching value;
  - CTR: hash the combination with CatBoost's `CalcHash`: categories (sign-extended int32), then
    binarised floats, then one-hot equalities. Look it up in the projection's tables (open
    addressing). The bucket of every table entry was computed at load time with CatBoost's float
    formula `((count + prior) / (total + prior_denom) + shift) * scale`; combinations missing from
    the table get the bucket of the empty statistics.
- **Phase 2, per tree**: a symmetric tree is one node. The leaf index is
  `Σ (bucket[src_d] >= t_d) << d` (`==` for one-hot) over the block, branch-free and vectorisable.
  Leaves are added in model order in double, then `scale * sum + bias`.
- **Outputs**: the sigmoid is the shared one. `exp` (Poisson, Tweedie) is CatBoost's
  `FastExpWithInfInplace`, which differs by platform:
  - x86: herumi's `fmath::expd_v`, a table-based approximation (`catboost_exp`, a scalar copy of the
    SSE2/AVX2 loops), which differs from `std::exp` in the last bit on about a third of the values.
    Its table is `pow(2, i/2048)` from the platform's libm, as in CatBoost: macOS x86_64's `pow` is
    off by 1 ulp at two entries. Windows uses correctly rounded constants, which match CatBoost's
    Windows build;
  - other platforms: `std::exp`.
  The softmax (`MultiClass`) subtracts the maximum, applies the same exp and divides by the sum. On
  x86, elements in full SIMD groups (4 with AVX2, 2 with SSE2, detected like CatBoost) clamp the
  argument; the rest use fmath's scalar `expd`, which returns exactly 0 below -708.4.
- **Verification**: bit-exact against CatBoost on binary and regression models (`tests/python/test_catboost.py`).
  Covered: CTR complexity 1-4, every CPU CTR type, NaN modes, more than 255 borders, unseen
  categories and CityHash for every length branch. CatBoost's own JSON loader is lossy, so the
  reference is the trained / `.cbm` model.

## Categories of training (src/categories.*)

LightGBM (`pandas_categorical`) and XGBoost 3 (`cats`) store the categories of every pandas
`category` column of training, and their `predict(df)` maps a DataFrame's categories onto them.
The parsers keep them as `TrainingCategories` (LightGBM: list k for the k-th category column of the
input; XGBoost: a list per column; a category not in a list is missing for LightGBM, an error for
XGBoost). At load, one hash table per list maps a category to its position (its code in training);
per input column, a table from the column's own categories to those codes takes one lookup per
category, and every row then one array read, inside the loop that converts the column anyway:
O(M) once and O(m + n) per column and call. A table that maps every category to itself is
skipped. Arrow dictionary columns are recoded in `predict_arrow`; pandas frames in the Python
package (`Model._frame_with_training_codes`, with pandas' own equality of categories), where the
table is cached for the categories object.

## Arrow input (src/arrow.cpp, src/columns.hpp)

`predict_arrow` takes a record batch through the Arrow C Data Interface (`include/lignum/arrow.h`).
With the binned kernel, an `ArrowColumns` `ColumnSource` lets `BinnedKernel` bin each feature column
of a chunk straight from the buffers (typed conversion into a small contiguous buffer, then one
binning loop); the direct kernel gets row-major blocks converted in L1-sized tiles. Values convert
exactly like numpy's `astype(float64)`; nulls (column or batch) are NaN; dictionary columns give
their indices.

## APIs

- C++: `include/lignum/lignum.hpp` (`lignum::load`, `predict_arrow`, `predict_arrow_stream`) and
  `model.hpp` (`Model::predict`, `Strategy`).
- C: `include/lignum/c_api.h`, built as the shared `liblignum` (`LIGNUM_BUILD_C_LIBRARY`, on by
  default outside Python builds): loading, prediction (row-major and Arrow), compiled mode. Only
  `Lignum*` symbols are exported; errors are reported through return codes and a thread-local
  `LignumGetLastError()`.
- Python: `python/bindings.cpp` (nanobind, abi3 for Python >= 3.12) + `python/lignum/__init__.py`,
  published as `pylignum`.

## Known limitations

No XGBoost gblinear or DART with dropped trees, no LightGBM
linear trees or random forests (rejected at load time). CatBoost: no non-symmetric trees and no text
or embedding features (see the CatBoost guide).
