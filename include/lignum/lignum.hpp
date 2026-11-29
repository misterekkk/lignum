#pragma once

#include <lignum/arrow.h>
#include <lignum/columns.hpp>
#include <lignum/model.hpp>

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace lignum {

    // binned = true prepares the binned kernel (integer comparisons on per-row bin codes,
    // precomputed categorical decisions), used for every prediction when the model supports it;
    // false keeps only the direct KNode traversal. Both give identical results.
    Model load(const std::string& filepath, const std::string& format = "auto", bool binned = true);

    // CatBoost models take categorical features as category hashes: a categorical column holds
    // catboost_hash(category) as a double. Categories are strings (UTF-8); CatBoost hashes integer
    // categories as their decimal text, e.g. catboost_hash("42").
    uint32_t catboost_hash(std::string_view category);

    // Arrow input (C Data Interface, no libarrow needed). `batch` is a record batch (struct array)
    // described by `schema`; its first model.n_features columns are the features, by position.
    // Columns may be float64, float32, signed or unsigned integers, boolean or null;
    // dictionary-encoded columns give their indices (category codes, as pandas categoricals give
    // LightGBM and XGBoost). Nulls are NaN. Values become doubles exactly as numpy's
    // astype(float64) makes them, so predictions equal those for the same float64 matrix.
    // out holds batch.length x model.output_width(raw_score) values. Rows are converted in chunks,
    // never the whole batch at once. With validate_features, the schema's column names must start
    // with model.feature_names (std::invalid_argument otherwise; no check for a model without names).
    void predict_arrow(const Model& model, const ArrowSchema& schema, const ArrowArray& batch, double* out,
                       bool raw_score = false, int n_jobs = -1, Strategy strategy = Strategy::Auto,
                       bool validate_features = false);

    // Every batch of an Arrow stream, in order; outputs are concatenated (n_rows rows). The
    // stream itself is not released.
    std::vector<double> predict_arrow_stream(const Model& model, ArrowArrayStream& stream, bool raw_score = false,
                                             int n_jobs = -1, Strategy strategy = Strategy::Auto, size_t* n_rows = nullptr,
                                             bool validate_features = false);

} // namespace lignum