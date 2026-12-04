#pragma once

#include <lignum/model.hpp>
#include "ir.hpp"

#include <string>

namespace lignum {

    // Source formats of a model file (see load.cpp for how they are recognised).
    enum class ModelSource { LightGBMJson, LightGBMText, XGBoostJson, XGBoostUbjson };

    class Builder {
        public:
            static Model load_model(const std::string& filepath, ModelSource source);
            // Packs a parsed forest; `source` is a model_source value.
            static Model build(std::vector<std::unique_ptr<TempBinNode>>& temp_forest, ModelInfo& info,
                               uint8_t source, uint32_t min_features = 0);

        private:
            struct BuildStats {
                int32_t max_feature = -1;
                bool any_special = false;  // some tree is not tree_kind::Numeric
                uint8_t tree_kind = 0;     // tree_kind bits of the tree being built
            };

            // Final sizes of the vectors build_knode fills, so they are allocated once (no slack).
            struct Sizes {
                size_t k_nodes = 0, leaf_values = 0, oblique_splits = 0;
            };
            static void count_knode(const TempBinNode* node, Sizes& sizes);

            static int32_t process_leaf(TempBinNode* node, VectorData& data);
            static void fill_slot(KNode& kn, int slot, const TempBinNode* split, VectorData& data, BuildStats& stats);
            static void fill_categorical(KNode& kn, int slot, const TempBinNode* split, VectorData& data);
            static void fill_oblique(KNode& kn, int slot, const TempBinNode* split, VectorData& data, BuildStats& stats);
            static void fill_ctr(KNode& kn, int slot, const TempBinNode* split, BuildStats& stats);
            static int32_t build_knode(TempBinNode* node, VectorData& data, BuildStats& stats);
    };

} // namespace lignum
