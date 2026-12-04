#pragma once

#include <lignum/model.hpp>
#include "binned.hpp"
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

            // Oblivious trees (build_model): every tree's level splits as `levels` (split nodes, no
            // children) and its leaf values. The model gets the leaves (in tree order, a tree's leaves
            // in index order), the splits' side data (category sets, oblique splits) and per tree its
            // kind, but no KNodes; `out` receives the level splits in KNode slot form for
            // build_oblivious_binned. A tree's `release`, when set, is emptied once copied.
            struct ObliviousTree {
                std::vector<std::unique_ptr<TempBinNode>> levels;
                const std::vector<double>* leaves = nullptr;
                std::vector<double>* release = nullptr;
            };
            static Model build_oblivious(std::vector<ObliviousTree>& trees, ModelInfo& info, uint8_t source,
                                         uint32_t min_features, ObliviousTrees& out);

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
            static Model finish(const std::shared_ptr<VectorData>& data, ModelInfo& info, const BuildStats& stats,
                                uint8_t source, uint32_t min_features);

            static int32_t process_leaf(TempBinNode* node, VectorData& data);
            static void fill_slot(KNode& kn, int slot, const TempBinNode* split, VectorData& data, BuildStats& stats);
            static void fill_categorical(KNode& kn, int slot, const TempBinNode* split, VectorData& data);
            static void fill_oblique(KNode& kn, int slot, const TempBinNode* split, VectorData& data, BuildStats& stats);
            static void fill_ctr(KNode& kn, int slot, const TempBinNode* split, BuildStats& stats);
            static int32_t build_knode(TempBinNode* node, VectorData& data, BuildStats& stats);
    };

} // namespace lignum
