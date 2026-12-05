#include <lignum/build.hpp>

#include "binned.hpp"
#include "builder.hpp"
#include "categories.hpp"
#include "ir.hpp"
#include "validate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace lignum {

    namespace {

        [[noreturn]] void invalid(const std::string& what) {
            throw std::invalid_argument("build_model: " + what);
        }

        // A split node with its split fields set (no children), validated.
        std::unique_ptr<TempBinNode> split_node(const ir::Forest& f, const ir::Node& n) {
            auto out = std::make_unique<TempBinNode>();
            out->default_dir = n.default_right ? 1 : 0;
            switch (n.kind) {
                case ir::Node::Kind::Numeric:
                    if (n.feature >= f.n_features) invalid("split feature out of range");
                    if (std::isnan(n.value)) invalid("NaN threshold");
                    out->feature_id = static_cast<int32_t>(n.feature);
                    out->threshold_or_value = n.value;
                    break;
                case ir::Node::Kind::Categorical:
                    if (n.feature >= f.n_features) invalid("split feature out of range");
                    out->feature_id = static_cast<int32_t>(n.feature);
                    out->categorical = true;
                    out->categories = n.categories;
                    out->default_dir = 1;  // LightGBM semantics: NaN goes right (as in every kernel)
                    break;
                case ir::Node::Kind::Oblique: {
                    const ObliqueSplit& o = n.oblique;
                    if (o.k < 2 || o.k > 3) invalid("oblique splits have 2 or 3 inputs");
                    for (uint32_t c : o.features) {
                        if (c >= f.n_features) invalid("oblique input out of range");
                    }
                    if (o.k == 2 && (o.weights[2] != 0 || o.features[2] != o.features[0])) {
                        invalid("an oblique split with k = 2 must repeat features[0] with weight 0");
                    }
                    if (o.weights[0] == 0 && o.weights[1] == 0 && o.weights[2] == 0) {
                        invalid("oblique split must have at least one non-zero weight");
                    }
                    for (int16_t w : o.weights) {
                        if (w < -16384 || w > 16384) invalid("oblique weight outside [-2^14, 2^14]");
                    }
                    out->oblique = true;
                    out->oblique_split = o;
                    out->feature_id = static_cast<int32_t>(o.features[0]);
                    break;
                }
                case ir::Node::Kind::Ctr: {
                    if (n.feature >= f.ctr_tables.size() || n.feature > 65535u) {
                        invalid("CTR table index out of range");
                    }
                    if (!std::isfinite(n.value) || !std::isfinite(static_cast<float>(n.value))) {
                        invalid("CTR threshold is not finite");
                    }
                    out->ctr = true;
                    out->default_dir = 0;
                    out->feature_id = static_cast<int32_t>(n.feature);
                    out->threshold_or_value = static_cast<double>(static_cast<float>(n.value));
                    break;
                }
                default:
                    invalid("unknown node kind");
            }
            return out;
        }

        // A leaf: `width` values starting at `v` (a vector leaf when width > 1), validated.
        std::unique_ptr<TempBinNode> leaf_node(const double* v, size_t width) {
            auto out = std::make_unique<TempBinNode>();
            out->is_leaf = true;
            for (size_t k = 0; k < width; k++) {
                if (!std::isfinite(v[k])) invalid("leaf value is not finite");
            }
            if (width > 1) out->leaf_vector.assign(v, v + width);
            else           out->threshold_or_value = v[0];
            return out;
        }

        // Children come after their parent, so the walk below always ends and every node has
        // at most one parent (checked: a node reached twice is rejected).
        std::unique_ptr<TempBinNode> convert(const ir::Forest& f, const ir::Tree& tree, uint32_t i,
                                             int depth, std::vector<uint8_t>& seen, size_t width) {
            if (depth > 1024) invalid("tree deeper than 1024 nodes");
            if (i >= tree.nodes.size()) invalid("child index out of range");
            if (seen[i]++) invalid("node referenced more than once");
            const ir::Node& n = tree.nodes[i];
            if (n.kind == ir::Node::Kind::Leaf) {
                if (width > 1) {
                    if (n.values.size() != width) invalid("a leaf of a vector tree needs one value per output");
                    return leaf_node(n.values.data(), width);
                }
                if (!n.values.empty()) invalid("leaf values given in a tree with one output");
                return leaf_node(&n.value, 1);
            }
            if (n.left <= i || n.right <= i) invalid("children must come after their parent");
            auto out = split_node(f, n);
            out->left = convert(f, tree, n.left, depth + 1, seen, width);
            out->right = convert(f, tree, n.right, depth + 1, seen, width);
            return out;
        }

        // Deepest oblivious tree build_model expands into a complete tree.
        constexpr size_t kMaxObliviousDepth = 24;

        bool is_oblivious(const ir::Tree& tree) {
            if (tree.nodes.empty()) {
                if (tree.leaves.empty()) invalid("empty tree");
                return true;
            }
            if (!tree.levels.empty() || !tree.leaves.empty()) invalid("a tree has both nodes and oblivious levels");
            return false;
        }

        // The level splits of an oblivious tree (validated), with its leaf count checked.
        std::vector<std::unique_ptr<TempBinNode>> oblivious_levels(const ir::Forest& f, const ir::Tree& tree, size_t width) {
            if (tree.levels.size() > kMaxObliviousDepth) invalid("oblivious tree deeper than 24 levels");
            if (tree.leaves.size() != (size_t{1} << tree.levels.size()) * width) {
                invalid("an oblivious tree needs 2^depth leaves (times the outputs of a vector tree)");
            }
            std::vector<std::unique_ptr<TempBinNode>> levels;
            levels.reserve(tree.levels.size());
            for (const ir::Node& n : tree.levels) {
                if (n.kind == ir::Node::Kind::Leaf) invalid("a level of an oblivious tree must be a split");
                levels.push_back(split_node(f, n));
            }
            for (double v : tree.leaves) {
                if (!std::isfinite(v)) invalid("leaf value is not finite");
            }
            return levels;
        }

        std::unique_ptr<TempBinNode> copy_split(const TempBinNode& s) {
            auto out = std::make_unique<TempBinNode>();
            out->threshold_or_value = s.threshold_or_value;
            out->feature_id = s.feature_id;
            out->default_dir = s.default_dir;
            out->zero_is_missing = s.zero_is_missing;
            out->categorical = s.categorical;
            out->cat_set_goes_right = s.cat_set_goes_right;
            out->categories = s.categories;
            out->oblique = s.oblique;
            out->oblique_split = s.oblique_split;
            out->ctr = s.ctr;
            return out;
        }

        // The complete tree an oblivious tree stands for: every node of level d splits as
        // levels[d]; leaf `index` (its directions from the root, right = 1) holds the values at
        // leaves[index * width].
        std::unique_ptr<TempBinNode> expand(const std::vector<std::unique_ptr<TempBinNode>>& levels, const double* leaves,
                                            size_t width, size_t level, size_t index) {
            if (level == levels.size()) return leaf_node(leaves + index * width, width);
            auto node = copy_split(*levels[level]);
            node->left = expand(levels, leaves, width, level + 1, 2 * index);
            node->right = expand(levels, leaves, width, level + 1, 2 * index + 1);
            return node;
        }

        void populate_ctr_tables(const ir::Forest& forest, ModelInfo& info) {
            if (forest.ctr_tables.empty()) return;
            if (forest.ctr_tables.size() > 65536) invalid("too many CTR tables");
            for (const ir::CtrTable& t : forest.ctr_tables) {
                if (t.columns.empty() || t.columns.size() > 3) invalid("CTR table projection must have 1 to 3 columns");
                for (uint32_t col : t.columns) {
                    if (col >= forest.n_features) invalid("CTR table column out of range");
                }
                if (!std::isfinite(t.default_value)) invalid("CTR default value is not finite");
                if (t.keys.size() != t.slots.size()) invalid("CTR table keys and slots lengths differ");
                if (t.keys.empty()) {
                    if (t.mask != 0 || !t.values.empty()) invalid("empty CTR table must have empty values and zero mask");
                } else {
                    if (t.keys.size() < 2 || !std::has_single_bit(t.keys.size())) invalid("CTR table size must be a power of 2 >= 2");
                    if (t.mask != t.keys.size() - 1) invalid("CTR table mask does not match table size");
                    bool has_empty = false;
                    for (uint32_t s : t.slots) {
                        if (s == 0) has_empty = true;
                        else if (s > t.values.size()) invalid("CTR slot value index out of range");
                    }
                    if (!has_empty) invalid("CTR hash table must contain at least one empty slot");
                }
                for (float v : t.values) {
                    if (!std::isfinite(v)) invalid("CTR table value is not finite");
                }

                CtrTableHeader hdr{};
                hdr.n_cols = static_cast<uint8_t>(t.columns.size());
                for (size_t c = 0; c < t.columns.size(); c++) hdr.columns[c] = t.columns[c];
                hdr.default_value = t.default_value;
                hdr.mask = t.mask;
                hdr.n_slots = static_cast<uint32_t>(t.slots.size());
                hdr.n_values = static_cast<uint32_t>(t.values.size());
                hdr.keys_offset = info.ctr_keys.size();
                hdr.slots_offset = info.ctr_slots.size();
                hdr.values_offset = info.ctr_values.size();
                info.ctr_tables.push_back(hdr);
                info.ctr_keys.insert(info.ctr_keys.end(), t.keys.begin(), t.keys.end());
                info.ctr_slots.insert(info.ctr_slots.end(), t.slots.begin(), t.slots.end());
                info.ctr_values.insert(info.ctr_values.end(), t.values.begin(), t.values.end());
            }
        }

    } // namespace

    namespace {

        Model build_impl(const ir::Forest& forest, bool binned, ir::Forest* consumable) {
        if (forest.source > model_source::Miter) invalid("unknown model source");
        const bool supported_transform = forest.transform == transform::Identity || forest.transform == transform::Sigmoid ||
                                         forest.transform == transform::Softmax || forest.transform == transform::Exp ||
                                         forest.transform == transform::Log1pExp || forest.transform == transform::Argmax;
        if (!supported_transform) invalid("unsupported output transform");

        const std::vector<double> single_base{forest.base_score};
        const std::vector<double>& base_scores = forest.base_scores.empty() ? single_base : forest.base_scores;
        if (base_scores.empty() || base_scores.size() > 65535) invalid("base_scores count out of range");
        for (double b : base_scores) {
            if (!std::isfinite(b)) invalid("base score is not finite");
        }
        if (base_scores.size() == 1) {
            if (!forest.tree_outputs.empty()) invalid("single-output model must not provide tree_outputs");
        } else {
            if (forest.tree_outputs.size() != forest.trees.size()) invalid("tree_outputs must match tree count");
            for (uint16_t o : forest.tree_outputs) {
                if (o >= base_scores.size() && o != tree_output::All) invalid("tree output out of range");
            }
        }

        if (!forest.quantizers.empty() &&
            (forest.quantizers.size() != forest.n_features || forest.quantizer_constant.size() != forest.n_features)) {
            invalid("quantizers must have one entry per input column");
        }
        for (const FeatureQuantizer& q : forest.quantizers) {
            if (!std::isfinite(q.lo) || !std::isfinite(q.scale)) invalid("quantizer is not finite");
        }
        for (uint8_t c : forest.quantizer_constant) {
            if (c > 1) invalid("quantizer_constant must be 0 or 1");
        }
        if (!forest.quantizer_knots.empty() && forest.quantizer_knots.size() != forest.n_features) {
            invalid("quantizer_knots must be empty or have n_features entries");
        }

        std::shared_ptr<TrainingCategories> categories;
        if (forest.categories) {
            const TrainingCategories& c = *forest.categories;
            if (forest.source != model_source::Miter) invalid("categories of training are only built for miter models");
            if (c.by_position || c.unseen_is_missing) invalid("miter categories must not be by position or unseen-is-missing");
            if (c.lists.empty() || c.lists.size() != c.features.size()) invalid("categories need one list per categorical feature");
            std::vector<uint8_t> seen(forest.n_features, 0);
            for (size_t k = 0; k < c.lists.size(); k++) {
                if (c.features[k] >= forest.n_features || seen[c.features[k]]) invalid("categorical feature out of range or repeated");
                seen[c.features[k]] = 1;
                if (c.lists[k].size() > 253) invalid("too many categories for miter's 8-bit codes");
                for (const CategoryValue& v : c.lists[k]) {
                    if (v.kind != CategoryValue::Kind::Text) invalid("miter categories must be text");
                }
            }
            categories = std::make_shared<TrainingCategories>(c);
            categories->index.reset();
            index_categories(*categories);
        }

        // ModelInfo::base_scores .. CTR tables (validated), then the quantizers once the trees are.
        auto fill_info = [&](ModelInfo& info) {
            info.base_scores = base_scores;
            info.tree_outputs = forest.tree_outputs;
            info.transform = forest.transform;
            info.feature_names = forest.feature_names;
            info.objective = forest.objective;
            populate_ctr_tables(forest, info);
        };
        auto fill_quantizers = [&](ModelInfo& info) {
            info.quantizers = forest.quantizers;
            info.quantizer_constant = forest.quantizer_constant;
            if (!forest.quantizer_knots.empty()) {
                bool any_knots = false;
                for (const auto& knots : forest.quantizer_knots) any_knots |= !knots.empty();
                if (any_knots) {
                    info.quantizer_knot_offsets.reserve(forest.n_features + 1);
                    info.quantizer_knot_offsets.push_back(0);
                    for (const auto& knots : forest.quantizer_knots) {
                        if (!knots.empty()) {
                            if (knots.size() < 2 || knots.size() > 257) invalid("quantizer knots must have 2 to 257 entries");
                            for (size_t k = 0; k < knots.size(); k++) {
                                if (!std::isfinite(knots[k])) invalid("quantizer knot is not finite");
                                if (k > 0 && !(knots[k - 1] < knots[k])) invalid("quantizer knots must be strictly increasing");
                            }
                            info.quantizer_knots.insert(info.quantizer_knots.end(), knots.begin(), knots.end());
                        }
                        info.quantizer_knot_offsets.push_back(static_cast<uint32_t>(info.quantizer_knots.size()));
                    }
                }
            }
        };
        ModelInfo info;
        fill_info(info);
        if (!forest.freq_columns.empty()) {
            if (forest.source != model_source::Miter) invalid("freq columns are only built for miter models");
            std::vector<uint8_t> used(forest.n_features, 0);
            for (const ir::CtrTable& t : forest.ctr_tables) {
                for (uint32_t col : t.columns) used[col] = 1;  // in range (populate_ctr_tables)
            }
            for (const FreqColumn& fc : forest.freq_columns) {
                if (fc.column >= forest.n_features) invalid("freq column out of range");
                if (fc.table >= forest.ctr_tables.size()) invalid("freq column table out of range");
                if (forest.ctr_tables[fc.table].columns.size() != 1) invalid("freq column table must read one column");
                if (used[fc.column]) invalid("freq column is a hash column or repeated");
                used[fc.column] = 1;
            }
        }

        auto width_of = [&](size_t t) -> size_t {
            return base_scores.size() > 1 && forest.tree_outputs[t] == tree_output::All ? base_scores.size() : 1;
        };
        // Complete trees are converted here; oblivious trees have their level splits validated and
        // become complete trees below unless the whole forest goes straight to the symmetric kernel.
        std::vector<std::unique_ptr<TempBinNode>> temp(forest.trees.size());
        std::vector<Builder::ObliviousTree> oblivious;
        bool all_oblivious = !forest.trees.empty();
        size_t max_depth = 0;
        bool any_oblique = false;
        for (size_t t = 0; t < forest.trees.size(); t++) {
            const ir::Tree& tree = forest.trees[t];
            if (is_oblivious(tree)) {
                if (oblivious.empty()) oblivious.resize(forest.trees.size());
                oblivious[t].levels = oblivious_levels(forest, tree, width_of(t));
                oblivious[t].leaves = &tree.leaves;
                if (consumable) oblivious[t].release = &consumable->trees[t].leaves;
                max_depth = std::max(max_depth, tree.levels.size());
                for (const ir::Node& n : tree.levels) any_oblique |= n.kind == ir::Node::Kind::Oblique;
                continue;
            }
            all_oblivious = false;
            for (const ir::Node& n : tree.nodes) any_oblique |= n.kind == ir::Node::Kind::Oblique;
            std::vector<uint8_t> seen(tree.nodes.size(), 0);
            temp[t] = convert(forest, tree, 0, 0, seen, width_of(t));
        }
        if (any_oblique && forest.quantizers.empty()) invalid("oblique splits need quantizers");
        if (any_oblique) fill_quantizers(info);

        // Straight into the symmetric kernel under the conditions detect_symmetric_forest puts on
        // the complete trees; build_oblivious_binned checks the rest and may still decline.
        std::vector<double> kept_leaves;  // the leaves, when it declines after releasing the forest's
        std::vector<size_t> kept_offsets;
        if (binned && all_oblivious && forest.source == model_source::Miter && max_depth >= 2 && max_depth <= 10) {
            ObliviousTrees trees;
            Model model = Builder::build_oblivious(oblivious, info, forest.source, forest.n_features, trees);
            model.categories = categories;
            model.freq_columns = forest.freq_columns;
            validate_freq_columns(model);
            model.binned = build_oblivious_binned(model, trees);
            if (model.binned) return model;
            if (consumable) {
                kept_leaves.assign(model.leaf_values, model.leaf_values + model.n_leaves);
                kept_offsets = std::move(trees.leaf_offsets);
            }
            info = ModelInfo{};
            fill_info(info);
            if (any_oblique) fill_quantizers(info);
        }
        for (size_t t = 0; t < forest.trees.size(); t++) {
            if (temp[t]) continue;
            const double* leaves = kept_offsets.empty() ? oblivious[t].leaves->data() : kept_leaves.data() + kept_offsets[t];
            temp[t] = expand(oblivious[t].levels, leaves, width_of(t), 0, 0);
        }
        Model model = Builder::build(temp, info, forest.source, forest.n_features);
        model.categories = std::move(categories);
        model.freq_columns = forest.freq_columns;
        validate_model(model);
        if (binned) model.binned = build_binned(model);
        return model;
    }

    } // namespace

    Model build_model(const ir::Forest& forest, bool binned) {
        return build_impl(forest, binned, nullptr);
    }

    Model build_model(ir::Forest&& forest, bool binned) {
        return build_impl(forest, binned, &forest);
    }

} // namespace lignum
