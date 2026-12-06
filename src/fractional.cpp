#include "fractional.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace lignum {

    namespace {

        [[noreturn]] void invalid(const std::string& what) {
            throw std::invalid_argument("build_model: " + what);
        }

        // Appends the sorted, unique codes of `v` to `codes`; returns [begin, end).
        std::pair<uint32_t, uint32_t> add_codes(std::vector<uint32_t>& codes, std::vector<uint32_t> v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            const auto begin = static_cast<uint32_t>(codes.size());
            codes.insert(codes.end(), v.begin(), v.end());
            return {begin, static_cast<uint32_t>(codes.size())};
        }

        FracNode split_of(const ir::Node& n, FractionalForest& out, std::map<uint32_t, std::vector<uint32_t>>& exposure) {
            FracNode fn;
            fn.kind = static_cast<uint8_t>(n.kind);
            fn.default_right = n.default_right ? 1 : 0;
            fn.feature = n.feature;
            fn.value = n.value;
            fn.oblique = n.oblique;
            if (n.kind == ir::Node::Kind::Ctr) fn.value = static_cast<double>(static_cast<float>(n.value));
            if (n.kind == ir::Node::Kind::Categorical) {
                std::tie(fn.set_begin, fn.set_end) = add_codes(out.codes, n.categories);
                std::tie(fn.absent_begin, fn.absent_end) = add_codes(out.codes, n.absent);
                if (!(n.absent_left >= 0.0 && n.absent_left <= 1.0)) invalid("absent_left must be in [0, 1]");
                fn.absent_left = n.absent_left;
                if (!n.absent.empty()) {
                    auto& e = exposure[n.feature];
                    e.insert(e.end(), n.absent.begin(), n.absent.end());
                }
            } else if (!n.absent.empty()) {
                invalid("absent codes on a split that is not categorical");
            }
            return fn;
        }

    } // namespace

    std::shared_ptr<const FractionalForest> build_fractional(const ir::Forest& forest) {
        bool any = false;
        for (const ir::Tree& tree : forest.trees) {
            for (const ir::Node& n : tree.nodes) any |= !n.absent.empty();
            for (const ir::Node& n : tree.levels) any |= !n.absent.empty();
        }
        if (!any) return nullptr;
        if (forest.source != model_source::Miter) invalid("absent categorical codes are only built for miter models");
        const uint8_t tr = forest.transform;
        if (tr != transform::Identity && tr != transform::Sigmoid && tr != transform::Softmax && tr != transform::Exp &&
            tr != transform::Log1pExp) {
            invalid("absent categorical codes need an Identity, Sigmoid, Softmax, Exp or Log1pExp transform");
        }
        auto out = std::make_shared<FractionalForest>();
        out->base_scores = forest.base_scores.empty() ? std::vector<double>{forest.base_score} : forest.base_scores;
        const size_t K = out->base_scores.size();
        std::map<uint32_t, std::vector<uint32_t>> exposure;
        out->trees.reserve(forest.trees.size());
        for (size_t t = 0; t < forest.trees.size(); t++) {
            const ir::Tree& tree = forest.trees[t];
            FracTree ft;
            const bool all = K > 1 && t < forest.tree_outputs.size() && forest.tree_outputs[t] == tree_output::All;
            ft.width = all ? static_cast<uint32_t>(K) : 1U;
            ft.output = (K > 1 && !all && t < forest.tree_outputs.size()) ? forest.tree_outputs[t] : 0;
            ft.node_offset = static_cast<uint32_t>(out->nodes.size());
            if (tree.nodes.empty()) {
                ft.oblivious = true;
                ft.n_nodes = static_cast<uint32_t>(tree.levels.size());
                if (tree.levels.size() > 24 || tree.leaves.size() != (size_t{1} << tree.levels.size()) * ft.width) {
                    invalid("an oblivious tree needs 2^depth leaves (times the outputs of a vector tree)");
                }
                for (const ir::Node& n : tree.levels) {
                    if (n.kind == ir::Node::Kind::Leaf) invalid("a level of an oblivious tree must be a split");
                    out->nodes.push_back(split_of(n, *out, exposure));
                }
                ft.leaf_offset = out->leaves.size();
                out->leaves.insert(out->leaves.end(), tree.leaves.begin(), tree.leaves.end());
            } else {
                ft.n_nodes = static_cast<uint32_t>(tree.nodes.size());
                for (size_t i = 0; i < tree.nodes.size(); i++) {
                    const ir::Node& n = tree.nodes[i];
                    if (n.kind == ir::Node::Kind::Leaf) {
                        FracNode fn;
                        fn.kind = static_cast<uint8_t>(n.kind);
                        fn.leaf = out->leaves.size();
                        if (ft.width > 1) {
                            if (n.values.size() != ft.width) invalid("a leaf of a vector tree needs one value per output");
                            out->leaves.insert(out->leaves.end(), n.values.begin(), n.values.end());
                        } else {
                            out->leaves.push_back(n.value);
                        }
                        out->nodes.push_back(fn);
                        continue;
                    }
                    // Children after their parent (as build_model requires): the walk ends.
                    if (n.left <= i || n.right <= i || n.left >= tree.nodes.size() || n.right >= tree.nodes.size()) {
                        invalid("children must come after their parent");
                    }
                    FracNode fn = split_of(n, *out, exposure);
                    fn.left = n.left;
                    fn.right = n.right;
                    out->nodes.push_back(fn);
                }
            }
            out->trees.push_back(ft);
        }
        for (auto& [col, codes] : exposure) {
            std::sort(codes.begin(), codes.end());
            codes.erase(std::unique(codes.begin(), codes.end()), codes.end());
            out->exposure_columns.push_back(col);
            out->exposure.push_back(std::move(codes));
        }
        return out;
    }

} // namespace lignum
