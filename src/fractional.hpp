#pragma once

#include <lignum/build.hpp>
#include <lignum/model.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace lignum {

    // Routes of absent categorical codes (miter's MITER_EXP_CATROUTE; ir::Node::absent).
    //
    // A categorical split of a miter model may carry the codes it never saw in training. A row
    // with such a code goes down both children, left with probability w = absent_left; the value
    // of the split's subtree is w * left + (1 - w) * right, by this exact recursion (miter's
    // evaluator runs the same one, so the two agree bit for bit):
    //
    //   value(node) = leaf value                                   for a leaf
    //               = w * value(left) + (1 - w) * value(right)     for an absent code
    //               = value(the child the split sends the row to)  otherwise
    //
    // An oblivious tree runs the same recursion level by level (the complete tree it stands for).
    // A row without an absent code on a tree's path gets that tree's leaf value, unchanged, so the
    // kernels predict every row and only rows with an absent code on some tree's path are walked
    // again here: `exposure` holds, per categorical input column, every code absent somewhere.
    struct FracNode {
        uint8_t kind = 0;            // ir::Node::Kind
        uint8_t default_right = 0;   // Numeric / Oblique: where NaN goes
        uint32_t left = 0;           // complete trees: child node indices within the tree
        uint32_t right = 0;
        uint32_t feature = 0;        // Numeric / Categorical: input column; Ctr: CTR table index
        double value = 0.0;          // Numeric: threshold; Ctr: float threshold
        uint32_t set_begin = 0;      // Categorical: its set in FractionalForest::codes (sorted)
        uint32_t set_end = 0;
        uint32_t absent_begin = 0;   // Categorical: its absent codes in FractionalForest::codes
        uint32_t absent_end = 0;
        double absent_left = 0.0;
        ObliqueSplit oblique;
        uint64_t leaf = 0;           // Leaf: its first value in FractionalForest::leaves
    };

    struct FracTree {
        uint64_t leaf_offset = 0;    // oblivious: the 2^depth * width leaf values start here
        uint32_t node_offset = 0;    // nodes (complete tree) or levels (oblivious)
        uint32_t n_nodes = 0;
        uint32_t width = 1;          // values per leaf (n_outputs for a vector tree)
        uint16_t output = 0;         // output of a single-value tree (0 with one output)
        bool oblivious = false;
    };

    struct FractionalForest {
        std::vector<FracTree> trees;
        std::vector<FracNode> nodes;
        std::vector<double> leaves;
        std::vector<uint32_t> codes;  // the sorted sets and absent codes of the categorical splits
        // Columns with an absent code somewhere, and per column its sorted absent codes.
        std::vector<uint32_t> exposure_columns;
        std::vector<std::vector<uint32_t>> exposure;
        std::vector<double> base_scores;
    };

    // The routes of `forest` (validated), or nullptr when no split has absent codes. Throws
    // std::invalid_argument for absent codes outside a miter model, an absent_left outside
    // [0, 1], or a transform other than Identity, Sigmoid, Softmax, Exp, Log1pExp.
    std::shared_ptr<const FractionalForest> build_fractional(const ir::Forest& forest);

} // namespace lignum
