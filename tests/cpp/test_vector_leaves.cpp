// Vector leaves (tree_output::All): a tree whose leaves hold one value per output, as miter's
// shared multiclass rounds (one structure, K leaf values). A forest of vector trees must predict
// bit for bit what the same forest expanded to K single-output trees per round predicts (each
// class still sums its rounds in model order), in every kernel: KNode, binned (BNode / ONode),
// symmetric, compiled, and after save / load.
#include <lignum/build.hpp>
#include <lignum/lignum.hpp>
#include "binned.hpp"
#include "compiled.hpp"
#include <gtest/gtest.h>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr size_t kFeatures = 4;

lignum::ir::Node numeric(uint32_t f, double thr, bool default_right) {
    lignum::ir::Node n;
    n.kind = lignum::ir::Node::Kind::Numeric;
    n.feature = f;
    n.value = thr;
    n.default_right = default_right;
    return n;
}

lignum::ir::Node oblique(int32_t thr, bool default_right) {
    lignum::ir::Node n;
    n.kind = lignum::ir::Node::Kind::Oblique;
    n.oblique.k = 3;
    n.oblique.features[0] = 0;
    n.oblique.features[1] = 1;
    n.oblique.features[2] = 2;
    n.oblique.weights[0] = 5;
    n.oblique.weights[1] = -3;
    n.oblique.weights[2] = 2;
    n.oblique.threshold = thr;
    n.default_right = default_right;
    return n;
}

// A complete tree of `depth` levels: the same split on a level when `symmetric`, otherwise a
// random split per node. Leaves are filled by the caller (node ids >= 2^depth - 1).
lignum::ir::Tree complete_tree(std::mt19937_64& rng, uint32_t depth, bool symmetric, bool with_oblique) {
    const uint32_t n_int = (1U << depth) - 1U, n_tot = (1U << (depth + 1U)) - 1U;
    lignum::ir::Tree t;
    t.nodes.resize(n_tot);
    auto split = [&](uint32_t lv) {
        if (with_oblique && rng() % 3 == 0) return oblique(static_cast<int32_t>(rng() % 6000) - 3000, rng() % 2 == 0);
        return numeric(static_cast<uint32_t>(rng() % kFeatures), std::normal_distribution<double>(0.0, 1.0)(rng) + 0.1 * lv,
                       rng() % 2 == 0);
    };
    std::vector<lignum::ir::Node> level(depth);
    for (uint32_t lv = 0; lv < depth; lv++) level[lv] = split(lv);
    for (uint32_t id = 0; id < n_int; id++) {
        uint32_t lv = 0;
        while ((2U << lv) - 1U <= id) lv++;
        t.nodes[id] = symmetric ? level[lv] : split(lv);
        t.nodes[id].left = 2U * id + 1U;
        t.nodes[id].right = 2U * id + 2U;
    }
    return t;
}

struct Pair {
    lignum::ir::Forest vec;       // vector trees (and some single-output trees)
    lignum::ir::Forest expanded;  // the same, every vector tree as K single-output trees
};

// `rounds` rounds; a round is either one vector tree or (every `scalar_every`-th round) K
// single-output trees, one per class (a model mixing both).
Pair make_pair(uint64_t seed, size_t K, size_t rounds, uint32_t depth, bool symmetric, bool with_oblique,
               size_t scalar_every) {
    std::mt19937_64 rng(seed);
    Pair p;
    for (lignum::ir::Forest* f : {&p.vec, &p.expanded}) {
        f->n_features = kFeatures;
        f->base_scores.resize(K);
        for (size_t k = 0; k < K; k++) f->base_scores[k] = 0.01 * static_cast<double>(k) - 0.02;
        f->transform = lignum::transform::Softmax;
        if (with_oblique) {
            f->quantizers.assign(kFeatures, lignum::FeatureQuantizer{-4.0, 5000.0});
            f->quantizer_constant.assign(kFeatures, 0);
        }
    }
    std::uniform_real_distribution<double> value(-0.5, 0.5);
    const uint32_t first_leaf = (1U << depth) - 1U;
    for (size_t r = 0; r < rounds; r++) {
        const lignum::ir::Tree shape = complete_tree(rng, depth, symmetric, with_oblique);
        if (scalar_every > 0 && r % scalar_every == scalar_every - 1) {
            for (size_t k = 0; k < K; k++) {  // a round of single-output trees, in both forests
                lignum::ir::Tree t = complete_tree(rng, depth, symmetric, with_oblique);
                for (uint32_t id = first_leaf; id < t.nodes.size(); id++) {
                    t.nodes[id] = lignum::ir::Node{};
                    t.nodes[id].value = value(rng);
                }
                p.vec.trees.push_back(t);
                p.vec.tree_outputs.push_back(static_cast<uint16_t>(k));
                p.expanded.trees.push_back(std::move(t));
                p.expanded.tree_outputs.push_back(static_cast<uint16_t>(k));
            }
            continue;
        }
        lignum::ir::Tree vt = shape;
        std::vector<lignum::ir::Tree> per_class(K, shape);
        for (uint32_t id = first_leaf; id < shape.nodes.size(); id++) {
            vt.nodes[id] = lignum::ir::Node{};
            vt.nodes[id].values.resize(K);
            for (size_t k = 0; k < K; k++) {
                const double v = value(rng);
                vt.nodes[id].values[k] = v;
                per_class[k].nodes[id] = lignum::ir::Node{};
                per_class[k].nodes[id].value = v;
            }
        }
        p.vec.trees.push_back(std::move(vt));
        p.vec.tree_outputs.push_back(lignum::tree_output::All);
        for (size_t k = 0; k < K; k++) {
            p.expanded.trees.push_back(std::move(per_class[k]));
            p.expanded.tree_outputs.push_back(static_cast<uint16_t>(k));
        }
    }
    return p;
}

std::vector<double> rows(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> X(n * kFeatures);
    for (double& x : X) x = (rng() % 13 == 0) ? kNan : std::normal_distribution<double>(0.0, 1.5)(rng);
    return X;
}

void expect_same(const std::vector<double>& a, const std::vector<double>& b, const char* what) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); i++) {
        ASSERT_EQ(std::bit_cast<uint64_t>(a[i]), std::bit_cast<uint64_t>(b[i])) << what << " at " << i;
    }
}

// Raw scores and probabilities of the vector forest in every kernel equal the expanded forest's
// (KNode walk), for batch sizes that exercise the 8-, 4- and 1-row paths.
void check_pair(const Pair& p, size_t K, bool expect_sym, const std::string& tag) {
    const auto ref = lignum::build_model(p.expanded, false);
    const auto knode = lignum::build_model(p.vec, false);
    const auto binned = lignum::build_model(p.vec, true);
    ASSERT_NE(binned.binned, nullptr);
    EXPECT_EQ(binned.binned->sym != nullptr, expect_sym);

    lignum::CompileOptions o;
    o.cache_dir = (std::filesystem::temp_directory_path() / ("lignum_test_vector_" + tag)).string();
    std::filesystem::remove_all(o.cache_dir);
    auto compiled = lignum::build_model(p.vec, true);
    compiled.compiled = lignum::compile_forest(compiled, o, nullptr);
    compiled.compiled_min_rows = 0;

    // Removed after `loaded` (declared later, destroyed first): on Windows a loaded model keeps
    // its file mapped, so it cannot be deleted while the model lives.
    struct RemoveOnExit {
        std::string path;
        ~RemoveOnExit() {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    } file{(std::filesystem::temp_directory_path() / ("lignum_vector_" + tag + ".bin")).string()};
    binned.save(file.path);
    const auto loaded = lignum::load(file.path, "auto", true);

    for (size_t n : {size_t{1}, size_t{3}, size_t{4}, size_t{9}, size_t{137}}) {
        const auto X = rows(n, 77 + n);
        for (bool raw : {true, false}) {
            std::vector<double> want(n * K), got(n * K);
            auto run = [&](const lignum::Model& m, std::vector<double>& out, int threads) {
                if (raw) m.predict_raw(X.data(), n, kFeatures, out.data(), threads);
                else     m.predict(X.data(), n, kFeatures, out.data(), threads);
            };
            run(ref, want, 1);
            run(knode, got, 1);
            expect_same(want, got, "knode");
            run(binned, got, 2);
            expect_same(want, got, "binned");
            run(compiled, got, 2);
            expect_same(want, got, "compiled");
            run(loaded, got, 1);
            expect_same(want, got, "loaded");
        }
    }
}

} // namespace

TEST(VectorLeaves, SymmetricMatchesExpandedForest) {
    check_pair(make_pair(11, 5, 40, 6, true, true, 0), 5, true, "sym");
}

TEST(VectorLeaves, SymmetricMixedWithSingleOutputTrees) {
    check_pair(make_pair(12, 4, 30, 4, true, false, 3), 4, true, "sym_mixed");
}

TEST(VectorLeaves, AsymmetricBNodeAndONodeMatchExpandedForest) {
    check_pair(make_pair(13, 3, 25, 5, false, false, 4), 3, false, "bnode");
    check_pair(make_pair(14, 6, 25, 5, false, true, 0), 6, false, "onode");
}

TEST(VectorLeaves, BuildRejectsInvalidVectorTrees) {
    auto p = make_pair(15, 3, 2, 2, true, false, 0);
    auto wrong_size = p.vec;
    wrong_size.trees[0].nodes.back().values.pop_back();
    EXPECT_THROW(lignum::build_model(wrong_size), std::invalid_argument);

    auto values_in_scalar_tree = p.expanded;
    values_in_scalar_tree.trees[0].nodes.back().values = {1.0};
    EXPECT_THROW(lignum::build_model(values_in_scalar_tree), std::invalid_argument);

    auto not_finite = p.vec;
    not_finite.trees[1].nodes.back().values[1] = std::numeric_limits<double>::infinity();
    EXPECT_THROW(lignum::build_model(not_finite), std::invalid_argument);

    auto single_output = p.vec;  // tree_output::All needs a multi-output model
    single_output.base_scores.clear();
    single_output.tree_outputs.clear();
    EXPECT_THROW(lignum::build_model(single_output), std::invalid_argument);
}

namespace {

// Trees [t0, t1) of a forest (same base scores, which predict_raw_from does not add).
lignum::ir::Forest slice(const lignum::ir::Forest& f, size_t t0, size_t t1) {
    lignum::ir::Forest s = f;
    s.trees.assign(f.trees.begin() + static_cast<std::ptrdiff_t>(t0), f.trees.begin() + static_cast<std::ptrdiff_t>(t1));
    if (!f.tree_outputs.empty()) {
        s.tree_outputs.assign(f.tree_outputs.begin() + static_cast<std::ptrdiff_t>(t0),
                              f.tree_outputs.begin() + static_cast<std::ptrdiff_t>(t1));
    }
    return s;
}

struct MatrixColumns final : lignum::ColumnSource {
    const double* X;
    size_t n_cols;
    MatrixColumns(const double* x, size_t c) : X(x), n_cols(c) {}
    void read(size_t column, size_t begin, size_t count, double* dst) const override {
        for (size_t r = 0; r < count; r++) dst[r] = X[(begin + r) * n_cols + column];
    }
};

// The forest predicted range by range (the first range from the base scores, the next ones with
// predict_raw_from on the previous output) equals the whole forest bit for bit, in every kernel.
void check_ranges(const lignum::ir::Forest& whole, size_t K, const std::string& tag) {
    const size_t n_trees = whole.trees.size();
    const std::vector<size_t> cuts = {0, n_trees / 3, (2 * n_trees) / 3 + 1, n_trees};
    lignum::CompileOptions o;
    o.cache_dir = (std::filesystem::temp_directory_path() / ("lignum_test_ranges_" + tag)).string();
    std::filesystem::remove_all(o.cache_dir);
    enum Kind { KNodeK, Binned, Compiled, Columns };
    for (Kind kind : {KNodeK, Binned, Compiled, Columns}) {
        auto build = [&](const lignum::ir::Forest& f) {
            auto m = lignum::build_model(f, kind != KNodeK);
            if (kind == Compiled) {
                m.compiled = lignum::compile_forest(m, o, nullptr);
                m.compiled_min_rows = 0;
            }
            return m;
        };
        const auto ref = build(whole);
        std::vector<lignum::Model> parts;
        for (size_t p = 0; p + 1 < cuts.size(); p++) parts.push_back(build(slice(whole, cuts[p], cuts[p + 1])));
        for (size_t n : {size_t{1}, size_t{4}, size_t{9}, size_t{137}}) {
            const auto X = rows(n, 900 + n);
            const MatrixColumns cols(X.data(), kFeatures);
            std::vector<double> want(n * K), got(n * K);
            ref.predict_raw(X.data(), n, kFeatures, want.data(), 2);
            for (size_t p = 0; p < parts.size(); p++) {
                if (kind == Columns) {
                    if (p == 0) lignum::predict_columns(parts[p], cols, n, kFeatures, got.data(), true, 2);
                    else        lignum::predict_columns_raw_from(parts[p], cols, n, kFeatures, got.data(), 2);
                } else if (p == 0) {
                    parts[p].predict_raw(X.data(), n, kFeatures, got.data(), 2);
                } else {
                    parts[p].predict_raw_from(X.data(), n, kFeatures, got.data(), 2);
                }
            }
            expect_same(want, got, (tag + " kind " + std::to_string(kind) + " n " + std::to_string(n)).c_str());
        }
    }
}

} // namespace

TEST(PredictRawFrom, RangesChainedEqualWholeForest) {
    check_ranges(make_pair(21, 5, 30, 5, true, true, 4).vec, 5, "sym");       // vector + single-output trees
    check_ranges(make_pair(22, 4, 24, 4, false, true, 0).expanded, 4, "mc");  // per-class trees, oblique
    lignum::ir::Forest reg = make_pair(23, 1, 40, 5, false, false, 0).expanded;  // one output
    reg.base_scores.clear();
    reg.tree_outputs.clear();
    reg.base_score = 0.25;
    reg.transform = lignum::transform::Identity;
    check_ranges(reg, 1, "reg");
}
