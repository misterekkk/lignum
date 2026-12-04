// Oblivious trees in build_model (ir::Tree::levels / leaves, as miter stores symmetric trees) and
// the symmetric forest's leaf table. A forest of oblivious trees must predict bit for bit what the
// same forest written as complete trees predicts, whether it is built straight into the symmetric
// kernel (Model::symmetric_only) or expanded (every other case), with every split kind miter
// writes, vector and single-output trees, raw scores chained over ranges of trees, and columns.
#include <lignum/build.hpp>
#include <lignum/columns.hpp>
#include <lignum/lignum.hpp>

#include "binned.hpp"
#include "compiled.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();
// Columns: 0..4 numeric (oblique inputs), 5 and 6 categorical codes, 7 the hash column of 6 (CTR).
constexpr uint32_t kFeatures = 8;

lignum::ir::CtrTable ctr_table(uint32_t col, float default_value, const std::vector<std::pair<uint32_t, float>>& entries) {
    lignum::ir::CtrTable t;
    t.columns = {col};
    t.default_value = default_value;
    size_t cap = 4;
    while (cap < entries.size() * 2 + 2) cap <<= 1;
    t.mask = static_cast<uint32_t>(cap - 1);
    t.keys.assign(cap, 0ULL);
    t.slots.assign(cap, 0U);
    for (const auto& [hash, val] : entries) {
        const uint64_t h = hash;
        uint64_t idx = (h ^ (h >> 29U)) & t.mask;
        while (t.slots[idx] != 0) idx = (idx + 1U) & t.mask;
        t.values.push_back(val);
        t.keys[idx] = h;
        t.slots[idx] = static_cast<uint32_t>(t.values.size());
    }
    return t;
}

enum Kinds : unsigned { Numeric = 1, Categorical = 2, Oblique = 4, Ctr = 8 };

// One level split of kind chosen from `kinds`.
lignum::ir::Node random_split(std::mt19937_64& rng, unsigned kinds) {
    std::vector<unsigned> pool;
    for (unsigned k : {Numeric, Categorical, Oblique, Ctr}) {
        if (kinds & k) pool.push_back(k);
    }
    lignum::ir::Node n;
    n.default_right = rng() % 2 == 0;
    switch (pool[rng() % pool.size()]) {
        case Numeric: {
            static constexpr double kThresholds[] = {-1.5, -0.5, -0.25, 0.0, 0.3, 0.75, 1.2, 2.5};
            n.kind = lignum::ir::Node::Kind::Numeric;
            n.feature = static_cast<uint32_t>(rng() % 5);
            // -inf as miter exports a NaN-vs-rest split: every value right, NaN by default_right.
            n.value = rng() % 9 == 0 ? -kInf : kThresholds[rng() % 8];
            break;
        }
        case Categorical: {
            n.kind = lignum::ir::Node::Kind::Categorical;
            n.feature = 5 + static_cast<uint32_t>(rng() % 2);
            const uint32_t span = rng() % 3 == 0 ? 200 : 12;  // some sets above 64 (bitsets)
            for (uint32_t c = 0; c < span; c++) {
                if (rng() % 3 == 0) n.categories.push_back(c);
            }
            break;
        }
        case Oblique: {
            n.kind = lignum::ir::Node::Kind::Oblique;
            n.oblique.k = static_cast<uint8_t>(2 + rng() % 2);
            n.oblique.features[0] = static_cast<uint32_t>(rng() % 5);
            n.oblique.features[1] = static_cast<uint32_t>(rng() % 5);
            n.oblique.features[2] = n.oblique.k == 3 ? static_cast<uint32_t>(rng() % 5) : n.oblique.features[0];
            n.oblique.weights[0] = static_cast<int16_t>(1 + rng() % 300);
            n.oblique.weights[1] = static_cast<int16_t>(static_cast<int>(rng() % 600) - 300);
            n.oblique.weights[2] = n.oblique.k == 3 ? static_cast<int16_t>(static_cast<int>(rng() % 600) - 300) : int16_t{0};
            n.oblique.threshold = static_cast<int32_t>(rng() % 200000) - 100000;
            break;
        }
        default:
            n.kind = lignum::ir::Node::Kind::Ctr;
            n.feature = static_cast<uint32_t>(rng() % 2);
            n.value = static_cast<double>(static_cast<float>(0.2 + 0.1 * static_cast<double>(rng() % 6)));
            n.default_right = false;
            break;
    }
    return n;
}

struct Pair {
    lignum::ir::Forest obl;   // oblivious trees
    lignum::ir::Forest full;  // the same trees, complete
};

// `n_trees` trees, tree t of depth depths[t % depths.size()]. K > 1: multiclass, trees cycling
// over the classes, every `vector_every`-th tree (if > 0) a vector tree (tree_output::All).
Pair make_pair(uint64_t seed, size_t n_trees, const std::vector<uint32_t>& depths, unsigned kinds, size_t K,
               size_t vector_every) {
    std::mt19937_64 rng(seed);
    Pair p;
    for (lignum::ir::Forest* f : {&p.obl, &p.full}) {
        f->n_features = kFeatures;
        if (K > 1) {
            for (size_t k = 0; k < K; k++) f->base_scores.push_back(0.05 * static_cast<double>(k) - 0.1);
            f->transform = lignum::transform::Softmax;
        } else {
            f->base_score = 0.25;
            f->transform = lignum::transform::Sigmoid;
        }
        f->quantizers.assign(kFeatures, lignum::FeatureQuantizer{-4.0, 5000.0});
        f->quantizer_constant.assign(kFeatures, 0);
        f->quantizer_knots.resize(kFeatures);
        f->quantizer_knots[1] = {-3.0, -1.0, 0.0, 0.5, 3.0};
        f->ctr_tables.push_back(ctr_table(7, 0.35f, {{1U, 0.8f}, {2U, 0.1f}, {3U, 0.55f}}));
        f->ctr_tables.push_back(ctr_table(7, 0.5f, {{4U, 0.25f}, {5U, 0.95f}}));
    }
    std::uniform_real_distribution<double> value(-0.5, 0.5);
    for (size_t t = 0; t < n_trees; t++) {
        const uint32_t depth = depths[t % depths.size()];
        const bool vector_tree = K > 1 && vector_every > 0 && t % vector_every == 0;
        const size_t width = vector_tree ? K : 1;
        lignum::ir::Tree ot;
        for (uint32_t lv = 0; lv < depth; lv++) ot.levels.push_back(random_split(rng, kinds));
        ot.leaves.resize((size_t{1} << depth) * width);
        for (double& v : ot.leaves) v = value(rng);

        // Heap layout: node i's children 2i + 1 and 2i + 2, level d is nodes 2^d - 1 .. 2^(d+1) - 2,
        // then the leaves in index order (right at level d = bit depth - 1 - d).
        lignum::ir::Tree ft;
        const uint32_t n_int = (1U << depth) - 1U;
        for (uint32_t id = 0; id < n_int; id++) {
            uint32_t lv = 0;
            while ((2U << lv) - 1U <= id) lv++;
            lignum::ir::Node n = ot.levels[lv];
            n.left = 2U * id + 1U;
            n.right = 2U * id + 2U;
            ft.nodes.push_back(std::move(n));
        }
        for (uint32_t l = 0; l < (1U << depth); l++) {
            lignum::ir::Node leaf;
            if (vector_tree) leaf.values.assign(ot.leaves.begin() + l * width, ot.leaves.begin() + (l + 1) * width);
            else             leaf.value = ot.leaves[l];
            ft.nodes.push_back(std::move(leaf));
        }
        p.obl.trees.push_back(std::move(ot));
        p.full.trees.push_back(std::move(ft));
        if (K > 1) {
            const uint16_t out = vector_tree ? lignum::tree_output::All : static_cast<uint16_t>(t % K);
            p.obl.tree_outputs.push_back(out);
            p.full.tree_outputs.push_back(out);
        }
    }
    return p;
}

std::vector<double> rows(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    static constexpr double kOnThresholds[] = {-1.5, -0.5, -0.25, 0.0, 0.3, 0.75, 1.2, 2.5};
    std::vector<double> X(n * kFeatures);
    for (size_t i = 0; i < n; i++) {
        double* r = &X[i * kFeatures];
        for (uint32_t j = 0; j < 5; j++) {
            const auto u = rng() % 12;
            r[j] = u == 0 ? kNan : u == 1 ? kOnThresholds[rng() % 8] : u == 2 ? kInf : std::normal_distribution<double>(0.0, 2.0)(rng);
        }
        for (uint32_t j = 5; j < 7; j++) r[j] = rng() % 10 == 0 ? kNan : static_cast<double>(rng() % 210);
        r[7] = rng() % 7 == 0 ? kNan : static_cast<double>(rng() % 6);
    }
    return X;
}

struct RowMajorColumns : lignum::ColumnSource {
    const double* X = nullptr;
    void read(size_t column, size_t begin, size_t count, double* dst) const override {
        for (size_t i = 0; i < count; i++) dst[i] = X[(begin + i) * kFeatures + column];
    }
};

void expect_same(const std::vector<double>& a, const std::vector<double>& b, const std::string& what) {
    ASSERT_EQ(a.size(), b.size()) << what;
    for (size_t i = 0; i < a.size(); i++) {
        ASSERT_EQ(std::bit_cast<uint64_t>(a[i]), std::bit_cast<uint64_t>(b[i])) << what << " at " << i;
    }
}

// Every way of predicting `m` equals the complete forest on the KNode walk.
void expect_predicts_as(const lignum::Model& m, const lignum::Model& ref, const std::string& tag) {
    const size_t K = ref.n_outputs;
    for (size_t n : {size_t{1}, size_t{3}, size_t{4}, size_t{9}, size_t{137}, size_t{300}}) {
        const auto X = rows(n, 1000 + n);
        for (bool raw : {true, false}) {
            std::vector<double> want(n * K), got(n * K);
            if (raw) ref.predict_raw(X.data(), n, kFeatures, want.data(), 1);
            else     ref.predict(X.data(), n, kFeatures, want.data(), 1);
            for (int threads : {1, 4}) {
                std::fill(got.begin(), got.end(), 0.0);
                if (raw) m.predict_raw(X.data(), n, kFeatures, got.data(), threads);
                else     m.predict(X.data(), n, kFeatures, got.data(), threads);
                expect_same(want, got, tag + " n=" + std::to_string(n) + " threads=" + std::to_string(threads));
                if (m.binned) {
                    RowMajorColumns cols;
                    cols.X = X.data();
                    std::fill(got.begin(), got.end(), 0.0);
                    lignum::predict_columns(m, cols, n, kFeatures, got.data(), raw, threads);
                    expect_same(want, got, tag + " columns n=" + std::to_string(n));
                }
            }
        }
    }
}

// The forest split after `first` trees (base scores in the first part only): raw scores chained
// with predict_raw_from equal the whole forest's.
void expect_ranges_chain(const lignum::ir::Forest& obl, const lignum::Model& ref, size_t first) {
    lignum::ir::Forest a = obl, b = obl;
    a.trees.resize(first);
    b.trees.erase(b.trees.begin(), b.trees.begin() + static_cast<std::ptrdiff_t>(first));
    if (!obl.tree_outputs.empty()) {
        a.tree_outputs.resize(first);
        b.tree_outputs.erase(b.tree_outputs.begin(), b.tree_outputs.begin() + static_cast<std::ptrdiff_t>(first));
    }
    b.base_score = 0.0;
    std::fill(b.base_scores.begin(), b.base_scores.end(), 0.0);
    const auto ma = lignum::build_model(a), mb = lignum::build_model(std::move(b));
    const size_t n = 77, K = ref.n_outputs;
    const auto X = rows(n, 5);
    std::vector<double> want(n * K), got(n * K);
    ref.predict_raw(X.data(), n, kFeatures, want.data(), 1);
    ma.predict_raw(X.data(), n, kFeatures, got.data(), 2);
    mb.predict_raw_from(X.data(), n, kFeatures, got.data(), 2);
    expect_same(want, got, "ranges");
}

// Built straight into the symmetric kernel: no KNodes, predictions as the complete forest.
void check_direct(const Pair& p, const std::string& tag) {
    const auto ref = lignum::build_model(p.full, false);
    const auto full_binned = lignum::build_model(p.full, true);
    const auto direct = lignum::build_model(p.obl, true);
    ASSERT_TRUE(direct.symmetric_only) << tag;
    ASSERT_NE(direct.binned, nullptr);
    ASSERT_NE(direct.binned->sym, nullptr);
    EXPECT_EQ(direct.k_nodes, nullptr);
    EXPECT_EQ(direct.n_nodes, 0U);
    EXPECT_EQ(direct.n_trees(), ref.n_trees());
    EXPECT_EQ(direct.total_leaves(), ref.total_leaves());
    EXPECT_EQ(direct.n_features, ref.n_features);
    EXPECT_EQ(direct.binned->sym->leaves, direct.leaf_values);  // one leaf table
    EXPECT_EQ(direct.n_leaves, ref.n_leaves);
    expect_predicts_as(direct, ref, tag + " direct");
    expect_predicts_as(full_binned, ref, tag + " complete binned");

    lignum::ir::Forest moved = p.obl;
    const auto from_moved = lignum::build_model(std::move(moved), true);
    EXPECT_TRUE(from_moved.symmetric_only);
    for (const auto& t : moved.trees) EXPECT_TRUE(t.leaves.empty());  // released while copied
    expect_predicts_as(from_moved, ref, tag + " moved");
    expect_ranges_chain(p.obl, ref, p.obl.trees.size() / 3);

    // No KNodes: no .bin file and no compiled mode.
    const auto path = (std::filesystem::temp_directory_path() / ("lignum_oblivious_" + tag + ".bin")).string();
    EXPECT_THROW(direct.save(path), std::logic_error);
    EXPECT_FALSE(std::filesystem::exists(path));
    lignum::CompileOptions o;
    o.cache_dir = (std::filesystem::temp_directory_path() / ("lignum_oblivious_" + tag)).string();
    EXPECT_THROW(lignum::compile_forest(direct, o, nullptr), std::logic_error);
}

// Not built straight into the symmetric kernel: the oblivious trees become complete trees.
void check_expanded(const lignum::ir::Forest& obl, const lignum::ir::Forest& full, bool binned, const std::string& tag) {
    const auto ref = lignum::build_model(full, false);
    const auto want = lignum::build_model(full, binned);
    const auto got = lignum::build_model(obl, binned);
    EXPECT_FALSE(got.symmetric_only) << tag;
    EXPECT_EQ(got.n_nodes, want.n_nodes) << tag;
    EXPECT_EQ(got.binned != nullptr, want.binned != nullptr) << tag;
    EXPECT_EQ(got.binned && got.binned->sym, want.binned && want.binned->sym) << tag;
    EXPECT_EQ(got.total_leaves(), ref.total_leaves());
    expect_predicts_as(got, ref, tag);
    lignum::ir::Forest moved = obl;
    expect_predicts_as(lignum::build_model(std::move(moved), binned), ref, tag + " moved");
}

} // namespace

TEST(ObliviousBuild, AxisTreesSingleOutput) {
    check_direct(make_pair(1, 40, {6, 2, 8}, Numeric, 1, 0), "axis");
}

TEST(ObliviousBuild, EverySplitKindSingleOutput) {
    check_direct(make_pair(2, 60, {5, 7, 3, 10}, Numeric | Categorical | Oblique | Ctr, 1, 0), "all_kinds");
}

TEST(ObliviousBuild, AxisCategoricalCtrWithoutOblique) {
    check_direct(make_pair(3, 50, {4, 6}, Numeric | Categorical | Ctr, 1, 0), "no_oblique");
}

TEST(ObliviousBuild, PerClassTrees) {
    check_direct(make_pair(4, 45, {6, 5}, Numeric | Categorical | Oblique | Ctr, 3, 0), "per_class");
}

TEST(ObliviousBuild, VectorTreesSharedRounds) {
    check_direct(make_pair(5, 30, {8, 6, 7}, Numeric | Oblique, 6, 1), "vector");
    check_direct(make_pair(6, 25, {4}, Numeric | Categorical | Oblique | Ctr, 11, 1), "vector_k11");
}

TEST(ObliviousBuild, VectorAndSingleOutputTreesMixed) {
    check_direct(make_pair(7, 40, {5, 1, 0, 6}, Numeric | Categorical | Oblique | Ctr, 4, 3), "vector_mixed");
}

TEST(ObliviousBuild, ShallowTreesAmongDeepOnes) {
    check_direct(make_pair(8, 30, {0, 1, 2, 9}, Numeric | Oblique, 1, 0), "shallow");
}

TEST(ObliviousBuild, ExpandedWhenNotSymmetricKernel) {
    // Deeper than the symmetric kernel takes.
    auto deep = make_pair(9, 6, {11, 4}, Numeric | Categorical, 1, 0);
    check_expanded(deep.obl, deep.full, true, "depth11");
    // No tree of depth 2 or more: detect_symmetric_forest declines such forests too.
    auto flat = make_pair(10, 12, {0, 1}, Numeric | Oblique, 3, 0);
    check_expanded(flat.obl, flat.full, true, "flat");
    // Without the binned kernel.
    auto plain = make_pair(11, 10, {5, 3}, Numeric | Categorical | Oblique | Ctr, 4, 2);
    check_expanded(plain.obl, plain.full, false, "unbinned");
    // Oblivious trees next to a complete one.
    auto mixed = make_pair(12, 10, {5, 3}, Numeric | Oblique, 1, 0);
    mixed.obl.trees[4] = mixed.full.trees[4];
    check_expanded(mixed.obl, mixed.full, true, "mixed_forms");
    // Too many code columns for the symmetric kernel (> 0x8000): declined after the direct
    // build was tried, also when the forest's leaves were already released.
    Pair wide;
    for (lignum::ir::Forest* f : {&wide.obl, &wide.full}) {
        f->n_features = 0x8001;
        f->base_score = 0.1;
    }
    for (uint32_t t = 0; t < 0x8001 / 2 + 1; t++) {
        lignum::ir::Tree ot;
        for (uint32_t lv = 0; lv < 2; lv++) {
            lignum::ir::Node n;
            n.kind = lignum::ir::Node::Kind::Numeric;
            n.feature = std::min<uint32_t>(2 * t + lv, 0x8000);
            n.value = 0.5;
            ot.levels.push_back(n);
        }
        ot.leaves = {0.1 * t, -0.2, 0.3, -0.4 * t};
        lignum::ir::Tree ft;
        ft.nodes.resize(7);
        for (uint32_t id = 0; id < 3; id++) {
            ft.nodes[id] = ot.levels[id == 0 ? 0 : 1];
            ft.nodes[id].left = 2 * id + 1;
            ft.nodes[id].right = 2 * id + 2;
        }
        for (uint32_t l = 0; l < 4; l++) ft.nodes[3 + l].value = ot.leaves[l];
        wide.obl.trees.push_back(std::move(ot));
        wide.full.trees.push_back(std::move(ft));
    }
    const auto got = lignum::build_model(wide.obl, true);
    EXPECT_FALSE(got.symmetric_only);
    lignum::ir::Forest moved = wide.obl;
    const auto got_moved = lignum::build_model(std::move(moved), true);
    EXPECT_FALSE(got_moved.symmetric_only);
    const auto ref = lignum::build_model(wide.full, false);
    std::vector<double> X(3 * 0x8001);
    for (size_t i = 0; i < X.size(); i++) X[i] = (i % 5 == 0) ? kNan : static_cast<double>(i % 3) * 0.4;
    std::vector<double> a(3), b(3), c(3);
    ref.predict(X.data(), 3, 0x8001, a.data(), 1);
    got.predict(X.data(), 3, 0x8001, b.data(), 1);
    got_moved.predict(X.data(), 3, 0x8001, c.data(), 1);
    expect_same(a, b, "wide");
    expect_same(a, c, "wide moved");
}

TEST(ObliviousBuild, InvalidObliviousTreesAreRejected) {
    const auto p = make_pair(14, 4, {3}, Numeric | Categorical | Oblique | Ctr, 3, 2);
    auto broken = [&](auto&& change) {
        lignum::ir::Forest f = p.obl;
        change(f);
        return f;
    };
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[1].leaves.pop_back(); })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[0].leaves.push_back(0.0); })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[1].leaves[2] = kNan; })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[2].leaves[0] = kInf; })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[1].levels[1] = lignum::ir::Node{}; })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) {
        f.trees[1].levels[0].kind = lignum::ir::Node::Kind::Numeric;
        f.trees[1].levels[0].feature = kFeatures;
    })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([&](auto& f) { f.trees[1].nodes = p.full.trees[1].nodes; })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[1].levels.clear(); f.trees[1].leaves.clear(); })),
                 std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) {
        f.trees[1].levels.resize(25, f.trees[1].levels[0]);  // deeper than 24 levels
    })), std::invalid_argument);
    EXPECT_THROW(lignum::build_model(broken([](auto& f) {
        f.trees[0].levels[0].kind = lignum::ir::Node::Kind::Oblique;
        f.trees[0].levels[0].oblique.k = 2;
        f.trees[0].levels[0].oblique.features[0] = f.trees[0].levels[0].oblique.features[2] = 1;
        f.trees[0].levels[0].oblique.features[1] = 2;
        f.trees[0].levels[0].oblique.weights[0] = 3;
        f.trees[0].levels[0].oblique.weights[2] = 0;
        f.quantizers.clear();
        f.quantizer_constant.clear();
    })), std::invalid_argument);
    for (bool binned : {true, false}) {
        EXPECT_THROW(lignum::build_model(broken([](auto& f) { f.trees[3].leaves.resize(8 * 3 + 1); }), binned),
                     std::invalid_argument);
    }
}

// The symmetric kernel of complete trees reads its leaves from the model's leaf table, and copies
// them only when a tree's leaves are not in leaf order there.
TEST(ObliviousBuild, SymmetricForestSharesTheLeafTable) {
    const auto p = make_pair(15, 20, {6, 4}, Numeric | Oblique, 5, 2);
    const auto m = lignum::build_model(p.full, true);
    ASSERT_NE(m.binned, nullptr);
    ASSERT_NE(m.binned->sym, nullptr);
    EXPECT_EQ(m.binned->sym->leaves, m.leaf_values);
    EXPECT_TRUE(m.binned->sym->own_leaves.empty());

    // Tree 0 (a vector tree, depth 6) with its leaves stored in reverse order.
    const size_t K = 5, n0 = 64;
    auto data = std::make_shared<lignum::VectorData>(*std::dynamic_pointer_cast<const lignum::VectorData>(m.data));
    for (size_t l = 0; l < n0; l++) {
        for (size_t k = 0; k < K; k++) data->leaf_values[l * K + k] = m.leaf_values[(n0 - 1 - l) * K + k];
    }
    for (lignum::KNode& kn : data->k_nodes) {
        for (int32_t& c : kn.children) {
            if (c >= 0) continue;
            const auto at = static_cast<size_t>(-(c + 1));
            if (at < n0 * K) c = -static_cast<int32_t>((n0 - 1 - at / K) * K + 1);
        }
    }
    lignum::Model reversed = m;
    reversed.data = data;
    reversed.k_nodes = data->k_nodes.data();
    reversed.leaf_values = data->leaf_values.data();
    reversed.binned = lignum::build_binned(reversed);
    ASSERT_NE(reversed.binned, nullptr);
    ASSERT_NE(reversed.binned->sym, nullptr);
    EXPECT_EQ(reversed.binned->sym->own_leaves.size(), m.n_leaves);
    EXPECT_EQ(reversed.binned->sym->leaves, reversed.binned->sym->own_leaves.data());
    const auto ref = lignum::build_model(p.full, false);
    expect_predicts_as(reversed, ref, "reversed leaves");

    // The leaf table outlives the model that made the symmetric forest.
    std::shared_ptr<const lignum::BinnedForest> kept;
    {
        const auto tmp = lignum::build_model(p.full, true);
        kept = tmp.binned;
    }
    lignum::Model view = ref;
    view.binned = kept;
    view.data = nullptr;  // only `kept` holds the leaves now
    const auto X = rows(40, 9);
    std::vector<double> a(40 * K), b(40 * K);
    ref.predict(X.data(), 40, kFeatures, a.data(), 1);
    view.predict(X.data(), 40, kFeatures, b.data(), 1);
    expect_same(a, b, "kept alive");
}
