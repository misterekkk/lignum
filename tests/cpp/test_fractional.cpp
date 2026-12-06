// Routes of absent categorical codes (ir::Node::absent, miter's MITER_EXP_CATROUTE; src/fractional.hpp).
// A row whose code is absent at a categorical split goes down both children and gets the mixture
// absent_left * left + (1 - absent_left) * right. Checked against an independent reference: every
// split's direction comes from a one-split model of that split (the kernels' own semantics), the
// recursion and the sums are written out here. Rows without an absent code on any path predict bit
// for bit as the same forest without routes. Every prediction path (interpreter, binned, direct
// symmetric kernel, columns, ranges chained with predict_raw_from, compiled, 1 and 4 threads) gives
// the same bits.
#include <lignum/build.hpp>
#include <lignum/columns.hpp>
#include <lignum/lignum.hpp>

#include "compiled.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
// Columns: 0..4 numeric (oblique inputs), 5 and 6 categorical codes, 7 the hash column of a CTR.
constexpr uint32_t kFeatures = 8;
// More CTR tables than columns: a Ctr split's feature (a table index) is not a column.
constexpr uint32_t kCtrTables = 12;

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

// A split: numeric, oblique or CTR, or (half the time) categorical with absent codes.
lignum::ir::Node random_split(std::mt19937_64& rng) {
    lignum::ir::Node n;
    n.default_right = rng() % 2 == 0;
    const auto kind = rng() % 6;
    if (kind <= 2) {
        n.kind = lignum::ir::Node::Kind::Categorical;
        n.feature = 5 + static_cast<uint32_t>(rng() % 2);
        const uint32_t span = rng() % 4 == 0 ? 150 : 12;  // some sets above 64 codes
        for (uint32_t c = 0; c < span; c++) {
            const auto u = rng() % 6;
            if (u <= 1) n.categories.push_back(c);
            else if (u == 2) n.absent.push_back(c);  // never seen where the split was chosen
        }
        if (rng() % 5 == 0) n.absent.clear();  // a split without routes among ones with routes
        static constexpr double kLeft[] = {0.0, 1.0, 0.5, 0.125, 0.8125, 0.3};
        n.absent_left = rng() % 3 == 0 ? kLeft[rng() % 6] : std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    } else if (kind == 3) {
        static constexpr double kThresholds[] = {-1.5, -0.5, 0.0, 0.3, 1.2};
        n.kind = lignum::ir::Node::Kind::Numeric;
        n.feature = static_cast<uint32_t>(rng() % 5);
        n.value = kThresholds[rng() % 5];
    } else if (kind == 4) {
        n.kind = lignum::ir::Node::Kind::Oblique;
        n.oblique.k = 2;
        n.oblique.features[0] = static_cast<uint32_t>(rng() % 5);
        n.oblique.features[1] = static_cast<uint32_t>(rng() % 5);
        n.oblique.features[2] = n.oblique.features[0];
        n.oblique.weights[0] = static_cast<int16_t>(1 + rng() % 300);
        n.oblique.weights[1] = static_cast<int16_t>(static_cast<int>(rng() % 600) - 300);
        n.oblique.threshold = static_cast<int32_t>(rng() % 200000) - 100000;
    } else {
        n.kind = lignum::ir::Node::Kind::Ctr;
        n.feature = static_cast<uint32_t>(rng() % kCtrTables);  // a table index, may exceed the columns
        n.value = static_cast<double>(static_cast<float>(0.2 + 0.1 * static_cast<double>(rng() % 6)));
    }
    return n;
}

struct Spec {
    uint64_t seed = 1;
    size_t n_trees = 20;
    std::vector<uint32_t> depths = {3, 5};
    size_t K = 1;              // outputs
    size_t vector_every = 0;   // K > 1: every vector_every-th tree a vector tree (0: none)
    bool oblivious = false;    // levels / leaves (else complete trees)
    bool irregular = false;    // complete trees: unbalanced (a leaf may stand at any depth)
    uint8_t transform = lignum::transform::Identity;
};

lignum::ir::Forest base_forest(const Spec& s) {
    lignum::ir::Forest f;
    f.n_features = kFeatures;
    if (s.K > 1) {
        for (size_t k = 0; k < s.K; k++) f.base_scores.push_back(0.05 * static_cast<double>(k) - 0.1);
    } else {
        f.base_score = 0.25;
    }
    f.transform = s.transform;
    f.quantizers.assign(kFeatures, lignum::FeatureQuantizer{-4.0, 5000.0});
    f.quantizer_constant.assign(kFeatures, 0);
    f.quantizer_knots.resize(kFeatures);
    for (uint32_t i = 0; i < kCtrTables; i++) {
        const float d = 0.05f * static_cast<float>(i);
        f.ctr_tables.push_back(ctr_table(7, 0.35f + d, {{1U, 0.8f - d}, {2U, 0.1f + d}, {3U, 0.55f}}));
    }
    return f;
}

// Complete tree below node `id` (appended to `t`); returns the node's index.
uint32_t grow(std::mt19937_64& rng, lignum::ir::Tree& t, uint32_t depth, bool irregular, size_t width) {
    const auto id = static_cast<uint32_t>(t.nodes.size());
    t.nodes.emplace_back();
    std::uniform_real_distribution<double> value(-0.5, 0.5);
    if (depth == 0 || (irregular && rng() % 4 == 0)) {
        lignum::ir::Node& leaf = t.nodes[id];
        if (width > 1) {
            for (size_t k = 0; k < width; k++) leaf.values.push_back(value(rng));
        } else {
            leaf.value = value(rng);
        }
        return id;
    }
    t.nodes[id] = random_split(rng);
    const uint32_t l = grow(rng, t, depth - 1, irregular, width);
    const uint32_t r = grow(rng, t, depth - 1, irregular, width);
    t.nodes[id].left = l;
    t.nodes[id].right = r;
    return id;
}

lignum::ir::Forest make_forest(const Spec& s) {
    std::mt19937_64 rng(s.seed);
    lignum::ir::Forest f = base_forest(s);
    std::uniform_real_distribution<double> value(-0.5, 0.5);
    for (size_t t = 0; t < s.n_trees; t++) {
        const uint32_t depth = s.depths[t % s.depths.size()];
        const bool vector_tree = s.K > 1 && s.vector_every > 0 && t % s.vector_every == 0;
        const size_t width = vector_tree ? s.K : 1;
        lignum::ir::Tree tree;
        if (s.oblivious) {
            for (uint32_t lv = 0; lv < depth; lv++) tree.levels.push_back(random_split(rng));
            tree.leaves.resize((size_t{1} << depth) * width);
            for (double& v : tree.leaves) v = value(rng);
        } else {
            grow(rng, tree, depth, s.irregular, width);
        }
        f.trees.push_back(std::move(tree));
        if (s.K > 1) f.tree_outputs.push_back(vector_tree ? lignum::tree_output::All : static_cast<uint16_t>(t % s.K));
    }
    return f;
}

lignum::ir::Forest without_routes(lignum::ir::Forest f) {
    for (auto& t : f.trees) {
        for (auto& n : t.nodes) n.absent.clear();
        for (auto& n : t.levels) n.absent.clear();
    }
    return f;
}

// Rows with codes absent at many splits, NaN, negative and out-of-range codes.
std::vector<double> rows(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::vector<double> X(n * kFeatures);
    for (size_t i = 0; i < n; i++) {
        double* r = &X[i * kFeatures];
        for (uint32_t j = 0; j < 5; j++) r[j] = rng() % 12 == 0 ? kNan : std::normal_distribution<double>(0.0, 2.0)(rng);
        for (uint32_t j = 5; j < 7; j++) {
            const auto u = rng() % 20;
            r[j] = u == 0 ? kNan : u == 1 ? -3.0 : u == 2 ? 4.0e9 : u <= 4 ? static_cast<double>(rng() % 160)
                                                                           : static_cast<double>(rng() % 12);
        }
        r[7] = rng() % 7 == 0 ? kNan : static_cast<double>(rng() % 6);
    }
    return X;
}

// w * a + (1 - w) * b rounded term by term, as the library computes it (built with
// -ffp-contract=off): separate statements, so the test's own build fuses no multiply-add.
double mix(double w, double a, double b) {
    const double left = w * a;
    const double right = (1.0 - w) * b;
    return left + right;
}

// The reference: each split's direction from a one-split model of it (left leaf 0, right leaf 1).
struct Reference {
    const lignum::ir::Forest& f;
    std::map<std::pair<size_t, size_t>, lignum::Model> stumps;  // (tree, node or level)

    explicit Reference(const lignum::ir::Forest& forest) : f(forest) {
        for (size_t t = 0; t < f.trees.size(); t++) {
            const auto& tree = f.trees[t];
            const auto& splits = tree.nodes.empty() ? tree.levels : tree.nodes;
            for (size_t i = 0; i < splits.size(); i++) {
                if (splits[i].kind == lignum::ir::Node::Kind::Leaf) continue;
                lignum::ir::Forest one = f;
                one.trees.clear();
                one.tree_outputs.clear();
                one.base_scores.clear();
                one.base_score = 0.0;
                one.transform = lignum::transform::Identity;
                lignum::ir::Tree st;
                st.nodes.resize(3);
                st.nodes[0] = splits[i];
                st.nodes[0].absent.clear();
                st.nodes[0].left = 1;
                st.nodes[0].right = 2;
                st.nodes[2].value = 1.0;
                one.trees.push_back(std::move(st));
                stumps.emplace(std::make_pair(t, i), lignum::build_model(one, false));
            }
        }
    }

    // 0 left, 1 right, 2 both (absent code).
    int dir(size_t t, size_t i, const lignum::ir::Node& n, const double* row) const {
        if (n.kind == lignum::ir::Node::Kind::Categorical) {
            const double x = row[n.feature];
            if (x > -1.0 && x < 2147483648.0 &&
                std::find(n.absent.begin(), n.absent.end(), static_cast<uint32_t>(x)) != n.absent.end()) {
                return 2;
            }
        }
        double out = 0.0;
        stumps.at({t, i}).predict_raw(row, 1, kFeatures, &out, 1);
        return out == 0.0 ? 0 : 1;
    }

    double full(size_t t, uint32_t i, size_t k, const double* row) const {
        const auto& n = f.trees[t].nodes[i];
        if (n.kind == lignum::ir::Node::Kind::Leaf) return n.values.empty() ? n.value : n.values[k];
        const int d = dir(t, i, n, row);
        if (d == 2) return mix(n.absent_left, full(t, n.left, k, row), full(t, n.right, k, row));
        return full(t, d == 0 ? n.left : n.right, k, row);
    }

    double levels(size_t t, size_t lv, size_t leaf, size_t width, size_t k, const double* row) const {
        const auto& tree = f.trees[t];
        if (lv == tree.levels.size()) return tree.leaves[leaf * width + k];
        const auto& n = tree.levels[lv];
        const int d = dir(t, lv, n, row);
        if (d == 2) {
            return mix(n.absent_left, levels(t, lv + 1, leaf << 1, width, k, row),
                       levels(t, lv + 1, (leaf << 1) | 1, width, k, row));
        }
        return levels(t, lv + 1, (leaf << 1) | static_cast<size_t>(d), width, k, row);
    }

    // Raw scores: start values, then the trees in model order.
    void raw(const double* row, double* dst, bool add_base) const {
        const size_t K = f.base_scores.empty() ? 1 : f.base_scores.size();
        if (add_base) {
            for (size_t k = 0; k < K; k++) dst[k] = K > 1 ? f.base_scores[k] : f.base_score;
        }
        for (size_t t = 0; t < f.trees.size(); t++) {
            const bool all = K > 1 && f.tree_outputs[t] == lignum::tree_output::All;
            const size_t width = all ? K : 1;
            const size_t out = (K > 1 && !all) ? f.tree_outputs[t] : 0;
            const auto& tree = f.trees[t];
            for (size_t k = 0; k < width; k++) {
                const double v = tree.nodes.empty() ? levels(t, 0, 0, width, k, row) : full(t, 0, k, row);
                dst[all ? k : out] += v;
            }
        }
    }

    // Whether some split on some path of the row sees an absent code (conservatively: any split).
    bool exposed(const double* row) const {
        for (const auto& tree : f.trees) {
            for (const auto* list : {&tree.nodes, &tree.levels}) {
                for (const auto& n : *list) {
                    if (n.kind != lignum::ir::Node::Kind::Categorical) continue;
                    const double x = row[n.feature];
                    if (x > -1.0 && x < 2147483648.0 &&
                        std::find(n.absent.begin(), n.absent.end(), static_cast<uint32_t>(x)) != n.absent.end()) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
};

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

void transform_rows(uint8_t tr, size_t K, std::vector<double>& v) {
    for (size_t i = 0; i < v.size() / K; i++) {
        double* r = &v[i * K];
        if (tr == lignum::transform::Sigmoid) r[0] = 1.0 / (1.0 + std::exp(-r[0]));
        else if (tr == lignum::transform::Exp) r[0] = std::exp(r[0]);
        else if (tr == lignum::transform::Log1pExp) r[0] = std::log1p(std::exp(r[0]));
        else if (tr == lignum::transform::Softmax) {
            const double mx = *std::max_element(r, r + K);
            double s = 0.0;
            for (size_t k = 0; k < K; k++) s += std::exp(r[k] - mx);
            for (size_t k = 0; k < K; k++) r[k] = std::exp(r[k] - mx) / s;
        }
    }
}

// Every path of `m` against the reference (raw scores bit for bit; transformed within 1e-12),
// and the rows without an absent code bit for bit as the forest without routes.
void check_model(const lignum::Model& m, const lignum::ir::Forest& f, const std::string& tag) {
    ASSERT_NE(m.fractional, nullptr) << tag;
    const Reference ref(f);
    const auto plain = lignum::build_model(without_routes(f), m.binned != nullptr);
    EXPECT_EQ(plain.fractional, nullptr);
    const size_t K = m.n_outputs;
    for (size_t n : {size_t{1}, size_t{5}, size_t{64}, size_t{301}}) {
        const auto X = rows(n, 900 + n);
        std::vector<double> want(n * K), base(n * K), got(n * K);
        size_t n_exposed = 0;
        for (size_t i = 0; i < n; i++) {
            ref.raw(&X[i * kFeatures], &want[i * K], true);
            n_exposed += ref.exposed(&X[i * kFeatures]) ? 1 : 0;
        }
        if (n >= 64) EXPECT_GT(n_exposed, n / 4) << tag;
        plain.predict_raw(X.data(), n, kFeatures, base.data(), 1);
        for (int threads : {1, 4}) {
            m.predict_raw(X.data(), n, kFeatures, got.data(), threads);
            for (size_t i = 0; i < n; i++) {
                const bool exp_row = ref.exposed(&X[i * kFeatures]);
                for (size_t k = 0; k < K; k++) {
                    // Rows with an absent code: the recursion; others: the kernels unchanged.
                    const double w = exp_row ? want[i * K + k] : base[i * K + k];
                    ASSERT_EQ(std::bit_cast<uint64_t>(w), std::bit_cast<uint64_t>(got[i * K + k]))
                        << tag << " n=" << n << " row " << i << " output " << k << " exposed " << exp_row;
                    if (!exp_row) {
                        ASSERT_NEAR(want[i * K + k], got[i * K + k], 1e-12) << tag;
                    }
                }
            }
            const std::vector<double> raw = got;
            if (m.binned) {
                RowMajorColumns cols;
                cols.X = X.data();
                std::fill(got.begin(), got.end(), -7.0);
                lignum::predict_columns(m, cols, n, kFeatures, got.data(), true, threads);
                expect_same(raw, got, tag + " columns raw");
            }
            std::vector<double> prob(n * K), want_prob = raw;
            m.predict(X.data(), n, kFeatures, prob.data(), threads);
            transform_rows(m.transform, K, want_prob);
            for (size_t i = 0; i < prob.size(); i++) ASSERT_NEAR(prob[i], want_prob[i], 1e-12) << tag << " transform";
            if (m.binned) {
                RowMajorColumns cols;
                cols.X = X.data();
                std::vector<double> pc(n * K);
                lignum::predict_columns(m, cols, n, kFeatures, pc.data(), false, threads);
                expect_same(prob, pc, tag + " columns");
            }
        }
    }
}

// Ranges of trees chained with predict_raw_from give the whole forest's raw scores.
void check_ranges(const lignum::ir::Forest& f, const lignum::Model& whole, bool binned, size_t first) {
    lignum::ir::Forest a = f, b = f;
    a.trees.resize(first);
    b.trees.erase(b.trees.begin(), b.trees.begin() + static_cast<std::ptrdiff_t>(first));
    if (!f.tree_outputs.empty()) {
        a.tree_outputs.resize(first);
        b.tree_outputs.erase(b.tree_outputs.begin(), b.tree_outputs.begin() + static_cast<std::ptrdiff_t>(first));
    }
    b.base_score = 0.0;
    std::fill(b.base_scores.begin(), b.base_scores.end(), 0.0);
    const auto ma = lignum::build_model(a, binned), mb = lignum::build_model(std::move(b), binned);
    const size_t n = 157, K = whole.n_outputs;
    const auto X = rows(n, 5);
    std::vector<double> want(n * K), got(n * K);
    whole.predict_raw(X.data(), n, kFeatures, want.data(), 1);
    ma.predict_raw(X.data(), n, kFeatures, got.data(), 2);
    mb.predict_raw_from(X.data(), n, kFeatures, got.data(), 2);
    expect_same(want, got, "ranges");
}

void check_forest(const Spec& s, const std::string& tag) {
    const lignum::ir::Forest f = make_forest(s);
    for (bool binned : {false, true}) {
        const auto m = lignum::build_model(f, binned);
        const std::string t = tag + (binned ? " binned" : " interp");
        check_model(m, f, t);
        check_ranges(f, m, binned, f.trees.size() / 3);
        // Not in the binary format yet: save refuses.
        const auto path = (std::filesystem::temp_directory_path() / ("lignum_fractional_" + tag + ".bin")).string();
        EXPECT_THROW(m.save(path), std::logic_error) << t;
        EXPECT_FALSE(std::filesystem::exists(path));
    }
}

} // namespace

TEST(Fractional, CompleteTreesSingleOutput) {
    check_forest({.seed = 1, .n_trees = 25, .depths = {3, 5, 1}}, "complete");
    check_forest({.seed = 2, .n_trees = 20, .depths = {6, 2}, .irregular = true}, "irregular");
}

TEST(Fractional, ObliviousTreesSingleOutput) {
    Spec s{.seed = 3, .n_trees = 30, .depths = {4, 6, 2}, .oblivious = true, .transform = lignum::transform::Sigmoid};
    check_forest(s, "oblivious");
    // All oblivious, depth <= 10: built straight into the symmetric kernel.
    const auto f = make_forest(s);
    const auto direct = lignum::build_model(f, true);
    EXPECT_TRUE(direct.symmetric_only);
    check_model(direct, f, "direct");
}

TEST(Fractional, PerClassAndVectorTrees) {
    check_forest({.seed = 4, .n_trees = 24, .depths = {4, 3}, .K = 3, .transform = lignum::transform::Softmax},
                 "per_class");
    check_forest({.seed = 5, .n_trees = 18, .depths = {5, 3}, .K = 4, .vector_every = 1, .oblivious = true,
                  .transform = lignum::transform::Softmax},
                 "vector");
    check_forest({.seed = 6, .n_trees = 21, .depths = {3, 4}, .K = 5, .vector_every = 3, .irregular = true,
                  .transform = lignum::transform::Softmax},
                 "vector_mixed");
}

TEST(Fractional, OtherTransforms) {
    check_forest({.seed = 7, .n_trees = 12, .depths = {4}, .transform = lignum::transform::Exp}, "exp");
    check_forest({.seed = 8, .n_trees = 12, .depths = {4}, .oblivious = true, .transform = lignum::transform::Log1pExp},
                 "log1pexp");
}

TEST(Fractional, CompiledModeKeepsRoutes) {
    const lignum::ir::Forest f = make_forest({.seed = 9, .n_trees = 10, .depths = {4, 3}});
    lignum::Model m = lignum::build_model(f, true);
    lignum::CompileOptions o;
    o.cache_dir = (std::filesystem::temp_directory_path() / "lignum_fractional_compiled").string();
    o.jobs = 2;
    try {
        m.compiled = lignum::compile_forest(m, o, nullptr);
    } catch (const std::runtime_error& e) {
        GTEST_SKIP() << "no compiler: " << e.what();
    }
    check_model(m, f, "compiled");
}

TEST(Fractional, ForestsWithoutRoutesHaveNone) {
    lignum::ir::Forest f = without_routes(make_forest({.seed = 10, .n_trees = 5}));
    EXPECT_EQ(lignum::build_model(f, true).fractional, nullptr);
}

TEST(Fractional, InvalidRoutesAreRejected) {
    const lignum::ir::Forest good = make_forest({.seed = 11, .n_trees = 6, .depths = {3}});
    auto first_cat = [](lignum::ir::Forest& f) -> lignum::ir::Node& {
        for (auto& t : f.trees) {
            for (auto& n : t.nodes) {
                if (n.kind == lignum::ir::Node::Kind::Categorical && !n.absent.empty()) return n;
            }
        }
        throw std::logic_error("no categorical split with routes");
    };
    for (double w : {-0.25, 1.5, kNan}) {
        lignum::ir::Forest f = good;
        first_cat(f).absent_left = w;
        EXPECT_THROW(lignum::build_model(f, true), std::invalid_argument) << w;
    }
    {
        lignum::ir::Forest f = good;
        f.source = lignum::model_source::LightGBM;
        EXPECT_THROW(lignum::build_model(f, true), std::invalid_argument);
    }
    {
        lignum::ir::Forest f = good;
        for (auto& t : f.trees) {
            for (auto& n : t.nodes) {
                if (n.kind == lignum::ir::Node::Kind::Numeric) n.absent = {1U};
            }
        }
        EXPECT_THROW(lignum::build_model(f, true), std::invalid_argument);
    }
    {
        lignum::ir::Forest f = good;
        f.transform = lignum::transform::Argmax;
        EXPECT_THROW(lignum::build_model(f, true), std::invalid_argument);
    }
}
