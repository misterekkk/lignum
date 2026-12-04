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
#include <atomic>
#include <bit>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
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
    EXPECT_EQ(loaded.total_leaves(), binned.total_leaves());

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

TEST(PredictRawFrom, ConcurrentWithCompileAndDecompile) {
    const auto p = make_pair(24, 4, 18, 3, false, false, 3);
    auto m = lignum::build_model(p.vec, true);
    m.compiled_min_rows = 0;
    const auto ref = lignum::build_model(p.vec, false);

    lignum::CompileOptions opts;
    opts.cache_dir = (std::filesystem::temp_directory_path() / "lignum_test_vec_tsan").string();
    std::filesystem::remove_all(opts.cache_dir);
    auto compiled = lignum::compile_forest(m, opts, nullptr);
    ASSERT_NE(compiled, nullptr);

    const size_t n = 137;
    const size_t K = 4;
    const auto X = rows(n, 555);
    std::vector<double> init(n * K, 0.0);
    for (size_t i = 0; i < n; i++) {
        for (size_t c = 0; c < K; c++) init[i * K + c] = 0.1 * static_cast<double>(c + 1);
    }
    std::vector<double> want_rows = init;
    ref.predict_raw_from(X.data(), n, kFeatures, want_rows.data(), 1);

    std::atomic<bool> stop{false};
    std::thread compiler([&] {
        for (int iter = 0; !stop.load(std::memory_order_relaxed); iter++) {
            if (iter & 1) lignum::set_compiled(m, compiled);
            else          lignum::set_compiled(m, nullptr);
            std::this_thread::yield();
        }
    });
    std::vector<std::thread> readers;
    for (int tid = 0; tid < 4; tid++) {
        readers.emplace_back([&, tid] {
            const MatrixColumns cols(X.data(), kFeatures);
            std::vector<double> got(n * K);
            for (int iter = 0; iter < 150; iter++) {
                got = init;
                if ((iter + tid) & 1) {
                    m.predict_raw_from(X.data(), n, kFeatures, got.data(), 1);
                } else {
                    lignum::predict_columns_raw_from(m, cols, n, kFeatures, got.data(), 1);
                }
                expect_same(want_rows, got, "concurrent predict_raw_from");
            }
        });
    }
    for (auto& t : readers) t.join();
    stop.store(true, std::memory_order_relaxed);
    compiler.join();
    lignum::set_compiled(m, nullptr);
}

namespace {

template <typename T>
T bin_get(const std::vector<char>& b, size_t pos) {
    T v;
    std::memcpy(&v, b.data() + pos, sizeof(T));
    return v;
}

template <typename T>
void bin_put(std::vector<char>& b, size_t pos, T v) {
    std::memcpy(b.data() + pos, &v, sizeof(T));
}

size_t bin_align64(size_t n) { return (n + 63) & ~size_t{63}; }

struct BinLayout {
    size_t knodes = 0;
    size_t tree_outputs = 0;
    size_t extension = 0;
    size_t leaf_widths = 0;
    size_t binned_header = 0;
    size_t bnodes = 0;
    size_t broots = 0;
    size_t onodes = 0;
    uint64_t n_leaves = 0;

    explicit BinLayout(const std::vector<char>& b) {
        const uint64_t n_cat_words = bin_get<uint64_t>(b, 16);
        const uint64_t n_nodes = bin_get<uint64_t>(b, 24);
        const uint64_t n_offsets = bin_get<uint64_t>(b, 32);
        n_leaves = bin_get<uint64_t>(b, 40);
        const uint16_t n_outputs = bin_get<uint16_t>(b, 60);
        const uint64_t names_bytes = bin_get<uint64_t>(b, 64 + 24);
        const uint32_t objective_bytes = bin_get<uint32_t>(b, 64 + 40);
        const uint32_t categories_bytes = bin_get<uint32_t>(b, 64 + 44);

        size_t pos = 128 + bin_align64(names_bytes + objective_bytes + categories_bytes);
        knodes = pos;
        pos += bin_align64(n_nodes * 64) + bin_align64(n_offsets * 4) + bin_align64(n_leaves * 8) + bin_align64(n_offsets) +
               bin_align64(n_outputs * 8);
        tree_outputs = pos;
        if (n_outputs > 1 && n_offsets > 0) pos += bin_align64(n_offsets * 2);
        pos += bin_align64(n_cat_words * 4);
        extension = pos;
        const uint64_t n_lw = bin_get<uint64_t>(b, pos);
        const uint64_t n_oblique = bin_get<uint64_t>(b, pos + 8);
        const uint64_t n_quant = bin_get<uint64_t>(b, pos + 16);
        const uint64_t n_knots = bin_get<uint64_t>(b, pos + 24);
        const uint64_t n_ctr_tbl = bin_get<uint64_t>(b, pos + 32);
        const uint64_t n_ctr_keys = bin_get<uint64_t>(b, pos + 40);
        const uint64_t n_ctr_slots = bin_get<uint64_t>(b, pos + 48);
        const uint64_t n_ctr_vals = bin_get<uint64_t>(b, pos + 56);
        pos += 64;
        leaf_widths = pos;
        pos += bin_align64(n_lw * 2) + bin_align64(n_oblique * sizeof(lignum::ObliqueSplit)) +
               bin_align64(n_quant * sizeof(lignum::FeatureQuantizer)) + bin_align64(n_quant);
        if (n_knots > 0) pos += bin_align64((n_quant + 1) * 4) + bin_align64(n_knots * 8);
        if (n_ctr_tbl > 0) {
            pos += bin_align64(n_ctr_tbl * sizeof(lignum::CtrTableHeader)) + bin_align64(n_ctr_keys * 8) +
                   bin_align64(n_ctr_slots * 4) + bin_align64(n_ctr_vals * 4);
        }
        if ((static_cast<uint8_t>(b[11]) & 0x04) != 0) {
            binned_header = pos;
            const uint64_t bn = bin_get<uint64_t>(b, pos);
            const uint64_t bt = bin_get<uint64_t>(b, pos + 8);
            const uint64_t bf = bin_get<uint64_t>(b, pos + 16);
            const uint64_t bc = bin_get<uint64_t>(b, pos + 24);
            const uint64_t bcf = bin_get<uint64_t>(b, pos + 32);
            const uint64_t btw = bin_get<uint64_t>(b, pos + 40);
            const uint32_t bq16 = bin_get<uint32_t>(b, pos + 52);
            pos += 64;
            bnodes = pos;
            pos += bin_align64(bn * 64);
            broots = pos;
            pos += bin_align64(bt * 4) + bin_align64(bt) + bin_align64(bf * 4) + bin_align64(bf) +
                   bin_align64(bf * 2) + bin_align64((bf + 1) * 4) + bin_align64(bc * 8) +
                   bin_align64(bcf * sizeof(lignum::BinnedCatFeature)) + bin_align64(btw * 8) +
                   bin_align64(bq16 * 4);
            onodes = pos;
        }
    }
};

std::vector<char> save_and_read(const lignum::Model& m, const std::string& name) {
    const auto p = (std::filesystem::temp_directory_path() / name).string();
    m.save(p);
    std::ifstream in(p, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::error_code ec;
    std::filesystem::remove(p, ec);
    return bytes;
}

void write_bytes(const std::string& path, const std::vector<char>& bytes) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

} // namespace

TEST(VectorLeaves, BinnedValidationRejectsOutOfRangeVectorLeaves) {
    // 1. Corrupt BNode child in a depth-1 BNode vector tree (KNodes stay valid).
    {
        auto p = make_pair(31, 4, 2, 1, false, false, 0).vec;
        auto m = lignum::build_model(p, true);
        const auto orig = save_and_read(m, "lignum_bad_bnode_vec_orig.bin");
        const BinLayout lay(orig);
        auto bad = orig;
        for (int c = 0; c < 4; c++) bin_put<int32_t>(bad, lay.bnodes + 4 * c, -static_cast<int32_t>(lay.n_leaves));
        const auto path = (std::filesystem::temp_directory_path() / "lignum_bad_bnode_vec.bin").string();
        write_bytes(path, bad);
        EXPECT_THROW(lignum::load(path, "auto", true), std::runtime_error);
        std::filesystem::remove(path);
    }

    // 2. Corrupt ONode child in an oblique vector tree (KNodes stay valid).
    {
        lignum::ir::Forest f;
        f.n_features = kFeatures;
        f.base_scores = {0.0, 0.0, 0.0, 0.0};
        f.transform = lignum::transform::Identity;
        f.quantizers.assign(kFeatures, lignum::FeatureQuantizer{-4.0, 5000.0});
        f.quantizer_constant.assign(kFeatures, 0);
        lignum::ir::Tree t;
        t.nodes.resize(3);
        t.nodes[0] = oblique(0, false);
        t.nodes[0].left = 1;
        t.nodes[0].right = 2;
        t.nodes[1].values = {1.0, 2.0, 3.0, 4.0};
        t.nodes[2].values = {5.0, 6.0, 7.0, 8.0};
        f.trees.push_back(t);
        f.tree_outputs.push_back(lignum::tree_output::All);
        auto m = lignum::build_model(f, true);
        const auto orig = save_and_read(m, "lignum_bad_onode_vec_orig.bin");
        const BinLayout lay(orig);
        auto bad = orig;
        bin_put<int32_t>(bad, lay.onodes + 48, -static_cast<int32_t>(lay.n_leaves));
        const auto path = (std::filesystem::temp_directory_path() / "lignum_bad_onode_vec.bin").string();
        write_bytes(path, bad);
        EXPECT_THROW(lignum::load(path, "auto", true), std::runtime_error);
        std::filesystem::remove(path);
    }

    // 3. Corrupt depth-0 binned root in a vector tree (KNodes stay valid).
    {
        lignum::ir::Forest f;
        f.n_features = 1;
        f.base_scores = {0.0, 0.0, 0.0, 0.0};
        f.transform = lignum::transform::Identity;
        lignum::ir::Tree t0;
        t0.nodes.resize(3);
        t0.nodes[0] = numeric(0, 0.0, false);
        t0.nodes[0].left = 1;
        t0.nodes[0].right = 2;
        t0.nodes[1].value = 1.0;
        t0.nodes[2].value = 2.0;
        lignum::ir::Tree t1;
        t1.nodes.resize(1);
        t1.nodes[0].values = {1.0, 2.0, 3.0, 4.0};
        f.trees.push_back(t0);
        f.trees.push_back(t1);
        f.tree_outputs = {0, lignum::tree_output::All};
        auto m = lignum::build_model(f, true);
        const auto orig = save_and_read(m, "lignum_bad_root_vec_orig.bin");
        const BinLayout lay(orig);
        auto bad = orig;
        bin_put<int32_t>(bad, lay.broots + 4, -static_cast<int32_t>(lay.n_leaves));
        const auto path = (std::filesystem::temp_directory_path() / "lignum_bad_root_vec.bin").string();
        write_bytes(path, bad);
        EXPECT_THROW(lignum::load(path, "auto", true), std::runtime_error);
        std::filesystem::remove(path);
    }
}

TEST(VectorLeaves, RejectsPre010FilesWithAllAndMismatched010Widths) {
    auto p = make_pair(32, 3, 2, 1, false, false, 2).vec;
    auto m = lignum::build_model(p, false);
    const auto orig = save_and_read(m, "lignum_pre010_orig.bin");
    const BinLayout lay(orig);

    // Pre-0.10 without ExtensionHeader / Binned section, carrying tree_output::All.
    for (uint8_t minor : {uint8_t{8}, uint8_t{9}}) {
        std::vector<char> old(orig.begin(), orig.begin() + static_cast<std::ptrdiff_t>(lay.extension));
        old[7] = static_cast<char>(minor);
        old[11] = static_cast<char>(static_cast<uint8_t>(old[11]) & ~0x04);  // clear header_flags::Binned
        const auto path = (std::filesystem::temp_directory_path() / ("lignum_pre010_" + std::to_string(minor) + ".bin")).string();
        write_bytes(path, old);
        EXPECT_THROW(lignum::load(path, "auto", false), std::runtime_error) << "minor=" << int{minor};
        std::filesystem::remove(path);
    }

    // Format 0.10 with mismatched leaf width on vector tree (2 != 3) or scalar tree (3 != 1).
    for (size_t tree_idx : {size_t{0}, size_t{1}}) {
        auto bad = orig;
        bin_put<uint16_t>(bad, lay.leaf_widths + tree_idx * 2, tree_idx == 0 ? uint16_t{2} : uint16_t{3});
        const auto path = (std::filesystem::temp_directory_path() / ("lignum_bad_width_" + std::to_string(tree_idx) + ".bin")).string();
        write_bytes(path, bad);
        EXPECT_THROW(lignum::load(path, "auto", false), std::runtime_error);
        std::filesystem::remove(path);
    }
}

TEST(VectorLeaves, CompiledScalarAndVectorSharingLeafRefMatchBinnedAndKNode) {
    // Test both orders: scalar tree before vector tree sharing ref -1, and vector before scalar sharing ref -1.
    for (bool vec_first : {false, true}) {
        lignum::ir::Forest f;
        f.n_features = 1;
        f.base_scores = {0.1, 0.2, 0.3, 0.4};
        f.transform = lignum::transform::Identity;
        lignum::ir::Tree scalar;
        scalar.nodes.resize(3);
        scalar.nodes[0] = numeric(0, 0.0, false);
        scalar.nodes[0].left = 1;
        scalar.nodes[0].right = 2;
        scalar.nodes[1].value = 10.0;
        scalar.nodes[2].value = 20.0;
        lignum::ir::Tree vec;
        vec.nodes.resize(3);
        vec.nodes[0] = numeric(0, 0.0, false);
        vec.nodes[0].left = 1;
        vec.nodes[0].right = 2;
        vec.nodes[1].values = {1.0, 2.0, 3.0, 4.0};
        vec.nodes[2].values = {5.0, 6.0, 7.0, 8.0};
        if (vec_first) {
            f.trees = {vec, scalar};
            f.tree_outputs = {lignum::tree_output::All, 0};
        } else {
            f.trees = {scalar, vec};
            f.tree_outputs = {0, lignum::tree_output::All};
        }

        auto m = lignum::build_model(f, true);
        auto bytes = save_and_read(m, "lignum_shared_slot_orig.bin");
        const BinLayout lay(bytes);
        // Point tree 1's left child (KNode 1 and BNode 1) to leaf -1 (shared with tree 0's first leaf).
        bin_put<int32_t>(bytes, lay.knodes + 64 + 32 + 0, -1);
        bin_put<int32_t>(bytes, lay.knodes + 64 + 32 + 4, -1);
        for (int c = 0; c < 4; c++) bin_put<int32_t>(bytes, lay.bnodes + 64 + 4 * c, -1);

        const auto path = (std::filesystem::temp_directory_path() / "lignum_shared_slot.bin").string();
        write_bytes(path, bytes);
        {
            const auto knode = lignum::load(path, "auto", false);
            auto compiled = lignum::load(path, "auto", true);
            const auto binned = compiled;

            lignum::CompileOptions opts;
            opts.cache_dir = (std::filesystem::temp_directory_path() / ("lignum_shared_slot_cache_" + std::to_string(vec_first))).string();
            std::filesystem::remove_all(opts.cache_dir);
            compiled.compiled = lignum::compile_forest(compiled, opts, nullptr);
            compiled.compiled_min_rows = 0;

            const std::vector<double> X = {-1.0, 1.0, -2.0, 2.0, -0.5, 0.5};
            std::vector<double> out_k(6 * 4), out_b(6 * 4), out_c(6 * 4);
            knode.predict_raw(X.data(), 6, 1, out_k.data(), 1);
            binned.predict_raw(X.data(), 6, 1, out_b.data(), 1);
            compiled.predict_raw(X.data(), 6, 1, out_c.data(), 1);
            expect_same(out_k, out_b, "shared slot binned vs knode");
            expect_same(out_k, out_c, "shared slot compiled vs knode");
        }
        std::filesystem::remove(path);
    }
}

TEST(VectorLeaves, TotalLeavesDepthZeroAndArgmax) {
    // 1. All-vector and mixed models count each vector leaf as one leaf.
    const auto sym_pair = make_pair(41, 5, 6, 3, true, false, 0);  // 6 vector trees * 8 leaves = 48
    EXPECT_EQ(lignum::build_model(sym_pair.vec, true).total_leaves(), 48u);
    const auto mixed_pair = make_pair(42, 4, 4, 2, true, false, 2);  // rounds 0,2 vector (2*4=8), rounds 1,3 scalar*4 (2*4*4=32) -> 40
    EXPECT_EQ(lignum::build_model(mixed_pair.vec, true).total_leaves(), 40u);

    // 2. Depth-0 vector tree + Argmax transform across all kernels.
    lignum::ir::Forest f;
    f.n_features = kFeatures;
    f.base_scores = {0.0, 0.5, -0.5};
    f.transform = lignum::transform::Argmax;
    lignum::ir::Tree d0;
    d0.nodes.resize(1);
    d0.nodes[0].values = {0.2, 0.9, 0.1};
    f.trees.push_back(d0);
    f.tree_outputs.push_back(lignum::tree_output::All);
    auto pair_argmax = make_pair(43, 3, 5, 2, false, false, 0);
    pair_argmax.vec.transform = lignum::transform::Argmax;
    pair_argmax.expanded.transform = lignum::transform::Argmax;
    pair_argmax.vec.trees.insert(pair_argmax.vec.trees.begin(), d0);
    pair_argmax.vec.tree_outputs.insert(pair_argmax.vec.tree_outputs.begin(), lignum::tree_output::All);
    for (size_t k = 0; k < 3; k++) {
        lignum::ir::Tree t;
        t.nodes.resize(1);
        t.nodes[0].value = d0.nodes[0].values[k];
        pair_argmax.expanded.trees.insert(pair_argmax.expanded.trees.begin() + static_cast<std::ptrdiff_t>(k), t);
        pair_argmax.expanded.tree_outputs.insert(pair_argmax.expanded.tree_outputs.begin() + static_cast<std::ptrdiff_t>(k), static_cast<uint16_t>(k));
    }

    const auto d0_m = lignum::build_model(f, true);
    EXPECT_EQ(d0_m.total_leaves(), 1u);

    const auto ref = lignum::build_model(pair_argmax.expanded, false);
    const auto knode = lignum::build_model(pair_argmax.vec, false);
    const auto binned = lignum::build_model(pair_argmax.vec, true);
    auto compiled = binned;
    lignum::CompileOptions o;
    o.cache_dir = (std::filesystem::temp_directory_path() / "lignum_vec_argmax_cache").string();
    std::filesystem::remove_all(o.cache_dir);
    compiled.compiled = lignum::compile_forest(compiled, o, nullptr);
    compiled.compiled_min_rows = 0;
    EXPECT_EQ(binned.total_leaves(), 21u);

    const auto X = rows(25, 888);
    std::vector<double> want(25), got(25);
    ref.predict(X.data(), 25, kFeatures, want.data(), 1);
    knode.predict(X.data(), 25, kFeatures, got.data(), 1);
    expect_same(want, got, "argmax knode");
    binned.predict(X.data(), 25, kFeatures, got.data(), 2);
    expect_same(want, got, "argmax binned");
    compiled.predict(X.data(), 25, kFeatures, got.data(), 2);
    expect_same(want, got, "argmax compiled");
}
