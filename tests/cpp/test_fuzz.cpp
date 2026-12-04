// Corrupted model files must be rejected at load time or predict safely. Meaningful under
// AddressSanitizer (cmake -DLIGNUM_SANITIZE=ON), which turns any out-of-bounds access into a failure.
#include "test_util.hpp"
#include "parsers/parsers.hpp"
#include <lignum/build.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using lignum::test::write_temp;

namespace {

    // Two trees with numeric, zero-as-missing and categorical (mask and bitset) splits.
    const char* kModel = R"({"objective": "binary sigmoid:1", "feature_names": ["a", "b", "c", "d"], "tree_info": [
      {"tree_structure": {"split_feature": 0, "threshold": "1||5||100||900", "decision_type": "==", "default_left": false, "missing_type": "None",
        "left_child": {"split_feature": 1, "threshold": 0.5, "decision_type": "<=", "default_left": true, "missing_type": "NaN",
                       "left_child": {"split_feature": 2, "threshold": 1.0, "decision_type": "<=", "default_left": false, "missing_type": "Zero",
                                      "left_child": {"leaf_value": 0.1}, "right_child": {"leaf_value": 0.2}},
                       "right_child": {"leaf_value": 0.3}},
        "right_child": {"split_feature": 3, "threshold": "2||3", "decision_type": "==", "default_left": false, "missing_type": "None",
                        "left_child": {"leaf_value": -0.1}, "right_child": {"split_feature": 1, "threshold": -0.25, "decision_type": "<=",
                        "default_left": false, "missing_type": "NaN", "left_child": {"leaf_value": -0.2}, "right_child": {"leaf_value": -0.3}}}}},
      {"tree_structure": {"split_feature": 2, "threshold": 0.0, "decision_type": "<=", "default_left": true, "missing_type": "NaN",
        "left_child": {"leaf_value": 0.05}, "right_child": {"leaf_value": -0.05}}}]})";

    std::vector<char> read_file(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    }

} // namespace

TEST(Fuzz, CorruptedBinaryFilesAreRejectedOrSafe) {
    const auto dir = std::filesystem::temp_directory_path();
    const auto original = (dir / "lignum_fuzz_original.bin").string();
    lignum::load(write_temp("fuzz.json", kModel), "lightgbm").save(original);
    const std::vector<char> bytes = read_file(original);
    ASSERT_GT(bytes.size(), 64u);

    std::vector<double> X;
    std::mt19937 rng(12345);
    std::uniform_real_distribution<double> value(-3.0, 1000.0);
    for (int i = 0; i < 16 * 4; i++) X.push_back(i % 7 == 0 ? std::numeric_limits<double>::quiet_NaN() : std::floor(value(rng)));

    const auto corrupted = (dir / "lignum_fuzz_corrupted.bin").string();
    int loaded = 0;
    for (int iteration = 0; iteration < 3000; iteration++) {
        std::vector<char> mutated = bytes;
        const int flips = 1 + static_cast<int>(rng() % 8);
        for (int k = 0; k < flips; k++) {
            // Mostly past the header (where indices live), sometimes the header too.
            const size_t pos = (rng() % 4 == 0) ? rng() % mutated.size() : 64 + rng() % (mutated.size() - 64);
            mutated[pos] = static_cast<char>(rng());
        }
        if (rng() % 16 == 0) mutated.resize(rng() % mutated.size());  // truncation
        std::ofstream(corrupted, std::ios::binary).write(mutated.data(), static_cast<std::streamsize>(mutated.size()));

        for (bool binned : {true, false}) {
            try {
                auto model = lignum::load(corrupted, "auto", binned);
                loaded++;
                if (model.n_features > 4) continue;  // a corrupted feature count: the input would be rejected anyway
                std::vector<double> out(16 * model.output_width(false));
                model.predict(X.data(), 16, 4, out.data(), 1);
                std::vector<double> one(model.output_width(false));
                model.predict(X.data(), 1, 4, one.data(), 1);
            } catch (const std::exception&) {
                // Rejected: fine.
            }
        }
    }
    // Some mutations hit padding or values (not indices), so loading still succeeds sometimes.
    EXPECT_GT(loaded, 0);
}

TEST(Fuzz, XGBoostTreeCyclesAreRejected) {
    const std::string json = R"({"learner": {
        "learner_model_param": {"base_score": "[5E-1]", "num_class": "0", "num_target": "1"},
        "objective": {"name": "reg:squarederror"},
        "gradient_booster": {"name": "gbtree", "model": {"trees": [{
            "left_children": [1, 0, -1], "right_children": [2, 2, -1],
            "split_indices": [0, 0, 0], "split_conditions": [0.5, 0.1, 1.0],
            "default_left": [0, 0, 0]}]}}}})";
    EXPECT_THROW(lignum::load(write_temp("xgb_cycle.json", json), "xgboost"), std::runtime_error);
}

namespace {

    // One XGBoost tree from its arrays (leaves keep their value in split_conditions).
    std::string xgboost_tree(const std::vector<int>& left, const std::vector<int>& right, const std::vector<double>& conditions) {
        auto list = [](const auto& v) {
            std::string s = "[";
            for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
            return s + "]";
        };
        const std::vector<int> zeros(left.size(), 0);
        return R"({"learner": {
            "learner_model_param": {"base_score": "[0E0]", "num_class": "0", "num_target": "1"},
            "objective": {"name": "reg:squarederror"},
            "gradient_booster": {"name": "gbtree", "model": {"trees": [{"left_children": )" + list(left) +
               R"(, "right_children": )" + list(right) + R"(, "split_indices": )" + list(zeros) +
               R"(, "split_conditions": )" + list(conditions) + R"(, "default_left": )" + list(zeros) + "}]}}}}";
    }

    // A chain of `depth` splits: node 2i splits (left: the next split, right: leaf 2i + 1 with
    // value i), node 2 depth is the last leaf. Split i sends x < 0.5 - i left.
    struct Chain {
        std::vector<int> left, right;
        std::vector<double> conditions;
        explicit Chain(int depth) {
            for (int i = 0; i < depth; i++) {
                left.insert(left.end(), {2 * i + 2, -1});
                right.insert(right.end(), {2 * i + 1, -1});
                conditions.insert(conditions.end(), {0.5 - i, static_cast<double>(i)});
            }
            left.push_back(-1);
            right.push_back(-1);
            conditions.push_back(depth);
        }
        // XGBoost's walk: left iff float(x) < float(condition); NaN goes right (default_left = 0).
        double predict(double x) const {
            size_t n = 0;
            while (left[n] != -1) n = static_cast<float>(x) < static_cast<float>(conditions[n]) ? left[n] : right[n];
            return conditions[n];
        }
    };

} // namespace

TEST(Fuzz, XGBoostTreesAsDeepAsTheLimitLoadAndDeeperOnesAreRejected) {
    // 1024 levels load and predict, on every platform's stack (1 MB on Windows): parser, builder,
    // binned packer and the trees' destructors all recurse once per level.
    const Chain chain(1024);
    const std::vector<double> X = {0.0, -1.0, -5.0, -1000.0, -1022.0, -1023.0, -5000.0, 3.0, std::numeric_limits<double>::quiet_NaN()};
    std::vector<double> expected;
    for (double x : X) expected.push_back(chain.predict(x));
    const auto path = write_temp("xgb_deep.json", xgboost_tree(chain.left, chain.right, chain.conditions));
    for (bool binned : {true, false}) {
        const auto model = lignum::load(path, "xgboost", binned);
        std::vector<double> out(X.size());
        model.predict_raw(X.data(), X.size(), 1, out.data(), 1);
        EXPECT_EQ(out, expected) << "binned=" << binned;
    }
    EXPECT_EQ(expected[6], 1024.0);  // the deepest leaf is reached

    // One level more, and a chain far too deep for any stack (it crashed by stack overflow).
    for (int depth : {1025, 200000}) {
        const Chain deeper(depth);
        EXPECT_THROW(lignum::load(write_temp("xgb_deeper.json", xgboost_tree(deeper.left, deeper.right, deeper.conditions)), "xgboost"),
                     std::runtime_error) << depth;
    }
}

TEST(Fuzz, XGBoostNodesWithTwoParentsAreRejected) {
    // Node i has node i + 1 as both children: 29 nodes describe 2^28 paths (the builder ran out of
    // time and memory unfolding them). Children still follow their parents, so it is not a cycle.
    std::vector<int> left, right;
    std::vector<double> conditions;
    for (int i = 0; i < 28; i++) {
        left.push_back(i + 1);
        right.push_back(i + 1);
        conditions.push_back(0.5);
    }
    left.push_back(-1);
    right.push_back(-1);
    conditions.push_back(1.0);
    EXPECT_THROW(lignum::load(write_temp("xgb_dag.json", xgboost_tree(left, right, conditions)), "xgboost"), std::runtime_error);
}

TEST(Fuzz, XGBoostClassCountsAreBounded) {
    // num_class sized a vector of base scores before anything else was read: 666666666 classes
    // allocated 2.7 GB (found by tests/fuzz). The class of a tree is 16 bits wide, as in LightGBM.
    std::string json = xgboost_tree({-1}, {-1}, {1.0});
    const std::string from = R"("num_class": "0")";
    json.replace(json.find(from), from.size(), R"("num_class": "666666666")");
    try {
        lignum::load(write_temp("xgb_classes.json", json), "xgboost");
        FAIL() << "loaded";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("number of classes"), std::string::npos) << e.what();
    }
}

namespace {

    // LightGBM model.txt: a categorical split (categories 1 and 5) above a numeric one.
    const char* kTextModel =
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nobjective=binary sigmoid:1\nfeature_names=a b\n\n"
        "Tree=0\nnum_leaves=3\nnum_cat=1\nsplit_feature=0 1\nthreshold=0 0.5\ndecision_type=1 10\n"
        "left_child=1 -1\nright_child=-3 -2\nleaf_value=0.1 0.2 0.3\ncat_boundaries=0 1\ncat_threshold=34\nis_linear=0\n\n"
        "end of trees\n";

    // A small XGBoost model in UBJSON, written marker by marker.
    std::string ubj_model() {
        std::string out;
        auto key = [&](const std::string& k) { out += 'U'; out += static_cast<char>(k.size()); out += k; };
        auto str = [&](const std::string& v) { out += 'S'; key(v); };
        auto ints = [&](std::initializer_list<int> v) {
            out += "[$l#U";
            out += static_cast<char>(v.size());
            for (int x : v) for (int b = 3; b >= 0; b--) out += static_cast<char>((static_cast<uint32_t>(x) >> (8 * b)) & 0xFF);
        };
        auto floats = [&](std::initializer_list<float> v) {
            out += "[$d#U";
            out += static_cast<char>(v.size());
            for (float f : v) {
                uint32_t bits;
                std::memcpy(&bits, &f, 4);
                for (int b = 3; b >= 0; b--) out += static_cast<char>((bits >> (8 * b)) & 0xFF);
            }
        };
        out += '{'; key("learner"); out += '{';
        key("learner_model_param"); out += '{'; key("base_score"); str("[5E-1]"); key("num_class"); str("0"); key("num_target"); str("1"); out += '}';
        key("objective"); out += '{'; key("name"); str("reg:squarederror"); out += '}';
        key("gradient_booster"); out += '{'; key("name"); str("gbtree"); key("model"); out += '{'; key("trees"); out += '['; out += '{';
        key("left_children"); ints({1, -1, -1}); key("right_children"); ints({2, -1, -1});
        key("split_indices"); ints({0, 0, 0}); key("split_conditions"); floats({0.5f, 0.1f, 1.0f});
        key("default_left"); ints({0, 0, 0});
        out += "}]}}}}";
        return out;
    }

    void fuzz_file(const std::string& name, const std::string& original, const std::string& format, int iterations) {
        const auto path = (std::filesystem::temp_directory_path() / ("lignum_fuzz_" + name)).string();
        std::vector<double> X(16 * 4, 1.0);
        for (size_t i = 0; i < X.size(); i += 5) X[i] = std::numeric_limits<double>::quiet_NaN();
        std::mt19937 rng(777);
        for (int iteration = 0; iteration < iterations; iteration++) {
            std::string mutated = original;
            const int flips = 1 + static_cast<int>(rng() % 6);
            for (int k = 0; k < flips; k++) {
                const size_t pos = rng() % mutated.size();
                // Text: mostly digits and separators, which keep the structure plausible.
                mutated[pos] = (rng() % 2) ? "0123456789 -=.\n"[rng() % 15] : static_cast<char>(rng());
            }
            if (rng() % 10 == 0) mutated.resize(rng() % mutated.size());
            if (iteration % 50 == 0) {  // pure noise behind the right first bytes
                mutated = original.substr(0, 2);
                for (int i = 0; i < 64; i++) mutated += static_cast<char>(rng());
            }
            std::ofstream(path, std::ios::binary).write(mutated.data(), static_cast<std::streamsize>(mutated.size()));
            for (bool binned : {true, false}) {
                try {
                    auto model = lignum::load(path, format, binned);
                    if (model.n_features > 4) continue;
                    std::vector<double> out(16 * model.output_width(false));
                    model.predict(X.data(), 16, 4, out.data(), 1);
                } catch (const std::exception&) {
                    // Rejected: fine.
                }
            }
        }
    }

} // namespace

TEST(Fuzz, LightGBMTextFilesAreRejectedOrSafe) {
    auto model = lignum::load(write_temp("fuzz_model.txt", kTextModel), "lightgbm");
    const std::vector<double> X = {1.0, 0.25, 5.0, 0.75, 2.0, 0.25, 1.0, NAN};
    std::vector<double> out(4);
    model.predict_raw(X.data(), 4, 2, out.data(), 1);
    EXPECT_EQ(out, (std::vector<double>{0.1, 0.2, 0.3, 0.1}));  // cats 1, 5 left; NaN goes left (default_left)
    fuzz_file("model.txt", kTextModel, "lightgbm", 2000);
}

TEST(Fuzz, UbjsonFilesAreRejectedOrSafe) {
    const std::string ubj = ubj_model();
    auto model = lignum::load(write_temp("fuzz_model.ubj", ubj), "auto");
    const std::vector<double> X = {0.25, 0.75, NAN};
    std::vector<double> out(3);
    model.predict_raw(X.data(), 3, 1, out.data(), 1);
    // XGBoost sums in float32: base_score 0.5 plus the leaf; NaN goes right (default_left = 0).
    EXPECT_EQ(out, (std::vector<double>{static_cast<float>(0.5f + 0.1f), 1.5, 1.5}));
    fuzz_file("model.ubj", ubj, "auto", 2000);
}

TEST(Fuzz, LightGBMTextCyclesAreRejected) {
    // Node 1's left child points back to node 0: must fail, not recurse until the stack overflows.
    const std::string text =
        "tree\nversion=v4\nnum_class=1\nnum_tree_per_iteration=1\nobjective=regression\n\n"
        "Tree=0\nnum_leaves=3\nnum_cat=0\nsplit_feature=0 1\nthreshold=0.5 0.5\ndecision_type=2 2\n"
        "left_child=1 0\nright_child=-1 -2\nleaf_value=1 2 3\nis_linear=0\n\nend of trees\n";
    EXPECT_THROW(lignum::load(write_temp("cycle_model.txt", text), "lightgbm"), std::runtime_error);
}

TEST(Fuzz, UbjsonKeysSurviveTheOutputGrowing) {
    // The converter took a view of each key in its output, appended ':' and only then checked the
    // key: when that append moved the output, the view pointed into freed memory (found by
    // tests/fuzz; under AddressSanitizer every growth position below is tried once).
    for (int n = 0; n < 300; n++) {
        std::string ubj = "{U\x01" "a[";  // {"a": [-100, ...], "base_weights": [1]}
        std::string json = "{\"a\":[";
        for (int k = 0; k < n; k++) {
            ubj += "i\x9c";
            json += (k ? ",-100" : "-100");
        }
        ubj += "]U\x0c" "base_weights[i\x01]}";
        json += "],\"base_weights\":null}";  // a training statistic the converter drops
        EXPECT_EQ(lignum::parsers::ubjson_to_json(ubj), json) << n;
    }
}

TEST(Fuzz, UbjsonNoOpsAndZeroByteContainersAreBounded) {
    // K2: 50k consecutive 'N' no-op markers must not overflow the stack.
    std::string noops(50000, 'N');
    noops += "Z";
    EXPECT_EQ(lignum::parsers::ubjson_to_json(noops), "null");

    // 'N' as typed container element type must be rejected.
    EXPECT_THROW(lignum::parsers::ubjson_to_json("[$N#i\x05"), std::runtime_error);

    // K3: 0-byte typed container with huge count in a tiny file must fail before allocating GBs.
    std::string zero_oom = "[$Z#l";
    const uint32_t big = 1000000000u;
    for (int b = 3; b >= 0; b--) zero_oom += static_cast<char>((big >> (8 * b)) & 0xFF);
    EXPECT_THROW(lignum::parsers::ubjson_to_json(zero_oom), std::runtime_error);

    // Big-endian decoding must work regardless of compiler optimizer.
    EXPECT_EQ(lignum::parsers::ubjson_to_json(std::string("l\x00\x00\x00\x01", 5)), "1");
    EXPECT_EQ(lignum::parsers::ubjson_to_json(std::string("I\x01\x02", 3)), "258");
    EXPECT_EQ(lignum::parsers::ubjson_to_json(std::string("d\x3f\x00\x00\x00", 5)), "0.5");
}

TEST(Fuzz, ParserRejectsFeatureOverflowNaNAndUnknownTypes) {
    // W12: split_feature >= 65536 rejected cleanly in both LightGBM and XGBoost JSON.
    const std::string lgb_wide = R"({"objective": "regression", "tree_info": [{"tree_structure": {
        "split_feature": 70000, "threshold": 0.5, "decision_type": "<=", "default_left": true,
        "missing_type": "NaN", "left_child": {"leaf_value": 1.0}, "right_child": {"leaf_value": 2.0}}}]})";
    EXPECT_THROW(lignum::load(write_temp("lgb_fid_overflow.json", lgb_wide), "lightgbm"), std::runtime_error);

    const std::string xgb_wide = R"({"learner": {
        "learner_model_param": {"base_score": "[5E-1]", "num_class": "0", "num_target": "1"},
        "objective": {"name": "reg:squarederror"},
        "gradient_booster": {"name": "gbtree", "model": {"trees": [{
            "left_children": [1, -1, -1], "right_children": [2, -1, -1],
            "split_indices": [4294967296, 0, 0], "split_conditions": [0.5, 0.1, 1.0],
            "default_left": [0, 0, 0]}]}}}})";
    EXPECT_THROW(lignum::load(write_temp("xgb_fid_overflow.json", xgb_wide), "xgboost"), std::runtime_error);

    // W16: unknown decision_type / missing_type rejected.
    const std::string lgb_dec = R"({"objective": "regression", "tree_info": [{"tree_structure": {
        "split_feature": 0, "threshold": 0.5, "decision_type": ">", "default_left": true,
        "missing_type": "NaN", "left_child": {"leaf_value": 1.0}, "right_child": {"leaf_value": 2.0}}}]})";
    EXPECT_THROW(lignum::load(write_temp("lgb_bad_dec.json", lgb_dec), "lightgbm"), std::runtime_error);

    const std::string lgb_miss = R"({"objective": "regression", "tree_info": [{"tree_structure": {
        "split_feature": 0, "threshold": 0.5, "decision_type": "<=", "default_left": true,
        "missing_type": "Bogus", "left_child": {"leaf_value": 1.0}, "right_child": {"leaf_value": 2.0}}}]})";
    EXPECT_THROW(lignum::load(write_temp("lgb_bad_miss.json", lgb_miss), "lightgbm"), std::runtime_error);
}

TEST(Fuzz, EmptyDefaultModelThrowsAndSingleClassSoftmaxIsOne) {
    // W11: default-constructed Model must throw cleanly instead of dereferencing nullptr.
    lignum::Model empty;
    const double x = 1.0;
    double out = 0.0;
    EXPECT_THROW(empty.predict(&x, 1, 0, &out), std::logic_error);
    EXPECT_THROW(empty.predict_raw(&x, 1, 0, &out), std::logic_error);
    EXPECT_THROW(empty.save(write_temp("should_not_exist.bin", "")), std::logic_error);

    // W16: 1-class Softmax outputs 1.0.
    const std::string json = R"({"objective": "multiclass", "num_class": 1, "num_tree_per_iteration": 1,
        "tree_info": [{"tree_structure": {"leaf_value": 2.5}}]})";
    for (bool binned : {true, false}) {
        const auto m = lignum::load(write_temp("one_class_softmax.json", json), "lightgbm", binned);
        double prob = 0.0;
        m.predict(&x, 1, 0, &prob, 1);
        EXPECT_EQ(prob, 1.0) << "binned=" << binned;
    }
}

TEST(Fuzz, HugeFeatureCountDoesNotOomBinnedBuild) {
    // Regression for fuzz crash oom-d2f1c8f7f8c9bea5fc50c9a5ef03ab39f1e08e1b:
    // a crafted .bin file without feature_names and without a saved binned section (so load() runs
    // build_binned()) declaring a huge header.n_features must not allocate O(n_features).
    const auto original = (std::filesystem::temp_directory_path() / "lignum_huge_nf_orig.bin").string();
    const auto crafted = (std::filesystem::temp_directory_path() / "lignum_huge_nf_crafted.bin").string();
    lignum::load(write_temp("fuzz_huge_nf.json", xgboost_tree({-1}, {-1}, {1.0})), "xgboost", false).save(original);
    std::vector<char> bytes = read_file(original);
    ASSERT_GE(bytes.size(), 64u);
    const uint32_t huge = 1392508931u;
    std::memcpy(bytes.data() + 56, &huge, sizeof(huge));
    std::ofstream(crafted, std::ios::binary).write(bytes.data(), static_cast<std::streamsize>(bytes.size()));

    for (bool binned : {true, false}) {
        const auto m = lignum::load(crafted, "auto", binned);
        EXPECT_EQ(m.n_features, huge);
        EXPECT_EQ(m.binned != nullptr, binned);
    }

    const auto repro = std::filesystem::path(__FILE__).parent_path().parent_path() /
                       "fuzz" / "regressions" / "lignum" / "oom-d2f1c8f7f8c9bea5fc50c9a5ef03ab39f1e08e1b";
    ASSERT_TRUE(std::filesystem::exists(repro));
    for (bool binned : {true, false}) {
        try {
            (void)lignum::load(repro.string(), "auto", binned);
        } catch (const std::runtime_error&) {
            // Rejecting corrupted fields is valid; allocating GBs or crashing is not.
        }
    }
}

TEST(Fuzz, CorruptedVectorLeafBinaryFilesAreRejectedOrSafe) {
    lignum::ir::Forest f;
    f.n_features = 4;
    f.base_scores = {0.1, 0.2, 0.3, 0.4};
    f.transform = lignum::transform::Softmax;
    f.quantizers.assign(4, lignum::FeatureQuantizer{-2.0, 1000.0});
    f.quantizer_constant.assign(4, 0);

    // Tree 0: vector oblique tree (K = 4, 2 leaves).
    lignum::ir::Tree vt;
    vt.nodes.resize(3);
    vt.nodes[0].kind = lignum::ir::Node::Kind::Oblique;
    vt.nodes[0].oblique.k = 2;
    vt.nodes[0].oblique.features[0] = 0;
    vt.nodes[0].oblique.features[1] = 1;
    vt.nodes[0].oblique.features[2] = 0;
    vt.nodes[0].oblique.weights[0] = 3;
    vt.nodes[0].oblique.weights[1] = -2;
    vt.nodes[0].oblique.weights[2] = 0;
    vt.nodes[0].oblique.threshold = 10;
    vt.nodes[0].left = 1;
    vt.nodes[0].right = 2;
    vt.nodes[1].values = {0.1, 0.2, 0.3, 0.4};
    vt.nodes[2].values = {-0.2, 0.0, 0.2, 0.1};

    // Tree 1: scalar numeric tree (class 0, 2 leaves).
    lignum::ir::Tree st;
    st.nodes.resize(3);
    st.nodes[0].kind = lignum::ir::Node::Kind::Numeric;
    st.nodes[0].feature = 2;
    st.nodes[0].value = 0.5;
    st.nodes[0].left = 1;
    st.nodes[0].right = 2;
    st.nodes[1].value = 0.25;
    st.nodes[2].value = -0.25;

    f.trees = {vt, st};
    f.tree_outputs = {lignum::tree_output::All, 0};
    const auto bin_path = (std::filesystem::temp_directory_path() / "lignum_fuzz_vector_seed.bin").string();
    lignum::build_model(f, true).save(bin_path);
    const std::vector<char> raw = read_file(bin_path);
    std::filesystem::remove(bin_path);
    const std::string seed(raw.begin(), raw.end());
    fuzz_file("fuzz_vector.bin", seed, "auto", 2000);
}
