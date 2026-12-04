#include "compiled.hpp"
#include "binned.hpp"
#include "paths.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#else
    #include <cerrno>
    #include <dlfcn.h>
    #include <fcntl.h>
    #include <spawn.h>
    #include <sys/stat.h>
    #include <sys/wait.h>
    #include <unistd.h>
    #if defined(__APPLE__)
        #include <crt_externs.h>  // a dylib has no `environ`: _NSGetEnviron()
    #else
extern char** environ;
    #endif
#endif

namespace lignum {

    namespace {

        using Clock = std::chrono::steady_clock;

        double ms_since(Clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        // Exact C literal for a double (hex float).
        std::string literal(double v) {
            if (std::isnan(v)) return "NAN";
            if (std::isinf(v)) return v > 0 ? "INFINITY" : "-INFINITY";
            char text[64];
            std::snprintf(text, sizeof(text), "%a", v);
            return text;
        }

        // Features of a block held in locals (the most used ones); the rest read c[feature].
        // M4, Covertype, 1 thread: all (51) 445 ms, 24: 412, 16: 409, 8: 415. x86-64 has half the
        // general registers, hence a smaller default there (CI, EPYC 7763: 16 instead of 10 gives
        // the same times, Covertype 0.795 -> 0.819 s on one thread).
        #ifndef LIGNUM_COMPILED_LOCALS
            #if defined(__x86_64__) || defined(_M_X64)
                #define LIGNUM_COMPILED_LOCALS 10
            #else
                #define LIGNUM_COMPILED_LOCALS 16
            #endif
        #endif
        constexpr size_t kMaxLocals = LIGNUM_COMPILED_LOCALS;

        uint32_t n_cuts(const BinnedForest& f, unsigned feature) {
            return f.cut_offsets[feature + 1] - f.cut_offsets[feature];
        }

        // Numeric features whose codes all fit in int16 (bins below 0x7FFF) are read once per row
        // into a local v<feature> = (int32)(int16)code: NaN (0xFFFF) becomes -1, so
        //   code >= T             is  (uint32)v >= T      (NaN above every bin: right)
        //   uint16(code + 1) >= T  is  v >= T - 1          (NaN below every bin: left)
        // without the wrap. Rare wider features read c[feature] with the binned kernel's rule.
        bool local_feature(const BinnedForest& f, const BNode& b, int s) {
            return !((b.cat_slots >> s) & 1) && n_cuts(f, b.features[s]) < 0x7FFF;
        }

        // C expression that is 1 when slot s of b goes right: the binned kernel's decision.
        // `locals`: dense features held in locals in this block (others read c[feature]).
        std::string condition(const BinnedForest& f, const BNode& b, int s, const std::vector<bool>& locals) {
            const unsigned feature = b.features[s];
            const unsigned threshold = b.thresholds[s];
            const unsigned shift = (b.nan_left >> s) & 1;
            const std::string code = "c[" + std::to_string(feature) + "]";
            if ((b.cat_slots >> s) & 1) {
                const std::string bit = "((d[" + std::to_string(threshold >> 6) + "] >> " + std::to_string(threshold & 63) + ") & 1)";
                if ((b.xgb_slots >> s) & 1) return "(" + bit + " | ((" + code + " == 0xFFFF) & " + std::to_string(shift) + "))";
                return "!" + bit;
            }
            std::string compare;
            if (local_feature(f, b, s) && locals[feature]) {
                const std::string v = "v" + std::to_string(feature);
                compare = shift ? v + " >= " + std::to_string(int(threshold) - 1) : "(uint32_t)" + v + " >= " + std::to_string(threshold);
                if ((b.zero_slots >> s) & 1) return "(" + v + " == " + std::to_string(f.zero_bin[feature]) + " ? " + std::to_string(shift ^ 1) + " : " + compare + ")";
                return compare;
            }
            compare = !shift ? code + " >= " + std::to_string(threshold)
                    : local_feature(f, b, s) ? "(int16_t)" + code + " >= " + std::to_string(int(threshold) - 1)
                                             : "(uint16_t)(" + code + " + 1) >= " + std::to_string(threshold);
            if ((b.zero_slots >> s) & 1) return "(" + code + " == " + std::to_string(f.zero_bin[feature]) + " ? " + std::to_string(shift ^ 1) + " : " + compare + ")";
            return compare;
        }

        constexpr size_t kBinGroupThreshold = 128;
        constexpr size_t kBinGroupFeatures = 64;

        // Emits the numeric feature binning helpers for groups [g_begin, g_end) of `numeric`.
        // Splitting across translation units parallelises compilation on wide models (hundreds of
        // features), while keeping each 64-feature group small enough for L1 cache.
        void binning_groups(std::ostream& out, const BinnedForest& f, const std::vector<size_t>& numeric,
                            size_t g_begin, size_t g_end) {
            constexpr uint32_t kLinear = 8;
            for (size_t g = g_begin; g < g_end; g++) {
                const size_t begin = g * kBinGroupFeatures;
                const size_t end = std::min(begin + kBinGroupFeatures, numeric.size());
                for (size_t idx = begin; idx < end; idx++) {
                    const size_t j = numeric[idx];
                    const uint32_t len = n_cuts(f, j);
                    if (len <= kLinear) continue;
                    out << "static const double cuts_" << j << "[" << len << "] = {";
                    for (uint32_t k = 0; k < len; k++) out << (k ? ", " : "") << literal(f.cuts[f.cut_offsets[j] + k]);
                    out << "};\n";
                }
                out << "LIGNUM_HIDDEN LIGNUM_NOINLINE void lignum_bin_g" << g
                    << "(const double* restrict X, size_t stride, size_t n, uint16_t* restrict codes) {\n"
                    << "  for (size_t i = 0; i < n; i++) {\n"
                    << "    const double* restrict x = X + i * stride;\n"
                    << "    uint16_t* restrict c = codes + i * " << f.row_codes() << ";\n";
                for (size_t idx = begin; idx < end; idx++) {
                    const size_t j = numeric[idx];
                    const uint32_t len = n_cuts(f, j);
                    const double* cuts = &f.cuts[f.cut_offsets[j]];
                    out << "    { const double v = x[" << f.feature_of[j] << "]; unsigned b = 0";
                    if (len <= kLinear) {
                        for (uint32_t k = 0; k < len; k++) out << " + (" << literal(cuts[k]) << " <= v)";
                        out << "; ";
                    } else {
                        out << "; ";
                        for (uint32_t m = len; m > 1; m -= m / 2) out << "b = (cuts_" << j << "[b + " << m / 2 << "] <= v) ? b + " << m / 2 << " : b; ";
                        out << "b += (cuts_" << j << "[b] <= v); ";
                    }
                    out << "c[" << j << "] = (v != v) ? 0xFFFF : (uint16_t)b; }\n";
                }
                out << "  }\n}\n";
            }
        }

        // Emits lignum_bin: inline loop for <= 128 numeric features, otherwise calls the per-group
        // helpers (distributed across translation units) over 64-row L2-resident strips. When
        // f.n_q16 > 0 (miter models), also appends Q16 affine / quantile codes per row.
        void emit_q16_helpers(std::ostream& out, const Model& model, const BinnedForest& f) {
            if (f.n_q16 == 0) return;
            out << "static uint16_t lignum_q16(double x, double lo, double scale) {\n"
                << "  if (x != x) return 0xFFFF;\n"
                << "  volatile double t = (x - lo) * scale;\n"
                << "  const double v = t;\n"
                << "  if (v <= 0.0) return 0;\n"
                << "  if (v >= 65534.0) return 65534;\n"
                << "  const uint32_t r = (uint32_t)(v + 0.5);\n"
                << "  return r >= 65534u ? (uint16_t)65534 : (uint16_t)r;\n"
                << "}\n";
            if (!model.quantizer_knot_offsets) return;
            bool any_knots = false;
            for (size_t q = 0; q < f.n_q16; q++) {
                const uint32_t col = f.q16_columns[q];
                const uint32_t lo = model.quantizer_knot_offsets[col];
                const uint32_t hi = model.quantizer_knot_offsets[col + 1];
                if (hi > lo) {
                    if (!any_knots) {
                        out << "static uint16_t lignum_q16_knots(double x, const double* knots, uint32_t n_knots) {\n"
                            << "  if (x != x) return 0xFFFF;\n"
                            << "  if (x <= knots[0]) return 0;\n"
                            << "  if (x >= knots[n_knots - 1]) return 65534;\n"
                            << "  uint32_t lo = 0, hi = n_knots;\n"
                            << "  while (lo < hi) {\n"
                            << "    const uint32_t mid = lo + (hi - lo) / 2;\n"
                            << "    if (x < knots[mid]) hi = mid; else lo = mid + 1;\n"
                            << "  }\n"
                            << "  const uint32_t idx = lo - 1;\n"
                            << "  const double denom = knots[idx + 1] - knots[idx];\n"
                            << "  const double raw = denom > 0.0 ? (x - knots[idx]) / denom : 0.0;\n"
                            << "  const double frac = raw < 0.0 ? 0.0 : (raw > 1.0 ? 1.0 : raw);\n"
                            << "  volatile double m_inv_v = 65534.0 / (double)(n_knots - 1);\n"
                            << "  const double m_inv = m_inv_v;\n"
                            << "  volatile double pos_v = ((double)idx + frac) * m_inv;\n"
                            << "  const double pos = pos_v;\n"
                            << "  if (pos <= 0.0) return 0;\n"
                            << "  if (pos >= 65534.0) return 65534;\n"
                            << "  const uint32_t r = (uint32_t)(pos + 0.5);\n"
                            << "  return r >= 65534u ? (uint16_t)65534 : (uint16_t)r;\n"
                            << "}\n";
                        any_knots = true;
                    }
                    const uint32_t len = hi - lo;
                    out << "static const double q16_knots_" << col << "[" << len << "] = {";
                    for (uint32_t k = 0; k < len; k++) out << (k ? ", " : "") << literal(model.quantizer_knots[lo + k]);
                    out << "};\n";
                }
            }
        }

        void emit_q16_row_writes(std::ostream& out, const Model& model, const BinnedForest& f) {
            for (size_t q = 0; q < f.n_q16; q++) {
                const uint32_t col = f.q16_columns[q];
                out << "    c[" << f.n_features + q << "] = ";
                if (model.quantizer_constant[col]) {
                    out << "(x[" << col << "] != x[" << col << "]) ? 0xFFFF : 0;\n";
                } else if (model.quantizer_knot_offsets &&
                           model.quantizer_knot_offsets[col + 1] > model.quantizer_knot_offsets[col]) {
                    const uint32_t len = model.quantizer_knot_offsets[col + 1] - model.quantizer_knot_offsets[col];
                    out << "lignum_q16_knots(x[" << col << "], q16_knots_" << col << ", " << len << ");\n";
                } else {
                    out << "lignum_q16(x[" << col << "], " << literal(model.quantizers[col].lo) << ", "
                        << literal(model.quantizers[col].scale) << ");\n";
                }
            }
        }

        void binning_entry(std::ostream& out, const Model& model, const BinnedForest& f, const std::vector<size_t>& numeric, size_t n_groups) {
            constexpr uint32_t kLinear = 8;
            emit_q16_helpers(out, model, f);
            if (numeric.size() <= kBinGroupThreshold) {
                for (size_t j : numeric) {
                    const uint32_t len = n_cuts(f, j);
                    if (len <= kLinear) continue;
                    out << "static const double cuts_" << j << "[" << len << "] = {";
                    for (uint32_t k = 0; k < len; k++) out << (k ? ", " : "") << literal(f.cuts[f.cut_offsets[j] + k]);
                    out << "};\n";
                }
                out << "LIGNUM_EXPORT void lignum_bin(const double* restrict X, size_t stride, size_t n, uint16_t* restrict codes) {\n"
                    << "  for (size_t i = 0; i < n; i++) {\n"
                    << "    const double* restrict x = X + i * stride;\n"
                    << "    uint16_t* restrict c = codes + i * " << f.row_codes() << ";\n";
                emit_q16_row_writes(out, model, f);
                for (size_t j : numeric) {
                    const uint32_t len = n_cuts(f, j);
                    const double* cuts = &f.cuts[f.cut_offsets[j]];
                    out << "    { const double v = x[" << f.feature_of[j] << "]; unsigned b = 0";
                    if (len <= kLinear) {
                        for (uint32_t k = 0; k < len; k++) out << " + (" << literal(cuts[k]) << " <= v)";
                        out << "; ";
                    } else {
                        out << "; ";
                        for (uint32_t m = len; m > 1; m -= m / 2) out << "b = (cuts_" << j << "[b + " << m / 2 << "] <= v) ? b + " << m / 2 << " : b; ";
                        out << "b += (cuts_" << j << "[b] <= v); ";
                    }
                    out << "c[" << j << "] = (v != v) ? 0xFFFF : (uint16_t)b; }\n";
                }
                out << "  }\n}\n";
                return;
            }
            for (size_t g = 0; g < n_groups; g++) {
                out << "LIGNUM_HIDDEN void lignum_bin_g" << g << "(const double* restrict, size_t, size_t, uint16_t* restrict);\n";
            }
            out << "LIGNUM_EXPORT void lignum_bin(const double* restrict X, size_t stride, size_t n, uint16_t* restrict codes) {\n"
                << "  for (size_t b = 0; b < n; b += 64) {\n"
                << "    const size_t m = (b + 64 <= n) ? 64 : (n - b);\n"
                << "    const double* restrict Xb = X + b * stride;\n"
                << "    uint16_t* restrict cb = codes + b * " << f.row_codes() << ";\n";
            for (size_t g = 0; g < n_groups; g++) out << "    lignum_bin_g" << g << "(Xb, stride, m, cb);\n";
            if (f.n_q16 > 0) {
                out << "    for (size_t i = 0; i < m; i++) {\n"
                    << "      const double* restrict x = Xb + i * stride;\n"
                    << "      uint16_t* restrict c = cb + i * " << f.row_codes() << ";\n";
                emit_q16_row_writes(out, model, f);
                out << "    }\n";
            }
            out << "  }\n}\n";
        }

        // Emits trees inline in a block's row loop: nested ifs on constant thresholds, leaves read
        // from the block's table (exact values; XGBoost's rounded to float like the kernel) and
        // added to the running sum of the tree's output.
        class Generator {
            public:
                Generator(const BinnedForest& f, const double* leaf_values, bool float32)
                    : f_(f), leaf_values_(leaf_values), float32_(float32) {}

                const char* acc() const { return float32_ ? "float" : "double"; }

                // Tree t adds its leaf to `sum`; with width > 1 (vector leaves, tree_output::All)
                // the leaf's `width` values go to s0 .. s{width-1}, in class order.
                void tree(std::ostream& out, size_t t, const std::string& sum, size_t width = 1) {
                    width_ = width;
                    if (f_.sym) {
                        sym_tree(out, t, sum);
                        return;
                    }
                    if (width > 1) {  // the walk selects the leaf's first table index
                        out << "    { size_t lb = 0;\n";
                        leaf_ = "lb = ";
                        lopen_ = "";
                        lclose_ = "";
                    } else {
                        leaf_ = sum + " += ";
                        lopen_ = "L[";
                        lclose_ = "]";
                    }
                    leaf_end_ = "; goto end_" + std::to_string(t) + ";";
                    if ((f_.tree_kind[t] & tree_kind::Oblique) != 0) {
                        cat_ = (f_.tree_kind[t] & tree_kind::Categorical) != 0;
                        oref(out, f_.roots[t], 2);
                    } else {
                        ref(out, f_.roots[t], 2);
                    }
                    out << "    end_" << t << ":;\n";
                    if (width > 1) {
                        for (size_t k = 0; k < width; k++) out << "      s" << k << " += L[lb + " << k << "];\n";
                        out << "    }\n";
                    }
                }

                // Leaves of the current block, read as L[k] (index in the block's table).
                void begin_block() { table_values_.clear(); table_index_.clear(); }
                const std::vector<double>& table() const { return table_values_; }

                // Counts the slots of tree t that can read a local, per dense feature.
                void count_locals(size_t t, std::vector<size_t>& uses) const {
                    if (!f_.sym && (f_.tree_kind[t] & tree_kind::Oblique) == 0) locals_of(f_.roots[t], uses);
                }
                void set_locals(const std::vector<bool>* locals) { locals_ = locals; }

            private:
                const BinnedForest& f_;
                const double* leaf_values_;
                bool float32_;
                std::string leaf_, leaf_end_;
                std::string lopen_ = "L[", lclose_ = "]";  // empty in a vector tree: the index itself
                size_t width_ = 1;                         // values per leaf of the current tree
                std::vector<double> table_values_;
                // Key by (leaf_ref, width) so scalar and vector trees referencing the same offset
                // never alias the same slot in table_values_.
                std::unordered_map<uint64_t, size_t> table_index_;

                size_t slot(int32_t r) {
                    const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(r)) << 32) | width_;
                    auto [it, inserted] = table_index_.try_emplace(key, table_values_.size());
                    if (inserted) {
                        const double* v = leaf_values_ + ((-r) - 1);
                        table_values_.insert(table_values_.end(), v, v + width_);
                    }
                    return it->second;
                }

                const std::vector<bool>* locals_ = nullptr;

                void locals_of(int32_t r, std::vector<size_t>& uses) const {
                    if (r < 0) return;
                    const BNode& b = f_.nodes[r];
                    for (int s = 0; s < 7; s++) {
                        // Unused slots compare against threshold 0 and point both ways alike.
                        if (local_feature(f_, b, s) && (s == 0 || b.thresholds[s] != 0)) uses[b.features[s]]++;
                    }
                    for (int c = 0; c < 8; c++) locals_of(b.children[c], uses);
                }

                static void indent(std::ostream& out, int depth) {
                    for (int i = 0; i < depth; i++) out << "  ";
                }

                std::string value(int32_t r) { return lopen_ + std::to_string(slot(r)) + lclose_; }

                // ---- ONode & Symmetric trees (see ONode, SymTree in binned.hpp) ----
                bool cat_ = false;  // the slot may use categorical decision bits (zero weights)

                // C expression that is 1 when the slot goes right, exactly the kernel's odir<cat_>.
                std::string ocondition(const ONodeSlot& s) const {
                    if (cat_ && s.w[0] == 0 && s.w[1] == 0 && s.w[2] == 0) {
                        const auto bit = static_cast<uint32_t>(s.thr);
                        return "!((d[" + std::to_string(bit >> 6) + "] >> " + std::to_string(bit & 63) + ") & 1)";
                    }
                    const unsigned f0 = s.f[0] & 0x7FFFu;
                    const std::string def = std::to_string(s.f[0] >> 15);
                    const auto c = [](unsigned j) { return "c[" + std::to_string(j) + "]"; };
                    if (s.w[0] == 1 && s.w[1] == 0 && s.w[2] == 0 && s.f[1] == f0 && s.f[2] == f0) {
                        // Axis/CTR form: 1 * (c - 32768) >= thr  <=>  c >= thr + 32768 (int32, no overflow).
                        return "(" + c(f0) + " == 0xFFFF ? " + def + " : (int32_t)" + c(f0) + " >= " + std::to_string(int64_t{s.thr} + 32768) + ")";
                    }
                    std::string nan = "(" + c(f0) + " == 0xFFFF) | (" + c(s.f[1]) + " == 0xFFFF) | (" + c(s.f[2]) + " == 0xFFFF)";
                    std::string p;
                    const unsigned fs[3] = {f0, s.f[1], s.f[2]};
                    for (int q = 0; q < 3; q++) {
                        if (s.w[q] == 0) continue;  // 0 * (c - 32768) adds nothing (int32)
                        p += (p.empty() ? "" : " + ") + std::string("(int32_t)") + std::to_string(s.w[q]) + " * ((int32_t)" + c(fs[q]) + " - 32768)";
                    }
                    if (p.empty()) p = "0";
                    return "((" + nan + ") ? " + def + " : (" + p + " >= " + std::to_string(s.thr) + "))";
                }

                void sym_tree(std::ostream& out, size_t t, const std::string& sum) {
                    const SymTree& st = f_.sym->trees[t];
                    const size_t base = table_values_.size();
                    const size_t n_leaves_tree = size_t{1} << st.depth;
                    const double* tl = f_.sym->leaves + st.leaf_offset;
                    table_values_.insert(table_values_.end(), tl, tl + n_leaves_tree * width_);
                    auto add = [&](const std::string& index) {  // index of the leaf's first value
                        if (width_ == 1) {
                            out << sum << " += L[" << index << "];";
                            return;
                        }
                        for (size_t k = 0; k < width_; k++) out << (k ? " " : "") << "s" << k << " += L[" << index << " + " << k << "];";
                    };
                    if (st.depth == 0) {
                        out << "    ";
                        add(std::to_string(base));
                        out << "\n";
                        return;
                    }
                    out << "    { uint32_t idx = 0;\n";
                    for (uint8_t lv = 0; lv < st.depth; lv++) {
                        const ONodeSlot& sl = f_.sym->slots[st.slot_offset + lv];
                        cat_ = (st.has_cat != 0) && ((sl.w[0] | sl.w[1] | sl.w[2]) == 0);
                        out << "      idx = (idx << 1) | (uint32_t)(" << ocondition(sl) << ");\n";
                    }
                    out << "      ";
                    add(width_ == 1 ? std::to_string(base) + " + idx" : std::to_string(base) + " + idx * " + std::to_string(width_));
                    out << " }\n";
                }

                void oref(std::ostream& out, int32_t r, int depth) {
                    if (r < 0) {
                        indent(out, depth);
                        out << leaf_ << value(r) << leaf_end_ << "\n";
                        return;
                    }
                    const ONode& o = f_.onodes[r];
                    const int32_t* c = o.children;
                    indent(out, depth);
                    out << "if (" << ocondition(o.s[0]) << ") {\n";
                    oside(out, o, 2, c[2], c[3], depth + 1);
                    indent(out, depth);
                    out << "} else {\n";
                    oside(out, o, 1, c[0], c[1], depth + 1);
                    indent(out, depth);
                    out << "}\n";
                }

                // Slot s (1 or 2) with children `left`, `right` (equal when the child is a leaf).
                void oside(std::ostream& out, const ONode& o, int s, int32_t left, int32_t right, int depth) {
                    if (left == right) {
                        oref(out, left, depth);
                        return;
                    }
                    if (left < 0 && right < 0) {
                        indent(out, depth);
                        out << leaf_ << lopen_ << "(" << ocondition(o.s[s]) << ") ? " << slot(right) << " : " << slot(left) << lclose_ << leaf_end_ << "\n";
                        return;
                    }
                    indent(out, depth);
                    out << "if (" << ocondition(o.s[s]) << ") {\n";
                    oref(out, right, depth + 1);
                    indent(out, depth);
                    out << "} else {\n";
                    oref(out, left, depth + 1);
                    indent(out, depth);
                    out << "}\n";
                }

                void ref(std::ostream& out, int32_t r, int depth) {
                    if (r < 0) {
                        indent(out, depth);
                        out << leaf_ << value(r) << leaf_end_ << "\n";
                        return;
                    }
                    const BNode& b = f_.nodes[r];
                    const int32_t* c = b.children;
                    if (c[0] == c[1] && c[0] == c[2] && c[0] == c[3] && c[4] == c[5] && c[4] == c[6] && c[4] == c[7] &&
                        select(out, b, 0, c[4], c[0], depth)) return;
                    branch(out, b, 0, depth, [&](int d) { side(out, b, 2, 4, d); }, [&](int d) { side(out, b, 1, 0, d); });
                }

                // A split whose children are both leaves becomes a select, so a hard to predict last
                // level costs no misprediction.
                bool select(std::ostream& out, const BNode& b, int s, int32_t right, int32_t left, int depth) {
                    if (right >= 0 || left >= 0) return false;
                    indent(out, depth);
                    // Select the index, then one load.
                    out << leaf_ << lopen_ << "(" << condition(f_, b, s, *locals_) << ") ? " << slot(right) << " : " << slot(left) << lclose_ << leaf_end_ << "\n";
                    return true;
                }

                // Slot s (1 or 2) with subtrees children[first .. first + 3].
                void side(std::ostream& out, const BNode& b, int s, int first, int depth) {
                    const int32_t* c = &b.children[first];
                    if (c[0] == c[1] && c[0] == c[2] && c[0] == c[3]) {
                        ref(out, c[0], depth);  // the child is a leaf
                        return;
                    }
                    if (c[0] == c[1] && c[2] == c[3] && select(out, b, s, c[2], c[0], depth)) return;
                    branch(out, b, s, depth, [&](int d) { grandchild(out, b, 2 * s + 2, first + 2, d); },
                                             [&](int d) { grandchild(out, b, 2 * s + 1, first, d); });
                }

                void grandchild(std::ostream& out, const BNode& b, int s, int first, int depth) {
                    if (b.children[first] == b.children[first + 1]) {
                        ref(out, b.children[first], depth);
                        return;
                    }
                    if (select(out, b, s, b.children[first + 1], b.children[first], depth)) return;
                    branch(out, b, s, depth, [&](int d) { ref(out, b.children[first + 1], d); },
                                             [&](int d) { ref(out, b.children[first], d); });
                }

                template <typename Right, typename Left>
                void branch(std::ostream& out, const BNode& b, int s, int depth, Right right, Left left) {
                    indent(out, depth);
                    out << "if (" << condition(f_, b, s, *locals_) << ") {\n";
                    right(depth + 1);
                    indent(out, depth);
                    out << "} else {\n";
                    left(depth + 1);
                    indent(out, depth);
                    out << "}\n";
                }
        };

        // LIGNUM_KEEP(v): an empty asm that makes v live in a register at this point, so the
        // compiler cannot sink the per-row loads back into the branches (MSVC has no inline asm
        // on x64: there it is a no-op, which costs speed, not correctness). LIGNUM_EXPORT makes
        // the entry points visible in a Windows DLL.
        const char* kPrelude =
            "#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n"
            "#if defined(__GNUC__) || defined(__clang__)\n"
            "#define restrict __restrict__\n#define LIGNUM_KEEP(v) __asm__(\"\" : \"+r\"(v))\n"
            "#define LIGNUM_NOINLINE __attribute__((noinline))\n"
            "#elif defined(_MSC_VER)\n"
            "#define restrict __restrict\n#define LIGNUM_KEEP(v) ((void)(v))\n"
            "#define LIGNUM_NOINLINE __declspec(noinline)\n"
            "#else\n"
            "#define restrict\n#define LIGNUM_KEEP(v) ((void)(v))\n"
            "#define LIGNUM_NOINLINE\n#endif\n"
            "#if defined(_WIN32)\n#define LIGNUM_EXPORT __declspec(dllexport)\n#define LIGNUM_HIDDEN\n"
            "#else\n#define LIGNUM_EXPORT __attribute__((visibility(\"default\")))\n#define LIGNUM_HIDDEN __attribute__((visibility(\"hidden\")))\n#endif\n\n";

        // Splits compiler flags cleanly without invoking a shell; supports quotes and backslash escapes.
        std::vector<std::string> split_flags(const std::string& flags) {
            std::vector<std::string> out;
            std::string current;
            bool in_token = false;
            char quote_char = '\0';
            for (size_t i = 0; i < flags.size(); i++) {
                const char ch = flags[i];
                if (quote_char) {
                    if (ch == quote_char) {
                        quote_char = '\0';
                    } else if (ch == '\\' && quote_char == '"' && i + 1 < flags.size() &&
                               (flags[i + 1] == '"' || flags[i + 1] == '\\')) {
                        current += flags[++i];
                    } else {
                        current += ch;
                    }
                    in_token = true;
                } else if (ch == '"' || ch == '\'') {
                    quote_char = ch;
                    in_token = true;
                } else if (ch == '\\' && i + 1 < flags.size()) {
                    current += flags[++i];
                    in_token = true;
                } else if (std::isspace(static_cast<unsigned char>(ch))) {
                    if (in_token) {
                        out.push_back(std::move(current));
                        current.clear();
                        in_token = false;
                    }
                } else {
                    current += ch;
                    in_token = true;
                }
            }
            if (quote_char) throw std::invalid_argument("Unclosed quote in compiler flags.");
            if (in_token) out.push_back(std::move(current));
            return out;
        }

    #if defined(_WIN32)
        std::wstring quote_win32_arg(const std::wstring& arg) {
            if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) return arg;
            std::wstring out = L"\"";
            for (auto it = arg.begin();; ++it) {
                size_t backslashes = 0;
                while (it != arg.end() && *it == L'\\') {
                    ++it;
                    ++backslashes;
                }
                if (it == arg.end()) {
                    out.append(backslashes * 2, L'\\');
                    break;
                }
                if (*it == L'"') {
                    out.append(backslashes * 2 + 1, L'\\');
                    out.push_back(L'"');
                } else {
                    out.append(backslashes, L'\\');
                    out.push_back(*it);
                }
            }
            out.push_back(L'"');
            return out;
        }

        std::wstring utf8_to_wide(const std::string& s) {
            return utf8_path(s).wstring();
        }
    #endif

        // Runs `argv` directly without invoking a shell (`/bin/sh` or `cmd.exe`), redirecting
        // stdout and stderr to `log_path` (or /dev/null / NUL when empty).
        int run_process(const std::vector<std::string>& argv, const std::filesystem::path& log_path = {}) {
            if (argv.empty()) return -1;
        #if defined(_WIN32)
            std::wstring cmdline;
            for (size_t i = 0; i < argv.size(); i++) {
                if (i) cmdline += L' ';
                cmdline += quote_win32_arg(utf8_to_wide(argv[i]));
            }
            SECURITY_ATTRIBUTES sa{};
            sa.nLength = sizeof(sa);
            sa.bInheritHandle = TRUE;
            HANDLE hIn = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hIn == INVALID_HANDLE_VALUE) return -1;
            const std::wstring target = log_path.empty() ? std::wstring(L"NUL") : log_path.wstring();
            HANDLE hLog = CreateFileW(target.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
                                      CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (hLog == INVALID_HANDLE_VALUE) {
                CloseHandle(hIn);
                return -1;
            }
            SIZE_T attr_size = 0;
            InitializeProcThreadAttributeList(nullptr, 1, 0, &attr_size);
            if (attr_size == 0) {
                CloseHandle(hIn);
                CloseHandle(hLog);
                return -1;
            }
            std::vector<char> attr_buf(attr_size);
            auto* attr_list = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attr_buf.data());
            if (!InitializeProcThreadAttributeList(attr_list, 1, 0, &attr_size)) {
                CloseHandle(hIn);
                CloseHandle(hLog);
                return -1;
            }
            HANDLE handles[2] = {hIn, hLog};
            if (!UpdateProcThreadAttribute(attr_list, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                           handles, sizeof(handles), nullptr, nullptr)) {
                DeleteProcThreadAttributeList(attr_list);
                CloseHandle(hIn);
                CloseHandle(hLog);
                return -1;
            }
            STARTUPINFOEXW si{};
            si.StartupInfo.cb = sizeof(si);
            si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
            si.StartupInfo.hStdInput = hIn;
            si.StartupInfo.hStdOutput = hLog;
            si.StartupInfo.hStdError = hLog;
            si.lpAttributeList = attr_list;
            PROCESS_INFORMATION pi{};
            const BOOL ok = CreateProcessW(nullptr, cmdline.data(), nullptr, nullptr, TRUE,
                                           CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT,
                                           nullptr, nullptr, &si.StartupInfo, &pi);
            DeleteProcThreadAttributeList(attr_list);
            CloseHandle(hIn);
            CloseHandle(hLog);
            if (!ok) return -1;
            WaitForSingleObject(pi.hProcess, INFINITE);
            DWORD code = 1;
            GetExitCodeProcess(pi.hProcess, &code);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
            return static_cast<int>(code);
        #else
            posix_spawn_file_actions_t actions;
            if (posix_spawn_file_actions_init(&actions) != 0) return -1;
            const std::string target = log_path.empty() ? std::string("/dev/null") : log_path.string();
            const int open_rc = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, target.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            const int dup_rc = open_rc == 0 ? posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO) : -1;
            if (open_rc != 0 || dup_rc != 0) {
                posix_spawn_file_actions_destroy(&actions);
                return -1;
            }
            std::vector<char*> c_argv;
            c_argv.reserve(argv.size() + 1);
            for (const auto& a : argv) c_argv.push_back(const_cast<char*>(a.c_str()));
            c_argv.push_back(nullptr);
            #if defined(__APPLE__)
            char** env = *_NSGetEnviron();
            #else
            char** env = environ;
            #endif
            pid_t pid = 0;
            const int spawn_rc = posix_spawnp(&pid, argv[0].c_str(), &actions, nullptr, c_argv.data(), env);
            posix_spawn_file_actions_destroy(&actions);
            if (spawn_rc != 0) return -1;
            int status = 0;
            while (waitpid(pid, &status, 0) < 0) {
                if (errno != EINTR) return -1;
            }
            return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        #endif
        }

    #if defined(_WIN32)
        constexpr const char* kLibraryExtension = ".dll";
    #else
        constexpr const char* kLibraryExtension = ".so";
    #endif

    #if defined(_WIN32)
        #define LIGNUM_OS "windows"
    #elif defined(__APPLE__)
        #define LIGNUM_OS "macos"
    #elif defined(__linux__)
        #define LIGNUM_OS "linux"
    #else
        #define LIGNUM_OS "unknown"
    #endif
    #if defined(__x86_64__) || defined(_M_X64)
        #define LIGNUM_ARCH "x86_64"
    #elif defined(__aarch64__) || defined(_M_ARM64)
        #define LIGNUM_ARCH "arm64"
    #elif defined(__i386__) || defined(_M_IX86)
        #define LIGNUM_ARCH "x86"
    #else
        #define LIGNUM_ARCH "unknown"
    #endif

        // Unique per call and process: names of temporary files and folders.
        std::string unique_suffix() {
            static std::atomic<uint64_t> counter{0};
            std::random_device device;
            const uint64_t v = (uint64_t{device()} << 32 ^ device()) ^ (counter++ * 0x9e3779b97f4a7c15ULL) ^
                               static_cast<uint64_t>(Clock::now().time_since_epoch().count());
            char text[24];
            std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(v));
            return text;
        }

        // A private folder for one build, removed when it goes out of scope, whatever happens.
        struct BuildDir {
            std::filesystem::path path;
            BuildDir() : path(std::filesystem::temp_directory_path() / ("lignum-build-" + unique_suffix())) {
                std::filesystem::create_directories(path);
            }
            ~BuildDir() {
                std::error_code ec;
                std::filesystem::remove_all(path, ec);
            }
            BuildDir(const BuildDir&) = delete;
            BuildDir& operator=(const BuildDir&) = delete;
        };

        // Keeps the log of a failed build (its folder is removed) and throws with its path and end.
        [[noreturn]] void build_failed(const std::string& what, const std::filesystem::path& log) {
            namespace fs = std::filesystem;
            std::error_code ec;
            const fs::path kept = log.parent_path().parent_path() / (log.parent_path().filename().string() + ".log");
            fs::copy_file(log, kept, fs::copy_options::overwrite_existing, ec);
            std::ifstream in(log, std::ios::binary);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            if (text.size() > 2000) text = "..." + text.substr(text.size() - 2000);
            throw std::runtime_error(what + (ec ? std::string() : " (log: " + kept.string() + ")") + (text.empty() ? "" : ":\n" + text));
        }

        // The C compiler and how to drive it.
        struct Toolchain {
            std::string compiler;
            bool msvc = false;          // cl / clang-cl command line; otherwise gcc / clang
            std::filesystem::path vcvars;  // Windows: vcvarsall.bat path when discovered via vswhere
            std::string name() const { return vcvars.empty() ? compiler : compiler + " (Visual Studio)"; }
        };

        bool msvc_style(const std::string& compiler) {
            std::string base = utf8_path(compiler).filename().string();
            std::transform(base.begin(), base.end(), base.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            return base == "cl" || base == "cl.exe" || base == "clang-cl" || base == "clang-cl.exe";
        }

        bool responds(const Toolchain& t) {
            if (!t.vcvars.empty()) return std::filesystem::exists(t.vcvars);
            return run_process({t.compiler, t.msvc ? "/?" : "--version"}) == 0;
        }

    #if defined(_WIN32)
        // vcvarsall.bat of the newest Visual Studio with the C++ tools, found with vswhere.
        std::filesystem::path visual_studio_vcvars() {
            const char* root = std::getenv("ProgramFiles(x86)");
            if (!root) return {};
            const std::filesystem::path vswhere = std::filesystem::path(root) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe";
            if (!std::filesystem::exists(vswhere)) return {};
            const auto out = std::filesystem::temp_directory_path() / ("lignum_vswhere_" + unique_suffix() + ".txt");
            const int rc = run_process({vswhere.string(), "-latest", "-products", "*", "-property", "installationPath"}, out);
            std::string path;
            if (rc == 0) {
                std::ifstream in(out);
                std::getline(in, path);
            }
            std::error_code ec;
            std::filesystem::remove(out, ec);
            while (!path.empty() && (path.back() == '\r' || path.back() == ' ' || path.back() == '\n')) path.pop_back();
            if (path.empty()) return {};
            const auto vcvars = utf8_path(path) / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat";
            return std::filesystem::exists(vcvars) ? vcvars : std::filesystem::path{};
        }

        std::string quote_rsp_arg(const std::string& arg) {
            std::string out = "\"";
            for (char c : arg) {
                if (c == '"' || c == '\\') out += '\\';
                out += c;
            }
            out += '"';
            return out;
        }
    #endif

        // "auto": cc on POSIX; on Windows cl on PATH, Visual Studio (via vswhere), gcc, clang.
        Toolchain find_toolchain(const std::string& requested) {
            std::vector<Toolchain> candidates;
            if (!requested.empty() && requested != "auto") {
                candidates.push_back({requested, msvc_style(requested), {}});
            } else {
            #if defined(_WIN32)
                candidates.push_back({"cl", true, {}});
                const auto vcvars = visual_studio_vcvars();
                if (!vcvars.empty()) candidates.push_back({"cl", true, vcvars});
                candidates.push_back({"gcc", false, {}});
                candidates.push_back({"clang", false, {}});
            #else
                candidates.push_back({"cc", false, {}});
            #endif
            }
            for (const auto& t : candidates) {
                if (responds(t)) return t;
            }
            throw std::runtime_error("C compiler '" + (requested.empty() ? std::string("auto") : requested) +
                                     "' not found; install one (gcc, clang, or Visual Studio with C++ tools on Windows) "
                                     "or load a library compiled elsewhere.");
        }

        // Compiles the sources (in parallel across a dynamic worker pool, largest TU first) and links them into `library`, all inside `dir`.
        void build(const Toolchain& t, const std::string& flags, const std::vector<std::filesystem::path>& c_files,
                   const std::vector<size_t>& source_sizes,
                   const std::filesystem::path& dir, const std::filesystem::path& library, size_t max_workers) {
            const std::filesystem::path log = dir / "build.log";
            const std::vector<std::string> parsed_flags = split_flags(flags);
            if (t.msvc) {
                // One command: /MP compiles the files in parallel, /LD links the DLL.
                std::vector<std::string> args = {"/nologo"};
                if (parsed_flags.empty()) args.push_back("/O2");
                else args.insert(args.end(), parsed_flags.begin(), parsed_flags.end());
                args.push_back("/LD");
                args.push_back("/MP");
                args.push_back("/Fo" + dir.string() + "\\");
                args.push_back("/Fe" + library.string());
                for (const auto& c : c_files) args.push_back(c.string());
            #if defined(_WIN32)
                if (!t.vcvars.empty()) {
                    const std::filesystem::path rsp = dir / "cl.rsp";
                    {
                        std::ofstream rsp_out(rsp, std::ios::binary);
                        for (const auto& a : args) rsp_out << quote_rsp_arg(a) << "\n";
                        if (!rsp_out) build_failed("Writing response file failed", log);
                    }
                    const std::filesystem::path bat = dir / "run_vs.bat";
                    {
                        #if defined(_M_ARM64)
                        const char* arch = "arm64";
                        #else
                        const char* arch = "x64";
                        #endif
                        std::ofstream bat_out(bat, std::ios::binary);
                        bat_out << "@echo off\r\ncall \"" << t.vcvars.string() << "\" " << arch << " > NUL || exit /b 1\r\n\""
                                << t.compiler << "\" @\"" << rsp.string() << "\"\r\n";
                        if (!bat_out) build_failed("Writing Visual Studio wrapper failed", log);
                    }
                    if (run_process({"cmd.exe", "/d", "/c", bat.string()}, log) != 0) {
                        build_failed("Compiling the generated code failed", log);
                    }
                    return;
                }
            #endif
                std::vector<std::string> argv = {t.compiler};
                argv.insert(argv.end(), args.begin(), args.end());
                if (run_process(argv, log) != 0) build_failed("Compiling the generated code failed", log);
                return;
            }
            std::vector<std::string> objects(c_files.size());
            std::vector<std::vector<std::string>> argvs(c_files.size());
            std::vector<int> status(c_files.size(), 0);
            std::vector<size_t> order(c_files.size());
            for (size_t p = 0; p < c_files.size(); p++) {
                order[p] = p;
                objects[p] = (dir / (c_files[p].stem().string() + ".o")).string();
                auto& argv = argvs[p];
                argv.push_back(t.compiler);
                if (parsed_flags.empty()) {
                    argv.push_back("-O2");
                } else {
                    argv.insert(argv.end(), parsed_flags.begin(), parsed_flags.end());
                }
            #if !defined(_WIN32)
                argv.push_back("-fPIC");
            #endif
                argv.push_back("-c");
                argv.push_back(c_files[p].string());
                argv.push_back("-o");
                argv.push_back(objects[p]);
            }
            // Longest-Processing-Time (LPT) order: largest source files start first.
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return source_sizes[a] > source_sizes[b]; });
            const size_t n_workers = std::clamp<size_t>(max_workers, 1, c_files.size());
            std::atomic<size_t> next{0};
            std::vector<std::thread> workers;
            workers.reserve(n_workers);
            for (size_t w = 0; w < n_workers; w++) {
                workers.emplace_back([&next, &order, &argvs, &objects, &status] {
                    while (true) {
                        const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= order.size()) break;
                        const size_t p = order[idx];
                        try {
                            status[p] = run_process(argvs[p], std::filesystem::path(objects[p] + ".log"));
                        } catch (...) {
                            status[p] = -1;
                        }
                    }
                });
            }
            for (auto& w : workers) w.join();
            if (std::any_of(status.begin(), status.end(), [](int s) { return s != 0; })) {
                std::ofstream out(log, std::ios::binary);
                for (size_t p = 0; p < c_files.size(); p++) {
                    if (status[p] != 0) out << std::ifstream(objects[p] + ".log", std::ios::binary).rdbuf();
                }
                out.close();
                build_failed("Compiling the generated code failed", log);
            }
            std::vector<std::string> link = {t.compiler, "-shared", "-o", library.string()};
            link.insert(link.end(), objects.begin(), objects.end());
            if (run_process(link, log) != 0) build_failed("Linking the generated code failed", log);
        }

        // Version of the generated functions' interface and semantics; bump on any change to the
        // generator that old libraries would not match.
        constexpr uint32_t kAbi = 1;

        // FNV-1a, 64 bit: stable across runs and platforms of the same byte order.
        class Fnv {
            public:
                void bytes(const void* data, size_t n) {
                    const auto* p = static_cast<const unsigned char*>(data);
                    for (size_t i = 0; i < n; i++) h_ = (h_ ^ p[i]) * 0x100000001b3ULL;
                }
                template <typename T>
                void array(const T* data, size_t n) {
                    value(uint64_t{n});
                    if (n) bytes(data, n * sizeof(T));
                }
                template <typename T>
                void value(T v) { bytes(&v, sizeof(v)); }
                uint64_t get() const { return h_; }

            private:
                uint64_t h_ = 0xcbf29ce484222325ULL;
        };

        std::string hex16(uint64_t v) {
            char text[24];
            std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(v));
            return text;
        }

        // Moves a built library to `target`: a copy under a unique name in the target's folder,
        // then an atomic rename, so no process sees a half-written file. Returns false when the
        // rename failed but `target` exists: another process installed it first (Windows keeps a
        // loaded library locked).
        bool install(const std::filesystem::path& built, const std::filesystem::path& target) {
            namespace fs = std::filesystem;
            const fs::path tmp = target.string() + ".tmp-" + unique_suffix();
            fs::copy_file(built, tmp);
            std::error_code ec;
            fs::rename(tmp, target, ec);
            if (!ec) return true;
            std::error_code ignored;
            fs::remove(tmp, ignored);
            if (fs::exists(target, ignored)) return false;
            throw std::runtime_error("Cannot write " + target.string() + ": " + ec.message());
        }

        std::string hex(uint64_t v) {
            char text[32];
            std::snprintf(text, sizeof(text), "0x%016llxULL", static_cast<unsigned long long>(v));
            return text;
        }

        std::atomic<bool> g_any_compiled{false};
        constexpr size_t kCompileTargetLockStripes = 64;
        std::mutex g_compile_target_locks[kCompileTargetLockStripes];

        std::mutex& compile_target_lock_for(const std::string& target_path) {
            return g_compile_target_locks[std::hash<std::string>{}(target_path) % kCompileTargetLockStripes];
        }

        void* open_handle(const std::string& library) {
        #if defined(_WIN32)
            // LoadLibrary appends ".dll" to a name without an extension; a trailing dot prevents it.
            const std::filesystem::path p = utf8_path(library);
            std::wstring name = p.wstring();
            if (!p.has_extension()) name += L".";
            void* handle = static_cast<void*>(LoadLibraryW(name.c_str()));
            if (!handle) {
                throw std::runtime_error("LoadLibrary failed for " + library + " (error " + std::to_string(GetLastError()) +
                                         "); is it a library for " + compiled_platform() + "?");
            }
        #else
            void* handle = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (!handle) throw std::runtime_error(std::string("dlopen failed: ") + dlerror() + "; is it a library for " + compiled_platform() + "?");
        #endif
            return handle;
        }

        void* raw_symbol(void* handle, const std::string& name) {
        #if defined(_WIN32)
            return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name.c_str()));
        #else
            return dlsym(handle, name.c_str());
        #endif
        }

        template <typename T>
        const T* symbol(void* handle, const std::string& name, const std::string& library) {
            const auto* p = reinterpret_cast<const T*>(raw_symbol(handle, name));
            if (!p) throw std::runtime_error(name + " not found in " + library + " (not a lignum compiled library?)");
            return p;
        }

        std::shared_ptr<CompiledForest> open_library(const Model& model, const std::string& library) {
            auto compiled = std::make_shared<CompiledForest>();
            compiled->library = library;
            compiled->handle = open_handle(library);
            const uint32_t abi = *symbol<uint32_t>(compiled->handle, "lignum_abi", library);
            if (abi != kAbi) {
                throw std::runtime_error(library + " was generated by another lignum version (ABI " + std::to_string(abi) +
                                         ", expected " + std::to_string(kAbi) + "); compile the model again.");
            }
            if (*symbol<uint64_t>(compiled->handle, "lignum_fingerprint", library) != compiled_fingerprint(model)) {
                throw std::runtime_error(library + " was compiled from a different model; compile this model again.");
            }
            const uint32_t n_blocks = *symbol<uint32_t>(compiled->handle, "lignum_n_blocks", library);
            for (uint32_t b = 0; b < n_blocks; b++) {
                compiled->blocks.push_back(reinterpret_cast<CompiledForest::BlockFn>(
                    const_cast<void*>(static_cast<const void*>(symbol<char>(compiled->handle, "lignum_block_" + std::to_string(b), library)))));
            }
            compiled->bin = reinterpret_cast<CompiledForest::BinFn>(
                const_cast<void*>(static_cast<const void*>(symbol<char>(compiled->handle, "lignum_bin", library))));
            g_any_compiled.store(true, std::memory_order_release);
            return compiled;
        }

    } // namespace

    CompiledForest::~CompiledForest() {
        if (!handle) return;
    #if defined(_WIN32)
        FreeLibrary(static_cast<HMODULE>(handle));
    #else
        dlclose(handle);
    #endif
    }

    uint64_t compiled_fingerprint(const Model& model) {
        if (!model.binned) throw std::runtime_error("Compiled mode needs the binned kernel (load with binned=True).");
        const BinnedForest& f = *model.binned;
        Fnv h;
        h.value(kAbi);
        h.value(model.n_outputs);
        h.value(uint8_t{model.float32});
        h.array(f.nodes, f.n_nodes);
        h.array(f.roots, f.n_trees);
        h.array(f.feature_of, f.n_features);
        h.array(f.feature_kind, f.n_features);
        h.array(f.zero_bin, f.n_features);
        h.array(f.cut_offsets, f.n_features + 1);
        h.array(f.cuts, f.n_cuts);
        h.value(f.decision_words);
        h.array(model.leaf_values, model.n_leaves);
        if (model.n_outputs > 1) h.array(model.tree_outputs, model.n_offsets);
        if (f.n_onodes > 0 || f.n_q16 > 0 || f.has_ctr_features || f.sym != nullptr) {
            // miter models only, so the fingerprints of other models stay as they were.
            h.array(f.tree_kind, f.n_trees);
            h.array(f.onodes, f.n_onodes);
            h.array(f.q16_columns, f.n_q16);
            h.value(uint8_t{f.sym != nullptr});
            for (size_t q = 0; q < f.n_q16; q++) {
                const uint32_t col = f.q16_columns[q];
                h.value(model.quantizers[col].lo);
                h.value(model.quantizers[col].scale);
                h.value(model.quantizer_constant[col]);
                if (model.quantizer_knot_offsets) {
                    const uint32_t lo = model.quantizer_knot_offsets[col];
                    const uint32_t hi = model.quantizer_knot_offsets[col + 1];
                    h.array(model.quantizer_knots + lo, hi - lo);
                } else {
                    h.value(uint64_t{0});
                }
            }
            if (f.has_ctr_features) {
                h.array(model.ctr_tables, model.n_ctr_tables);
                h.array(model.ctr_keys, model.n_ctr_keys);
                h.array(model.ctr_slots, model.n_ctr_slots);
                h.array(model.ctr_values, model.n_ctr_values);
            }
        }
        return h.get();
    }

    namespace {
        namespace fs = std::filesystem;

        // The per-user cache folder the environment names, or empty when there is none.
        std::string user_cache_dir() {
            const auto env = [](const char* name) {
                const char* value = std::getenv(name);
                return value ? std::string(value) : std::string();
            };
            if (const std::string dir = env("LIGNUM_CACHE_DIR"); !dir.empty()) return dir;
        #if defined(_WIN32)
            if (const std::string base = env("LOCALAPPDATA"); !base.empty()) return (fs::path(base) / "lignum" / "Cache").string();
        #elif defined(__APPLE__)
            if (const std::string home = env("HOME"); !home.empty()) return (fs::path(home) / "Library" / "Caches" / "lignum").string();
        #else
            if (const std::string base = env("XDG_CACHE_HOME"); fs::path(base).is_absolute()) return (fs::path(base) / "lignum").string();
            if (const std::string home = env("HOME"); !home.empty()) return (fs::path(home) / ".cache" / "lignum").string();
        #endif
            return "";
        }

        // Creates and locks the fallback cache in the temporary folder without TOCTOU races on
        // POSIX: mkdir(0700) then open(O_NOFOLLOW) + fstat + fchmod on the opened descriptor.
        void create_private_dir(const fs::path& dir) {
        #if !defined(_WIN32)  // %TEMP% is per user on Windows
            if (dir.has_parent_path()) {
                std::error_code ec;
                fs::create_directories(dir.parent_path(), ec);
            }
            if (mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) {
                throw std::runtime_error("Cannot create private compiled-library cache " + dir.string() + ".");
            }
            const int fd = open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
            auto bad = [&] {
                if (fd >= 0) close(fd);
                throw std::runtime_error("The compiled-library cache " + dir.string() + " is in the shared temporary folder (HOME and "
                                         "LIGNUM_CACHE_DIR are not set) and is not a folder only this user can write; set "
                                         "LIGNUM_CACHE_DIR, or pass library= to write the library to a chosen path.");
            };
            if (fd < 0) bad();
            struct stat st{};
            if (fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) bad();
            if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
                if (fchmod(fd, 0700) != 0 || fstat(fd, &st) != 0 || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) bad();
            }
            close(fd);
        #else
            fs::create_directories(dir);
        #endif
        }

        // CatBoost models have no compiled mode; other models need the binned kernel the code is made from.
        void require_compilable(const Model& model) {
            if (model.oblivious) throw std::runtime_error("CatBoost models have no compiled mode: their symmetric trees are branch-free already.");
            if (!model.binned) throw std::runtime_error("Compiled mode needs the binned kernel (load with binned=True).");
            if (model.symmetric_only) {
                throw std::logic_error("A model built from oblivious trees has no compiled mode: build it from complete trees.");
            }
        }
    } // namespace

    std::shared_ptr<const CompiledForest> load_compiled(const Model& model, const std::string& library) {
        require_compilable(model);
        const auto lib_path = utf8_path(library);
        if (std::filesystem::is_directory(lib_path)) {
            const auto file = lib_path / compiled_library_name(model);
            if (!std::filesystem::exists(file)) {
                throw std::runtime_error("Compiled library not found: no " + compiled_library_name(model) + " (this model on " +
                                         compiled_platform() + ") in " + library);
            }
            return open_library(model, file.string());
        }
        if (!std::filesystem::exists(lib_path)) throw std::runtime_error("Compiled library not found: " + library);
        return open_library(model, library);
    }

    std::shared_ptr<const CompiledForest> compile_forest(const Model& model, const CompileOptions& options, CompileStats* stats) {
        require_compilable(model);
        const BinnedForest& f = *model.binned;
        CompileStats local;
        CompileStats& st = stats ? *stats : local;

        // 1. Generate C. Trees are grouped into blocks; a block function walks its trees for every
        // row of a chunk, so the code of one block stays hot in the instruction cache and branch
        // predictor (one pass over all trees per row thrashes both). Each row's sum is carried
        // across blocks in `out`, in model order, so results stay bit-identical.
        auto t0 = Clock::now();
        const size_t block_trees = std::max<size_t>(1, options.block_trees);
        const size_t n_blocks = std::max<size_t>(1, (f.n_trees + block_trees - 1) / block_trees);
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        const size_t max_jobs = options.jobs > 0 ? static_cast<size_t>(options.jobs) : hw;
        std::vector<size_t> numeric;
        numeric.reserve(f.n_features);
        for (size_t j = 0; j < f.n_features; j++) {
            if (f.feature_kind[j] == feature_kind::Numeric) numeric.push_back(j);
        }
        const size_t n_bin_groups = numeric.size() > kBinGroupThreshold ? (numeric.size() + kBinGroupFeatures - 1) / kBinGroupFeatures : 0;
        const size_t parts = std::clamp<size_t>(max_jobs, 1, std::max(n_blocks, n_bin_groups));
        const size_t K = model.n_outputs;
        std::vector<std::string> sources;
        sources.reserve(parts);
        Generator gen(f, model.leaf_values, model.float32);
        const char* acc = gen.acc();
        for (size_t p = 0; p < parts; p++) {
            std::ostringstream src;
            src << kPrelude;
            if (n_bin_groups > 0) {
                binning_groups(src, f, numeric, n_bin_groups * p / parts, n_bin_groups * (p + 1) / parts);
            }
            if (p == 0) {
                src << "LIGNUM_EXPORT const uint32_t lignum_abi = " << kAbi << ";\n"
                    << "LIGNUM_EXPORT const uint64_t lignum_fingerprint = " << hex(compiled_fingerprint(model)) << ";\n"
                    << "LIGNUM_EXPORT const uint32_t lignum_n_blocks = " << n_blocks << ";\n";
                binning_entry(src, model, f, numeric, n_bin_groups);
            }
            for (size_t b = n_blocks * p / parts; b < n_blocks * (p + 1) / parts; b++) {
                const size_t begin = b * block_trees, end = std::min(begin + block_trees, f.n_trees);
                std::vector<bool> outputs(K, false), locals(f.n_features, false);
                std::vector<size_t> uses(f.n_features, 0);
                for (size_t t = begin; t < end; t++) {
                    gen.count_locals(t, uses);
                    if (K > 1 && model.tree_outputs[t] == tree_output::All) {
                        std::fill(outputs.begin(), outputs.end(), true);
                    } else {
                        outputs[K > 1 ? model.tree_outputs[t] : 0] = true;
                    }
                }
                // Locals for the most used features only: more than the registers would be
                // spilled to the stack and reloaded anyway.
                std::vector<size_t> order(f.n_features);
                for (size_t j = 0; j < order.size(); j++) order[j] = j;
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b2) { return uses[a] > uses[b2]; });
                for (size_t k = 0; k < std::min<size_t>(kMaxLocals, order.size()); k++) {
                    if (uses[order[k]]) locals[order[k]] = true;
                }
                gen.set_locals(&locals);
                gen.begin_block();
                std::ostringstream body;
                for (size_t t = begin; t < end; t++) {
                    const bool vector_tree = K > 1 && model.tree_outputs[t] == tree_output::All;
                    gen.tree(body, t, vector_tree ? std::string() : "s" + std::to_string(K > 1 ? model.tree_outputs[t] : 0),
                             vector_tree ? K : 1);
                }
                // Leaves of the block in a table: one load per leaf instead of a 64-bit constant
                // built in the code (mov + 3 movk + fmov). M4, 1 thread: Covertype 488 -> 435 ms,
                // Bank 51.8 -> 46.8 ms. The empty asm hides the contents, so the compiler loads
                // the leaves instead of folding them back into constants.
                src << "static const " << acc << " leaves_" << b << "[" << std::max<size_t>(1, gen.table().size()) << "] = {";
                if (gen.table().empty()) {
                    src << "0.0";
                } else {
                    for (size_t k = 0; k < gen.table().size(); k++) src << (k ? ", " : "") << (model.float32 ? "(float)" : "") << literal(gen.table()[k]);
                }
                src << "};\n"
                    << "LIGNUM_EXPORT void lignum_block_" << b << "(const uint16_t* restrict codes, const uint64_t* restrict decisions, size_t n, double* restrict out) {\n"
                    << "  const " << acc << "* restrict L = leaves_" << b << "; LIGNUM_KEEP(L);\n";
                src << "  for (size_t i = 0; i < n; i++) {\n"
                    << "    const uint16_t* restrict c = codes + i * " << f.row_codes() << ";\n"
                    << "    const uint64_t* restrict d = decisions" << (f.decision_words ? " + i * " + std::to_string(f.decision_words) : std::string()) << ";\n"
                    << "    (void)c; (void)d;\n";
                for (size_t k = 0; k < K; k++) {
                    if (outputs[k]) src << "    " << acc << " s" << k << " = (" << acc << ")out[i * " << K << " + " << k << "];\n";
                }
                for (size_t j = 0; j < locals.size(); j++) {
                    if (locals[j]) src << "    int32_t v" << j << " = (int16_t)c[" << j << "]; LIGNUM_KEEP(v" << j << ");\n";
                }
                src << body.str();
                for (size_t k = 0; k < K; k++) {
                    if (outputs[k]) src << "    out[i * " << K << " + " << k << "] = (double)s" << k << ";\n";
                }
                src << "  }\n}\n";
            }
            sources.push_back(src.str());
        }
        st.codegen_ms = ms_since(t0);

        // The cache key: everything the library is built from, and where it runs.
        Fnv key;
        key.value(kAbi);
        for (const std::string* text : {&options.compiler, &options.flags}) key.array(text->data(), text->size());
        key.array(compiled_platform(), std::strlen(compiled_platform()));
        st.source_bytes = 0;
        for (const auto& s : sources) {
            key.array(s.data(), s.size());
            st.source_bytes += s.size();
        }

        // 2. Where the library goes: exactly where asked (always built), or the cache.
        namespace fs = std::filesystem;
        const bool requested = !options.library.empty();
        fs::path target;
        if (requested) {
            target = utf8_path(options.library);
            const char last = options.library.back();
            if (fs::is_directory(target) || last == '/' || last == '\\') {
                fs::create_directories(target);
                // One spelling whether or not the folder ended in a separator ("libs/" or "libs").
                target = (target.parent_path() / target.filename() / compiled_library_name(model)).make_preferred();
            } else if (target.has_parent_path()) {
                fs::create_directories(target.parent_path());
            }
        } else {
            const fs::path dir = options.cache_dir.empty() ? utf8_path(default_cache_dir()) : utf8_path(options.cache_dir);
            if (options.cache_dir.empty() && user_cache_dir().empty()) create_private_dir(dir);
            else fs::create_directories(dir);
            target = dir / ("lignum_" + hex16(key.get()) + "_" + compiled_platform() + kLibraryExtension);
        }
        st.library = target.string();

        t0 = Clock::now();
        {
            std::lock_guard<std::mutex> build_lock(compile_target_lock_for(st.library));
            if (!requested && fs::exists(target)) {
                try {
                    auto compiled = open_library(model, st.library);
                    st.cached = true;
                    st.compile_ms = ms_since(t0);
                    return compiled;
                } catch (const std::runtime_error&) {
                    std::error_code ec;
                    fs::remove(target, ec);  // damaged or stale: build it again
                }
            }

            // 3. Build in a private folder, then move the library into place.
            const Toolchain toolchain = find_toolchain(options.compiler);
            const BuildDir dir;
            std::vector<fs::path> c_files(sources.size());
            std::vector<size_t> source_sizes(sources.size());
            for (size_t p = 0; p < sources.size(); p++) {
                c_files[p] = dir.path / ("lignum_" + std::to_string(p) + ".c");
                source_sizes[p] = sources[p].size();
                std::ofstream out(c_files[p], std::ios::binary);
                out.write(sources[p].data(), static_cast<std::streamsize>(sources[p].size()));
                out.close();
                if (!out) throw std::runtime_error("Failed to write generated C source: " + c_files[p].string());
            }
            const fs::path built = dir.path / (std::string("lignum") + kLibraryExtension);
            build(toolchain, options.flags, c_files, source_sizes, dir.path, built, max_jobs);
            if (!install(built, target) && requested) {
                throw std::runtime_error("Cannot replace " + st.library + "; is it loaded by a running process?");
            }
            st.compiler = toolchain.name();
        }
        st.compile_ms = ms_since(t0);

        t0 = Clock::now();
        auto compiled = open_library(model, st.library);
        st.load_ms = ms_since(t0);
        return compiled;
    }

    std::string default_cache_dir() {
        if (std::string dir = user_cache_dir(); !dir.empty()) return dir;
        // No folder of the user's own (e.g. a container without HOME): one per user in the
        // temporary folder, used only while it is private (require_private).
    #if defined(_WIN32)
        return (fs::temp_directory_path() / "lignum-cache").string();
    #else
        return (fs::temp_directory_path() / ("lignum-cache-" + std::to_string(geteuid()))).string();
    #endif
    }

    size_t clear_compiled_cache(const std::string& cache_dir) {
        namespace fs = std::filesystem;
        const fs::path dir = cache_dir.empty() ? utf8_path(default_cache_dir()) : utf8_path(cache_dir);
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) return 0;
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (entry.is_regular_file(ec) && entry.path().filename().string().rfind("lignum_", 0) == 0) files.push_back(entry.path());
        }
        size_t removed = 0;
        for (const auto& f : files) removed += fs::remove(f, ec) ? 1 : 0;
        return removed;
    }

    std::string compiled_library_name(const Model& model) {
        return "lignum_" + hex16(compiled_fingerprint(model)) + "_" + compiled_platform() + kLibraryExtension;
    }

    const char* compiled_platform() { return LIGNUM_OS "-" LIGNUM_ARCH; }

    namespace {
        constexpr size_t kCompiledLockStripes = 64;
        std::mutex g_compiled_locks[kCompiledLockStripes];

        std::mutex& compiled_lock_for(const Model& model) {
            return g_compiled_locks[(reinterpret_cast<uintptr_t>(&model) >> 4) % kCompiledLockStripes];
        }
    } // namespace

    std::shared_ptr<const CompiledForest> get_compiled(const Model& model) {
        if (!g_any_compiled.load(std::memory_order_acquire)) return nullptr;
        std::lock_guard<std::mutex> lock(compiled_lock_for(model));
        return model.compiled;
    }

    void set_compiled(Model& model, std::shared_ptr<const CompiledForest> compiled) {
        std::lock_guard<std::mutex> lock(compiled_lock_for(model));
        model.compiled = std::move(compiled);
        if (model.compiled) g_any_compiled.store(true, std::memory_order_release);
    }

} // namespace lignum
