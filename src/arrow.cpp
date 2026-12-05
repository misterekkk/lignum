#include <lignum/lignum.hpp>
#include "catboost.hpp"
#include "categories.hpp"
#include "columns.hpp"
#include "validate.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
    #include <omp.h>
#endif

namespace lignum {

    namespace {

        // Rows a thread converts and predicts at once: the converted block is still in cache when
        // the trees read it. Large enough for the compiled mode's row chunks.
        constexpr int64_t kMaxBlockRows = 16384;
        constexpr int64_t kMinBlockRows = 256;
        // Bytes of converted rows written column by column before moving on (fits L1).
        constexpr size_t kTileBytes = 24 * 1024;

        enum class Kind { Null, Bool, Int8, UInt8, Int16, UInt16, Int32, UInt32, Int64, UInt64, Float32, Float64 };

        // One feature column of a record batch. Element i of the batch is element `offset + i` of
        // the column's buffers (the batch's offset plus the column's own).
        struct Column {
            Kind kind = Kind::Null;
            const uint8_t* validity = nullptr;  // null: no nulls
            const void* data = nullptr;
            int64_t offset = 0;
            // Dictionary columns of a model with categories of training: dictionary index -> code
            // of training (NaN: missing), see src/categories.hpp. Null: the index is the code.
            const double* remap = nullptr;
            int64_t remap_size = 0;

            bool valid(int64_t k) const { return !validity || ((validity[k >> 3] >> (k & 7)) & 1); }

            // The value as numpy's astype(float64) gives it (integers round to nearest); null is NaN.
            double value(int64_t i) const {
                const int64_t k = offset + i;
                if (kind == Kind::Null || !valid(k)) return std::numeric_limits<double>::quiet_NaN();
                switch (kind) {
                    case Kind::Bool:    return (static_cast<const uint8_t*>(data)[k >> 3] >> (k & 7)) & 1;
                    case Kind::Int8:    return static_cast<double>(static_cast<const int8_t*>(data)[k]);
                    case Kind::UInt8:   return static_cast<double>(static_cast<const uint8_t*>(data)[k]);
                    case Kind::Int16:   return static_cast<double>(static_cast<const int16_t*>(data)[k]);
                    case Kind::UInt16:  return static_cast<double>(static_cast<const uint16_t*>(data)[k]);
                    case Kind::Int32:   return static_cast<double>(static_cast<const int32_t*>(data)[k]);
                    case Kind::UInt32:  return static_cast<double>(static_cast<const uint32_t*>(data)[k]);
                    case Kind::Int64:   return static_cast<double>(static_cast<const int64_t*>(data)[k]);
                    case Kind::UInt64:  return static_cast<double>(static_cast<const uint64_t*>(data)[k]);
                    case Kind::Float32: return static_cast<double>(static_cast<const float*>(data)[k]);
                    case Kind::Float64: return static_cast<const double*>(data)[k];
                    default:            return std::numeric_limits<double>::quiet_NaN();
                }
            }
        };

        template <typename T>
        void fill_typed(const Column& c, int64_t begin, int64_t count, double* dst, size_t stride) {
            const T* data = static_cast<const T*>(c.data) + c.offset + begin;
            if (!c.validity) {
                if constexpr (std::is_same_v<T, double>) {
                    if (stride == 1) {
                        std::memcpy(dst, data, static_cast<size_t>(count) * sizeof(double));
                        return;
                    }
                }
                for (int64_t i = 0; i < count; i++) dst[static_cast<size_t>(i) * stride] = static_cast<double>(data[i]);
                return;
            }
            for (int64_t i = 0; i < count; i++) {
                const int64_t k = c.offset + begin + i;
                dst[static_cast<size_t>(i) * stride] = c.valid(k) ? static_cast<double>(data[i]) : std::numeric_limits<double>::quiet_NaN();
            }
        }

        // Dictionary indices through the column's recoding table; an index outside it is NaN.
        template <typename T>
        void fill_recoded(const Column& c, int64_t begin, int64_t count, double* dst, size_t stride) {
            const T* data = static_cast<const T*>(c.data) + c.offset + begin;
            const double nan = std::numeric_limits<double>::quiet_NaN();
            for (int64_t i = 0; i < count; i++) {
                // Signed indices keep their sign; an unsigned index above 2^63 turns negative: NaN.
                const int64_t index = static_cast<int64_t>(data[i]);  // NOLINT(bugprone-signed-char-misuse)
                double v = (index >= 0 && index < c.remap_size) ? c.remap[index] : nan;
                if (c.validity && !c.valid(c.offset + begin + i)) v = nan;
                dst[static_cast<size_t>(i) * stride] = v;
            }
        }

        // Rows [begin, begin + count) of column c into dst[i * stride]: one type dispatch per
        // column and block instead of per value.
        void fill(const Column& c, int64_t begin, int64_t count, double* dst, size_t stride) {
            if (c.remap) {
                switch (c.kind) {
                    case Kind::Int8:   return fill_recoded<int8_t>(c, begin, count, dst, stride);
                    case Kind::UInt8:  return fill_recoded<uint8_t>(c, begin, count, dst, stride);
                    case Kind::Int16:  return fill_recoded<int16_t>(c, begin, count, dst, stride);
                    case Kind::UInt16: return fill_recoded<uint16_t>(c, begin, count, dst, stride);
                    case Kind::Int32:  return fill_recoded<int32_t>(c, begin, count, dst, stride);
                    case Kind::UInt32: return fill_recoded<uint32_t>(c, begin, count, dst, stride);
                    case Kind::Int64:  return fill_recoded<int64_t>(c, begin, count, dst, stride);
                    case Kind::UInt64: return fill_recoded<uint64_t>(c, begin, count, dst, stride);
                    default: break;  // dictionary indices are integers (checked in column())
                }
            }
            switch (c.kind) {
                case Kind::Int8:    return fill_typed<int8_t>(c, begin, count, dst, stride);
                case Kind::UInt8:   return fill_typed<uint8_t>(c, begin, count, dst, stride);
                case Kind::Int16:   return fill_typed<int16_t>(c, begin, count, dst, stride);
                case Kind::UInt16:  return fill_typed<uint16_t>(c, begin, count, dst, stride);
                case Kind::Int32:   return fill_typed<int32_t>(c, begin, count, dst, stride);
                case Kind::UInt32:  return fill_typed<uint32_t>(c, begin, count, dst, stride);
                case Kind::Int64:   return fill_typed<int64_t>(c, begin, count, dst, stride);
                case Kind::UInt64:  return fill_typed<uint64_t>(c, begin, count, dst, stride);
                case Kind::Float32: return fill_typed<float>(c, begin, count, dst, stride);
                case Kind::Float64: return fill_typed<double>(c, begin, count, dst, stride);
                default:
                    for (int64_t i = 0; i < count; i++) dst[static_cast<size_t>(i) * stride] = c.value(begin + i);
            }
        }

        std::string column_name(const ArrowSchema& schema, size_t j) {
            const char* name = schema.name;
            return "column " + std::to_string(j) + (name && *name ? " ('" + std::string(name) + "')" : std::string());
        }

        bool kind_of(const char* format, Kind& kind) {
            if (!format || !format[0] || format[1]) return false;
            switch (format[0]) {
                case 'n': kind = Kind::Null; return true;
                case 'b': kind = Kind::Bool; return true;
                case 'c': kind = Kind::Int8; return true;
                case 'C': kind = Kind::UInt8; return true;
                case 's': kind = Kind::Int16; return true;
                case 'S': kind = Kind::UInt16; return true;
                case 'i': kind = Kind::Int32; return true;
                case 'I': kind = Kind::UInt32; return true;
                case 'l': kind = Kind::Int64; return true;
                case 'L': kind = Kind::UInt64; return true;
                case 'f': kind = Kind::Float32; return true;
                case 'g': kind = Kind::Float64; return true;
                default:  return false;
            }
        }

        // Dictionary-encoded columns give their indices: the category codes LightGBM and XGBoost
        // see for pandas categoricals.
        Column column(const ArrowSchema& schema, const ArrowArray& array, int64_t batch_offset, size_t j) {
            Column c;
            if (!kind_of(schema.format, c.kind) ||
                (schema.dictionary && (c.kind == Kind::Null || c.kind == Kind::Bool || c.kind == Kind::Float32 || c.kind == Kind::Float64))) {
                throw std::invalid_argument("Unsupported Arrow type '" + std::string(schema.format ? schema.format : "") + "' in " +
                                            column_name(schema, j) + "; expected a numeric, boolean or dictionary column.");
            }
            c.offset = batch_offset + array.offset;
            if (c.kind == Kind::Null) return c;
            if (array.n_buffers < 2) throw std::invalid_argument("Malformed Arrow array in " + column_name(schema, j) + ".");
            c.validity = array.null_count == 0 ? nullptr : static_cast<const uint8_t*>(array.buffers[0]);
            c.data = array.buffers[1];
            if (!c.data && array.length > 0) throw std::invalid_argument("Missing data buffer in " + column_name(schema, j) + ".");
            return c;
        }

        // Strings of an Arrow utf8 ('u'), large_utf8 ('U') or utf8_view ('vu') array, or binary
        // ('z', 'Z', 'vz') bytes, read in place.
        struct Strings {
            char kind = 0;  // 'u': int32 offsets, 'U': int64 offsets, 'v': 16-byte views
            const uint8_t* validity = nullptr;
            const int32_t* offsets32 = nullptr;
            const int64_t* offsets64 = nullptr;
            const char* data = nullptr;
            const uint8_t* views = nullptr;
            const ArrowArray* array = nullptr;
            int64_t offset = 0;

            bool valid(int64_t i) const {
                const int64_t k = offset + i;
                return !validity || ((validity[k >> 3] >> (k & 7)) & 1);
            }

            std::string_view at(int64_t i) const {
                const int64_t k = offset + i;
                if (kind == 'u') {
                    const int32_t begin = offsets32[k], end = offsets32[k + 1];
                    if (begin < 0 || end < begin || (end > begin && !data)) throw std::invalid_argument("Malformed Arrow string offsets.");
                    return {data + begin, static_cast<size_t>(end - begin)};
                }
                if (kind == 'U') {
                    const int64_t begin = offsets64[k], end = offsets64[k + 1];
                    if (begin < 0 || end < begin || (end > begin && !data)) throw std::invalid_argument("Malformed Arrow large string offsets.");
                    return {data + begin, static_cast<size_t>(end - begin)};
                }
                // View: int32 length; up to 12 bytes inline, else prefix, buffer index, offset.
                const uint8_t* view = views + 16 * k;
                int32_t length, buffer, start;
                std::memcpy(&length, view, 4);
                if (length < 0) throw std::invalid_argument("Malformed Arrow string view.");
                if (length <= 12) return {reinterpret_cast<const char*>(view + 4), static_cast<size_t>(length)};
                std::memcpy(&buffer, view + 8, 4);
                std::memcpy(&start, view + 12, 4);
                if (buffer < 0 || start < 0 || 2 + buffer >= array->n_buffers - 1 || !array->buffers[2 + buffer]) {
                    throw std::invalid_argument("Malformed Arrow string view.");
                }
                return {static_cast<const char*>(array->buffers[2 + buffer]) + start, static_cast<size_t>(length)};
            }
        };

        bool strings_of(const char* format, const ArrowArray& array, int64_t batch_offset, Strings& s) {
            if (!format) return false;
            const std::string_view f(format);
            if (f == "u" || f == "z") s.kind = 'u';
            else if (f == "U" || f == "Z") s.kind = 'U';
            else if (f == "vu" || f == "vz") s.kind = 'v';
            else return false;
            if (array.offset < 0 || array.length < 0 || array.n_buffers < (s.kind == 'v' ? 2 : 3) || !array.buffers) {
                throw std::invalid_argument("Malformed Arrow string array.");
            }
            if (array.length > 0 && !array.buffers[1]) throw std::invalid_argument("Malformed Arrow string array.");
            s.offset = batch_offset + array.offset;
            s.validity = array.null_count == 0 ? nullptr : static_cast<const uint8_t*>(array.buffers[0]);
            s.array = &array;
            if (s.kind == 'v') {
                s.views = static_cast<const uint8_t*>(array.buffers[1]);
            } else {
                if (s.kind == 'u') s.offsets32 = static_cast<const int32_t*>(array.buffers[1]);
                else               s.offsets64 = static_cast<const int64_t*>(array.buffers[1]);
                s.data = static_cast<const char*>(array.buffers[2]);
            }
            return true;
        }

        // CatBoost hashes integer categories as their decimal text.
        template <typename T>
        uint32_t integer_hash(T value) {
            std::array<char, 32> text{};  // any 64-bit integer fits
            const auto [end, ec] = std::to_chars(text.data(), text.data() + text.size(), value);
            (void)ec;
            return catboost_hash(std::string_view(text.data(), static_cast<size_t>(end - text.data())));
        }

        bool is_integer(Kind k) {
            return k == Kind::Int8 || k == Kind::UInt8 || k == Kind::Int16 || k == Kind::UInt16 || k == Kind::Int32 ||
                   k == Kind::UInt32 || k == Kind::Int64 || k == Kind::UInt64;
        }

        // Hash of element i of an integer column (exact for 64-bit values, unlike Column::value).
        uint32_t integer_hash_at(const Column& c, int64_t i) {
            const int64_t k = c.offset + i;
            switch (c.kind) {
                case Kind::Int8:   return integer_hash(static_cast<int>(static_cast<const int8_t*>(c.data)[k]));
                case Kind::UInt8:  return integer_hash(static_cast<unsigned>(static_cast<const uint8_t*>(c.data)[k]));
                case Kind::Int16:  return integer_hash(static_cast<int>(static_cast<const int16_t*>(c.data)[k]));
                case Kind::UInt16: return integer_hash(static_cast<unsigned>(static_cast<const uint16_t*>(c.data)[k]));
                case Kind::Int32:  return integer_hash(static_cast<const int32_t*>(c.data)[k]);
                case Kind::UInt32: return integer_hash(static_cast<const uint32_t*>(c.data)[k]);
                case Kind::Int64:  return integer_hash(static_cast<const int64_t*>(c.data)[k]);
                case Kind::UInt64: return integer_hash(static_cast<const uint64_t*>(c.data)[k]);
                default:           return 0;
            }
        }

        // A categorical column of a CatBoost model: strings, integers, or a dictionary of either
        // (hashed once per dictionary value). Values become CatBoost's category hashes.
        struct CatColumn {
            Strings strings;               // kind != 0: a string column
            Column integers;               // otherwise: integers, or the indices of a dictionary
            std::vector<double> dictionary;  // hashes of the dictionary values (dictionary columns)
            std::string name;

            [[noreturn]] void missing() const {
                throw std::invalid_argument("Categorical " + name + " has nulls; CatBoost needs a category in every row.");
            }

            double hash(int64_t i) const {
                if (strings.kind) {
                    if (!strings.valid(i)) missing();
                    return static_cast<double>(catboost_hash(strings.at(i)));
                }
                if (!integers.valid(integers.offset + i)) missing();
                if (dictionary.empty()) return static_cast<double>(integer_hash_at(integers, i));
                const double index = integers.value(i);
                if (!(index >= 0 && index < static_cast<double>(dictionary.size()))) {
                    throw std::invalid_argument("Dictionary index out of range in " + name + ".");
                }
                const double h = dictionary[static_cast<size_t>(index)];
                if (h < 0) missing();  // a null dictionary value
                return h;
            }
        };

        CatColumn cat_column(const ArrowSchema& schema, const ArrowArray& array, int64_t batch_offset, size_t j) {
            CatColumn c;
            c.name = column_name(schema, j);
            const auto unsupported = [&] {
                return std::invalid_argument("Categorical " + c.name + " must hold strings, integers or a dictionary of them (got Arrow type '" +
                                             std::string(schema.format ? schema.format : "") + "').");
            };
            if (schema.dictionary) {
                if (!array.dictionary) throw std::invalid_argument("Missing Arrow dictionary in " + c.name + ".");
                if (!kind_of(schema.format, c.integers.kind) || !is_integer(c.integers.kind)) throw unsupported();
                if (array.n_buffers < 2 || !array.buffers) throw std::invalid_argument("Malformed Arrow array in " + c.name + ".");
                c.integers.offset = batch_offset + array.offset;
                c.integers.validity = array.null_count == 0 ? nullptr : static_cast<const uint8_t*>(array.buffers[0]);
                c.integers.data = array.buffers[1];
                if (!c.integers.data && array.length > 0) throw std::invalid_argument("Missing data buffer in " + c.name + ".");
                const ArrowArray& dict = *array.dictionary;
                if (dict.offset < 0 || dict.length < 0) throw std::invalid_argument("Malformed Arrow dictionary in " + c.name + ".");
                Strings values;
                Column ints;
                c.dictionary.resize(static_cast<size_t>(dict.length));
                if (strings_of(schema.dictionary->format, dict, 0, values)) {
                    for (int64_t k = 0; k < dict.length; k++) {
                        c.dictionary[static_cast<size_t>(k)] = values.valid(k) ? static_cast<double>(catboost_hash(values.at(k))) : -1.0;
                    }
                } else if (kind_of(schema.dictionary->format, ints.kind) && is_integer(ints.kind) && dict.n_buffers >= 2 && dict.buffers) {
                    ints.offset = dict.offset;
                    ints.validity = dict.null_count == 0 ? nullptr : static_cast<const uint8_t*>(dict.buffers[0]);
                    ints.data = dict.buffers[1];
                    if (!ints.data && dict.length > 0) throw std::invalid_argument("Missing dictionary buffer in " + c.name + ".");
                    for (int64_t k = 0; k < dict.length; k++) {
                        c.dictionary[static_cast<size_t>(k)] = ints.valid(ints.offset + k) ? static_cast<double>(integer_hash_at(ints, k)) : -1.0;
                    }
                } else {
                    throw unsupported();
                }
                if (c.dictionary.empty()) c.dictionary.push_back(-1.0);  // keeps the dictionary path for an empty dictionary
                return c;
            }
            if (strings_of(schema.format, array, batch_offset, c.strings)) return c;
            if (!kind_of(schema.format, c.integers.kind) || !is_integer(c.integers.kind)) throw unsupported();
            c.integers = column(schema, array, batch_offset, j);
            return c;
        }

        // ---- Recoding to the categories of training (src/categories.hpp) ---------------------------

        // Element k of an integer, float or boolean dictionary as a category (exact for 64-bit
        // integers); nullopt for a null.
        std::optional<CategoryValue> dictionary_value(const Column& c, int64_t k) {
            if (!c.valid(c.offset + k)) return std::nullopt;
            CategoryValue v;
            const int64_t i = c.offset + k;
            switch (c.kind) {
                case Kind::Int8:   v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const int8_t*>(c.data)[i]; break;  // NOLINT(bugprone-signed-char-misuse): signed values
                case Kind::UInt8:  v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const uint8_t*>(c.data)[i]; break;
                case Kind::Int16:  v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const int16_t*>(c.data)[i]; break;
                case Kind::UInt16: v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const uint16_t*>(c.data)[i]; break;
                case Kind::Int32:  v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const int32_t*>(c.data)[i]; break;
                case Kind::UInt32: v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const uint32_t*>(c.data)[i]; break;
                case Kind::Int64:  v.kind = CategoryValue::Kind::Integer; v.integer = static_cast<const int64_t*>(c.data)[i]; break;
                case Kind::UInt64: {
                    const uint64_t u = static_cast<const uint64_t*>(c.data)[i];
                    if (u <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        v.kind = CategoryValue::Kind::Integer;
                        v.integer = static_cast<int64_t>(u);
                    } else {
                        v.kind = CategoryValue::Kind::Number;
                        v.number = static_cast<double>(u);
                    }
                    break;
                }
                case Kind::Bool: v.kind = CategoryValue::Kind::Boolean; v.integer = c.value(k) != 0.0; break;
                default:         v.kind = CategoryValue::Kind::Number; v.number = c.value(k); break;  // float32, float64
            }
            return v;
        }

        std::string describe(const CategoryValue& v) {
            switch (v.kind) {
                case CategoryValue::Kind::Text:    return "'" + v.text + "'";
                case CategoryValue::Kind::Integer: return std::to_string(v.integer);
                case CategoryValue::Kind::Boolean: return v.integer ? "True" : "False";
                default:                           return std::to_string(v.number);
            }
        }

        // Dictionary index -> code of training (NaN: missing) for column j, from list `list`; empty
        // when every index is its own code (the input has the categories of training, in order).
        std::vector<double> recode_table(const TrainingCategories& tc, size_t list, const ArrowSchema& schema, const ArrowArray& array, size_t j) {
            const std::string name = column_name(schema, j);
            if (!schema.dictionary || !array.dictionary) throw std::invalid_argument("Missing Arrow dictionary in " + name + ".");
            const ArrowSchema& dict_schema = *schema.dictionary;
            const ArrowArray& dict = *array.dictionary;
            if (dict.offset < 0 || dict.length < 0) throw std::invalid_argument("Malformed Arrow dictionary in " + name + ".");
            const int64_t n = dict.length;
            Strings strings;
            Column values;
            const bool text = strings_of(dict_schema.format, dict, 0, strings);
            if (!text) {
                if (!kind_of(dict_schema.format, values.kind) || values.kind == Kind::Null || dict.n_buffers < 2 || !dict.buffers) {
                    throw std::invalid_argument("Unsupported dictionary values (Arrow type '" + std::string(dict_schema.format ? dict_schema.format : "") +
                                                "') in " + name + "; expected strings, integers, numbers or booleans.");
                }
                values.offset = dict.offset;
                values.validity = dict.null_count == 0 ? nullptr : static_cast<const uint8_t*>(dict.buffers[0]);
                values.data = dict.buffers[1];
                if (!values.data && dict.length > 0) throw std::invalid_argument("Missing dictionary buffer in " + name + ".");
            }
            std::vector<double> table(static_cast<size_t>(n), std::numeric_limits<double>::quiet_NaN());
            bool identity = n <= static_cast<int64_t>(tc.lists[list].size());
            for (int64_t k = 0; k < n; k++) {
                std::optional<CategoryValue> v;
                if (text) {
                    if (strings.valid(k)) {
                        v.emplace();
                        v->text = std::string(strings.at(k));
                    }
                } else {
                    v = dictionary_value(values, k);
                }
                if (!v) {  // a null category: missing
                    identity = false;
                    continue;
                }
                const int32_t code = lookup(tc, list, *v);
                if (code < 0 && !tc.unseen_is_missing) {
                    throw std::invalid_argument("Category " + describe(*v) + " of " + name + " is not one of the categories the model was " +
                                                "trained with (XGBoost rejects it too).");
                }
                if (code >= 0) table[static_cast<size_t>(k)] = code;
                identity &= code == k;
            }
            if (identity) table.clear();
            return table;
        }

        // Points the dictionary columns among the first n_features at their recoding tables (kept in
        // `tables`), with the libraries' rules: LightGBM's k-th list is the k-th categorical column of
        // the input; XGBoost's lists belong to columns. A mismatch is an error, as in the libraries.
        void recode_dictionaries(const TrainingCategories& tc, const ArrowSchema& schema, const ArrowArray& batch, size_t nf,
                                 std::vector<Column>& columns, std::vector<std::vector<double>>& tables) {
            std::vector<std::pair<size_t, size_t>> used_categorical;
            size_t total_categorical = 0;
            const size_t total_cols = static_cast<size_t>(schema.n_children);
            for (size_t j = 0; j < total_cols; j++) {
                if (!schema.children[j]) continue;
                if (schema.children[j]->dictionary) {
                    if (j < nf) used_categorical.emplace_back(j, total_categorical);
                    total_categorical++;
                }
            }
            if (total_categorical == 0) return;  // codes (numbers) as they are
            if (tc.by_position && total_categorical != tc.lists.size()) {
                throw std::invalid_argument("The input has " + std::to_string(total_categorical) + " categorical (dictionary) columns, but the " +
                                            "model was trained on " + std::to_string(tc.lists.size()) + " pandas category columns " +
                                            "(LightGBM rejects this too: \"train and valid dataset categorical_feature do not match\").");
            }
            if (used_categorical.empty()) return;
            tables.reserve(used_categorical.size());
            auto apply = [&](size_t j, size_t list) {
                std::vector<double> table = recode_table(tc, list, *schema.children[j], *batch.children[j], j);
                if (table.empty()) return;
                tables.push_back(std::move(table));
                columns[j].remap = tables.back().data();
                columns[j].remap_size = static_cast<int64_t>(tables.back().size());
            };
            if (tc.by_position) {
                for (const auto& [j, k] : used_categorical) apply(j, k);
                return;
            }
            for (const auto& [j, _] : used_categorical) {
                const auto it = std::find(tc.features.begin(), tc.features.end(), static_cast<uint32_t>(j));
                if (it == tc.features.end()) {
                    throw std::invalid_argument(column_name(*schema.children[j], j) + " is categorical (a dictionary), but feature " + std::to_string(j) +
                                                " of the model is numeric (XGBoost rejects this too).");
                }
                apply(j, static_cast<size_t>(it - tc.features.begin()));
            }
        }

        // ---- miter models with categories: miter's encoding ------------------------------------------
        // A categorical column becomes the code of its category in training (OTHER = the number of
        // categories for one not seen in training, MISSING = that + 1 for a missing value) and, with
        // CTR tables, the 32-bit hash of miter's text form of the category (missing: 0x9e3779b9).
        constexpr uint32_t kMiterMissingHash = 0x9e3779b9U;

        template <typename T>
        std::string decimal(T v) {
            std::array<char, 32> text{};  // any 64-bit integer fits
            const auto [end, ec] = std::to_chars(text.data(), text.data() + text.size(), v);
            (void)ec;
            return {text.data(), static_cast<size_t>(end - text.data())};
        }

        // miter's text form (Python's str of the value, integral floats without ".0") of element i of
        // a numeric or boolean column; nullopt for a missing value. Floats with a fraction would need
        // Python's repr, so they are rejected rather than risk another text.
        std::optional<std::string> miter_text(const Column& c, int64_t i, const std::string& name) {
            const int64_t k = c.offset + i;
            if (c.kind == Kind::Null || !c.valid(k)) return std::nullopt;
            switch (c.kind) {
                case Kind::Bool:   return std::string(((static_cast<const uint8_t*>(c.data)[k >> 3] >> (k & 7)) & 1) ? "True" : "False");
                case Kind::Int8:   return decimal(static_cast<int>(static_cast<const int8_t*>(c.data)[k]));
                case Kind::UInt8:  return decimal(static_cast<unsigned>(static_cast<const uint8_t*>(c.data)[k]));
                case Kind::Int16:  return decimal(static_cast<int>(static_cast<const int16_t*>(c.data)[k]));
                case Kind::UInt16: return decimal(static_cast<unsigned>(static_cast<const uint16_t*>(c.data)[k]));
                case Kind::Int32:  return decimal(static_cast<const int32_t*>(c.data)[k]);
                case Kind::UInt32: return decimal(static_cast<const uint32_t*>(c.data)[k]);
                case Kind::Int64:  return decimal(static_cast<const int64_t*>(c.data)[k]);
                case Kind::UInt64: return decimal(static_cast<const uint64_t*>(c.data)[k]);
                default: break;
            }
            const double v = c.value(i);  // float32 or float64
            if (std::isnan(v)) return std::nullopt;
            if (std::isinf(v)) return std::string(v > 0 ? "inf" : "-inf");
            if (v != std::floor(v) || std::fabs(v) >= 9.2e18) {
                throw std::invalid_argument("Categorical " + name + " holds the number " + std::to_string(v) + ", which miter would turn "
                                            "into text with Python; pass this column as strings or through a pandas DataFrame.");
            }
            return decimal(static_cast<int64_t>(v));
        }

        // Codes (and hashes) of categorical column j of a miter model, for the rows of the batch.
        void miter_encode(const TrainingCategories& tc, size_t list, const ArrowSchema& schema, const ArrowArray& array,
                          int64_t batch_offset, int64_t n, size_t j, double* codes, double* hashes) {
            const std::string name = column_name(schema, j);
            const auto n_cats = static_cast<double>(tc.lists[list].size());
            auto entry_sv = [&](std::optional<std::string_view> text, double& code, double& hash) {
                if (!text) {
                    code = n_cats + 1.0;
                    hash = static_cast<double>(kMiterMissingHash);
                    return;
                }
                const int32_t at = lookup_text(tc, list, *text);
                code = at >= 0 ? static_cast<double>(at) : n_cats;
                hash = static_cast<double>(catboost_hash(*text));
            };
            auto entry = [&](const std::optional<std::string>& text, double& code, double& hash) {
                entry_sv(text ? std::optional<std::string_view>(*text) : std::nullopt, code, hash);
            };
            auto put = [&](int64_t i, double code, double hash) {
                codes[i] = code;
                if (hashes) hashes[i] = hash;
            };
            if (schema.dictionary) {
                if (!array.dictionary) throw std::invalid_argument("Missing Arrow dictionary in " + name + ".");
                Column index;
                if (!kind_of(schema.format, index.kind) || !is_integer(index.kind) || array.n_buffers < 2 || !array.buffers) {
                    throw std::invalid_argument("Malformed Arrow dictionary column " + name + ".");
                }
                index.offset = batch_offset + array.offset;
                index.validity = array.null_count == 0 ? nullptr : static_cast<const uint8_t*>(array.buffers[0]);
                index.data = array.buffers[1];
                if (!index.data && n > 0) throw std::invalid_argument("Missing data buffer in " + name + ".");
                const ArrowArray& dict = *array.dictionary;
                if (dict.offset < 0 || dict.length < 0) throw std::invalid_argument("Malformed Arrow dictionary in " + name + ".");
                std::vector<double> dict_codes(static_cast<size_t>(dict.length)), dict_hashes(static_cast<size_t>(dict.length));
                Strings strings;
                if (strings_of(schema.dictionary->format, dict, 0, strings)) {
                    for (int64_t k = 0; k < dict.length; k++) {
                        entry_sv(strings.valid(k) ? std::optional<std::string_view>(strings.at(k)) : std::nullopt,
                                 dict_codes[static_cast<size_t>(k)], dict_hashes[static_cast<size_t>(k)]);
                    }
                } else {
                    Column values;
                    if (!kind_of(schema.dictionary->format, values.kind) || dict.n_buffers < 2 || !dict.buffers) {
                        throw std::invalid_argument("Unsupported dictionary values in " + name + "; expected strings, numbers or booleans.");
                    }
                    values.offset = dict.offset;
                    if (values.kind != Kind::Null) {
                        values.validity = dict.null_count == 0 ? nullptr : static_cast<const uint8_t*>(dict.buffers[0]);
                        values.data = dict.buffers[1];
                        if (!values.data && dict.length > 0) throw std::invalid_argument("Missing dictionary buffer in " + name + ".");
                    }
                    for (int64_t k = 0; k < dict.length; k++) {
                        entry(miter_text(values, k, name), dict_codes[static_cast<size_t>(k)], dict_hashes[static_cast<size_t>(k)]);
                    }
                }
                for (int64_t i = 0; i < n; i++) {
                    if (!index.valid(index.offset + i)) {
                        put(i, n_cats + 1.0, static_cast<double>(kMiterMissingHash));
                        continue;
                    }
                    const double at = index.value(i);
                    if (!(at >= 0 && at < static_cast<double>(dict.length))) throw std::invalid_argument("Dictionary index out of range in " + name + ".");
                    put(i, dict_codes[static_cast<size_t>(at)], dict_hashes[static_cast<size_t>(at)]);
                }
                return;
            }
            Strings strings;
            if (strings_of(schema.format, array, batch_offset, strings)) {
                double code = 0, hash = 0;
                for (int64_t i = 0; i < n; i++) {
                    entry_sv(strings.valid(i) ? std::optional<std::string_view>(strings.at(i)) : std::nullopt, code, hash);
                    put(i, code, hash);
                }
                return;
            }
            const Column c = column(schema, array, batch_offset, j);
            double code = 0, hash = 0;
            for (int64_t i = 0; i < n; i++) {
                entry(miter_text(c, i, name), code, hash);
                put(i, code, hash);
            }
        }

        int threads_for(int n_jobs) {
        #ifdef _OPENMP
            const int max_threads = omp_get_max_threads();
            return (n_jobs <= 0 || n_jobs > max_threads) ? max_threads : n_jobs;
        #else
            (void)n_jobs;
            return 1;
        #endif
        }

        // The batch's feature columns as a ColumnSource for the binned kernel.
        class ArrowColumns final : public ColumnSource {
            public:
                ArrowColumns(const std::vector<Column>& columns, const Column& rows) : columns_(columns), rows_(rows) {}

                void read(size_t column, size_t begin, size_t count, double* dst) const override {
                    fill(columns_[column], static_cast<int64_t>(begin), static_cast<int64_t>(count), dst, 1);
                    if (!rows_.validity) return;
                    for (size_t i = 0; i < count; i++) {
                        if (!rows_.valid(rows_.offset + static_cast<int64_t>(begin + i))) dst[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                }

            private:
                const std::vector<Column>& columns_;
                const Column& rows_;
        };

    } // namespace

    void predict_arrow(const Model& model, const ArrowSchema& schema, const ArrowArray& batch, double* out, bool raw_score,
                       int n_jobs, Strategy strategy, bool validate_features) {
        if (!schema.format || std::strcmp(schema.format, "+s") != 0) {
            throw std::invalid_argument("Arrow input must be a record batch (struct array), got format '" +
                                        std::string(schema.format ? schema.format : "") + "'.");
        }
        // miter models with categorical features: the input has n_input columns; with CTR tables the
        // model reads one hash column per categorical feature after them (built here).
        const bool miter_cats = model.categories && model.source == model_source::Miter;
        size_t n_input = model.n_features;
        if (miter_cats) {
            const TrainingCategories& tc = *model.categories;
            if (tc.by_position || tc.features.size() != tc.lists.size()) throw std::invalid_argument("Malformed miter categories.");
            if (model.n_ctr_tables > 0) {
                // The hash columns, then the freq columns (filled by predict), follow the inputs.
                if (tc.lists.size() + model.freq_columns.size() > n_input) throw std::invalid_argument("Malformed miter categories.");
                n_input -= tc.lists.size() + model.freq_columns.size();
            }
            for (uint32_t f : tc.features) {
                if (f >= n_input) throw std::invalid_argument("Malformed miter categories.");
            }
        }
        if (validate_features && !model.feature_names.empty()) {
            auto name_of = [&](size_t j) {
                const char* name = schema.children && schema.children[j] ? schema.children[j]->name : nullptr;
                return name ? name : "";
            };
            const auto& expected = model.feature_names;
            const size_t n_expected = miter_cats ? std::min(n_input, expected.size()) : expected.size();
            bool same = n_expected <= static_cast<size_t>(std::max<int64_t>(schema.n_children, 0));
            for (size_t j = 0; same && j < n_expected; j++) same = expected[j] == name_of(j);
            if (!same && miter_cats) {
                throw std::invalid_argument("The input's columns are not the model's feature names; select them with "
                                            "X[model.feature_names] (in that order).");
            }
            if (!same) {  // a mismatch, or LightGBM names with spaces: build the list to decide and explain
                std::vector<std::string> names;
                names.reserve(static_cast<size_t>(std::max<int64_t>(schema.n_children, 0)));
                for (int64_t j = 0; j < schema.n_children; j++) names.emplace_back(name_of(static_cast<size_t>(j)));
                check_feature_names(model, names);
            }
        }
        if (schema.n_children < 0 || batch.n_children < 0 || batch.offset < 0 || batch.length < 0) {
            throw std::invalid_argument("Malformed Arrow record batch (negative dimensions or offset).");
        }
        if (schema.n_children != batch.n_children) throw std::invalid_argument("Arrow schema and array disagree on the number of columns.");
        const size_t nf = model.n_features;
        if (static_cast<size_t>(batch.n_children) < n_input) {
            throw std::invalid_argument("Input has " + std::to_string(batch.n_children) + " columns, but the model requires at least " +
                                        std::to_string(n_input) + ".");
        }
        if (batch.n_children > 0 && (!schema.children || !batch.children)) {
            throw std::invalid_argument("Malformed Arrow record batch: null children array.");
        }
        const int64_t n = batch.length;
        if (n <= 0) return;

        // Features are the first n_features columns, by position (like the columns of a matrix).
        // Categorical columns of CatBoost models become category hashes.
        std::vector<char> is_cat(nf, 0);
        if (model.oblivious) for (uint32_t c : model.oblivious->cat_columns) is_cat[c] = 1;
        std::vector<Column> columns(nf);
        std::vector<CatColumn> cats(nf);
        std::vector<std::vector<double>> miter_buffers;  // owns the encoded columns of a miter model
        std::vector<int32_t> miter_list(nf, -1);         // input column -> its list of categories
        if (miter_cats) {
            miter_buffers.reserve(2 * nf);
            for (size_t k = 0; k < model.categories->features.size(); k++) miter_list[model.categories->features[k]] = static_cast<int32_t>(k);
            if (batch.null_count != 0 && batch.n_buffers > 0 && batch.buffers && batch.buffers[0]) {
                throw std::invalid_argument("miter models with categorical features do not take null rows of a record batch.");
            }
        }
        for (size_t j = 0; j < nf; j++) {
            if (miter_cats && j >= n_input) continue;  // CTR hash columns: filled with their categorical columns
            if (!schema.children[j] || !batch.children[j]) throw std::invalid_argument("Missing Arrow column " + std::to_string(j) + ".");
            if (miter_cats && miter_list[j] >= 0) {
                const ArrowArray& col = *batch.children[j];
                if (col.offset < 0 || col.length < 0 || batch.offset > col.length || n > col.length - batch.offset) {
                    throw std::invalid_argument("Arrow " + column_name(*schema.children[j], j) + " is shorter than the batch.");
                }
                const auto k = static_cast<size_t>(miter_list[j]);
                const bool hashed = model.n_ctr_tables > 0;
                // Hash column of the k-th categorical feature, in feature order (to_lignum's layout).
                size_t sub = 0;
                for (uint32_t f : model.categories->features) sub += f < j;
                double* code_data = miter_buffers.emplace_back(static_cast<size_t>(n)).data();
                double* hashes = hashed ? miter_buffers.emplace_back(static_cast<size_t>(n)).data() : nullptr;
                miter_encode(*model.categories, k, *schema.children[j], col, batch.offset, n, j, code_data, hashes);
                columns[j].kind = Kind::Float64;
                columns[j].data = code_data;
                if (hashed) {
                    columns[n_input + sub].kind = Kind::Float64;
                    columns[n_input + sub].data = hashes;
                }
                continue;
            }
            const ArrowArray& col = *batch.children[j];
            if (col.offset < 0 || col.length < 0 || batch.offset > col.length || n > col.length - batch.offset) {
                throw std::invalid_argument("Arrow " + column_name(*schema.children[j], j) + " is shorter than the batch.");
            }
            if (is_cat[j]) cats[j] = cat_column(*schema.children[j], col, batch.offset, j);
            else           columns[j] = column(*schema.children[j], col, batch.offset, j);
        }
        // Categories of training: dictionary columns get the codes they had in training.
        std::vector<std::vector<double>> recode_tables;  // owns the tables the columns point to
        if (model.categories && !model.oblivious && !miter_cats) recode_dictionaries(*model.categories, schema, batch, nf, columns, recode_tables);

        // A null row of the batch itself: all its features are missing.
        Column rows;
        rows.kind = Kind::Float64;
        rows.offset = batch.offset;
        rows.validity = (batch.null_count != 0 && batch.n_buffers > 0 && batch.buffers) ? static_cast<const uint8_t*>(batch.buffers[0]) : nullptr;

        // Binned kernel: bins straight from the columns, no row-major copy.
        if (model.binned) {
            const ArrowColumns source(columns, rows);
            predict_columns(model, source, static_cast<size_t>(n), nf, out, raw_score, n_jobs, strategy);
            return;
        }

        // Direct traversal: rows are converted to a row-major matrix block by block.
        const size_t width = model.output_width(raw_score);
        // max(nf, 1): a model without splits has no features (an integer division by zero on x86).
        const int64_t tile_rows = std::max<int64_t>(8, static_cast<int64_t>(kTileBytes / (std::max<size_t>(nf, 1) * sizeof(double))));
        // Converts rows [start, start + count) and predicts them with `jobs` threads.
        auto block = [&](int64_t start, int64_t count, std::vector<double>& X, int jobs, Strategy s) {
            X.resize(static_cast<size_t>(count) * nf);
            // Tiles of rows that fit in L1, so the strided column writes stay in cache.
            for (int64_t t = 0; t < count; t += tile_rows) {
                const int64_t rows_in_tile = std::min(tile_rows, count - t);
                double* tile = X.data() + static_cast<size_t>(t) * nf;
                for (size_t j = 0; j < nf; j++) {
                    if (!is_cat[j]) {
                        fill(columns[j], start + t, rows_in_tile, tile + j, nf);
                        continue;
                    }
                    for (int64_t i = 0; i < rows_in_tile; i++) tile[static_cast<size_t>(i) * nf + j] = cats[j].hash(start + t + i);
                }
            }
            if (rows.validity) {
                for (int64_t i = 0; i < count; i++) {
                    if (!rows.valid(rows.offset + start + i)) {
                        std::fill_n(X.data() + static_cast<size_t>(i) * nf, nf, std::numeric_limits<double>::quiet_NaN());
                    }
                }
            }
            double* dst = out + static_cast<size_t>(start) * width;
            if (raw_score) model.predict_raw(X.data(), static_cast<size_t>(count), nf, dst, jobs, s);
            else           model.predict(X.data(), static_cast<size_t>(count), nf, dst, jobs, s);
        };

        const int threads = threads_for(n_jobs);
        if (threads <= 1 || strategy == Strategy::Serial || n < 2 * kMinBlockRows) {
            // One thread converts; predict keeps the caller's threads and strategy.
            std::vector<double> X;
            for (int64_t start = 0; start < n; start += kMaxBlockRows) block(start, std::min(kMaxBlockRows, n - start), X, n_jobs, strategy);
            return;
        }
        // Each thread converts a block and predicts it right away on its own thread (strategies
        // give identical results, so this matches predict on the whole matrix).
        const int64_t per_thread = (n + 2 * threads - 1) / (2 * threads);
        const int64_t rows_per_block = std::clamp<int64_t>((per_thread + 3) / 4 * 4, kMinBlockRows, kMaxBlockRows);
        const int64_t n_blocks = (n + rows_per_block - 1) / rows_per_block;
        std::exception_ptr failure;
        #pragma omp parallel num_threads(threads)
        {
            std::vector<double> X;
            #pragma omp for schedule(dynamic)
            for (int64_t b = 0; b < n_blocks; b++) {
                try {
                    const int64_t start = b * rows_per_block;
                    block(start, std::min(rows_per_block, n - start), X, 1, Strategy::Serial);
                } catch (...) {
                    #pragma omp critical
                    if (!failure) failure = std::current_exception();
                }
            }
        }
        if (failure) std::rethrow_exception(failure);
    }

    std::vector<double> predict_arrow_stream(const Model& model, ArrowArrayStream& stream, bool raw_score, int n_jobs,
                                             Strategy strategy, size_t* n_rows, bool validate_features) {
        auto error = [&](const char* what) {
            const char* detail = stream.get_last_error ? stream.get_last_error(&stream) : nullptr;
            return std::runtime_error(std::string(what) + (detail ? std::string(": ") + detail : std::string()));
        };
        ArrowSchema schema{};
        if (stream.get_schema(&stream, &schema) != 0) throw error("Reading the Arrow stream's schema failed");
        struct SchemaGuard {
            ArrowSchema& s;
            ~SchemaGuard() { if (s.release) s.release(&s); }
        } schema_guard{schema};

        std::vector<double> out;
        size_t total = 0;
        const size_t width = model.output_width(raw_score);
        while (true) {
            ArrowArray batch{};
            if (stream.get_next(&stream, &batch) != 0) throw error("Reading the Arrow stream failed");
            if (!batch.release) break;  // end of stream
            struct ArrayGuard {
                ArrowArray& a;
                ~ArrayGuard() { if (a.release) a.release(&a); }
            } array_guard{batch};
            if (batch.length < 0) throw std::invalid_argument("Malformed Arrow batch: negative length.");
            out.resize((total + static_cast<size_t>(batch.length)) * width);
            predict_arrow(model, schema, batch, out.data() + total * width, raw_score, n_jobs, strategy, validate_features);
            validate_features = false;  // one schema for the whole stream
            total += static_cast<size_t>(batch.length);
        }
        if (n_rows) *n_rows = total;
        return out;
    }

} // namespace lignum
