#include <lignum/model.hpp>
#include "io.hpp"
#include "binned.hpp"
#include "categories.hpp"
#include "catboost.hpp"
#include "paths.hpp"
#include "validate.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <string>
#include <string_view>
#include <cstring>

#if !defined(_WIN32)
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/stat.h>
    #include <unistd.h>
#endif

#if defined(_WIN32)
    #define LIGNUM_OS_ID 1
#elif defined(__unix__) || defined(__unix) || defined(__APPLE__) || defined(__linux__)
    #define LIGNUM_OS_ID 2
#else
    #define LIGNUM_OS_ID 0
#endif

#if defined(__x86_64__) || defined(_M_X64)
    #define LIGNUM_ARCH_ID 1
#elif defined(__aarch64__) || defined(_M_ARM64) || defined(__ARM_NEON__)
    #define LIGNUM_ARCH_ID 2
#else
    #define LIGNUM_ARCH_ID 0
#endif

namespace lignum {

    namespace {

        struct alignas(64) FileHeader {
            char magic[6] = {'L', 'I', 'G', 'N', 'U', 'M'}; 
            uint8_t version_major = 0;
            uint8_t version_minor = 10;  // 0.10: ExtensionHeader (miter); 0.8 and 0.9 are read too
                                         // 0.11 (written only for models with freq columns): freq columns

            uint8_t os_id = LIGNUM_OS_ID;
            uint8_t arch_id = LIGNUM_ARCH_ID;
            uint8_t transform = 2;
            uint8_t flags = 0;
            uint32_t endian_check = 0x12345678;

            uint64_t n_cat_words = 0;
            uint64_t n_nodes = 0;
            uint64_t n_offsets = 0;
            uint64_t n_leaves = 0;

            double sigmoid = 1.0;
            uint32_t n_features = 0;
            uint16_t n_outputs = 1;
            uint8_t padding[2] = {0};
        };
        static_assert(sizeof(FileHeader) == 64, "FileHeader must stay 64 bytes");

        // Follows the FileHeader: who wrote the file, the model's feature names, which follow it as
        // n_names x (uint32 length, UTF-8 bytes), then the objective's name (UTF-8), then (format
        // 0.9) the categories of training (write_categories), then (format 0.11) the freq columns
        // (FreqColumn each), all together padded to 64 bytes.
        // Format 0.8 had no categories: categories_bytes was padding, so it reads as 0; formats before
        // 0.11 have no freq columns (freq_columns_bytes was padding, written as 0).
        struct alignas(64) InfoHeader {
            char writer[24] = {};      // lignum version that wrote the file, NUL-padded
            uint64_t names_bytes = 0;
            uint32_t n_names = 0;
            uint8_t source = model_source::Unknown;
            uint8_t padding0[3] = {0};
            uint32_t objective_bytes = 0;
            uint32_t categories_bytes = 0;
            uint32_t freq_columns_bytes = 0;
            uint8_t padding[12] = {0};
        };
        static_assert(sizeof(InfoHeader) == 64, "InfoHeader must stay 64 bytes");

        // Format 0.10: follows the categorical bitsets (before the binned part), then its sections in
        // this order, each 64-byte aligned: leaf widths (uint16 per tree; 1 = one value per leaf, the
        // only width this version predicts with; reserved for vector leaves), oblique splits
        // (ObliqueSplit), quantizers (FeatureQuantizer), constant flags (uint8), optional quantile knot
        // offsets (uint32) + knots (double), and optional native CTR sections (tables, keys, slots, values).
        struct alignas(64) ExtensionHeader {
            uint64_t n_leaf_widths = 0;  // = number of trees
            uint64_t n_oblique = 0;
            uint64_t n_quantizers = 0;   // = n_features when n_oblique > 0, else 0
            uint64_t n_quantizer_knots = 0;
            uint64_t n_ctr_tables = 0;
            uint64_t n_ctr_keys = 0;
            uint64_t n_ctr_slots = 0;
            uint64_t n_ctr_values = 0;
        };
        static_assert(sizeof(ExtensionHeader) == 64, "ExtensionHeader must stay 64 bytes");

    #ifndef LIGNUM_VERSION
        #define LIGNUM_VERSION "unknown"
    #endif


        namespace header_flags {
            constexpr uint8_t Float32 = 1 << 0;
            constexpr uint8_t SpecialTrees = 1 << 1;
            constexpr uint8_t Binned = 1 << 2;  // a BinnedFileHeader and its sections follow
            constexpr uint8_t Oblivious = 1 << 3;  // CatBoost: no KNodes, the ObliviousForest arrays follow (since format 0.7)
        } // namespace header_flags

        // Binned sections, in file order: (pointer, element size, element count).
        struct Section {
            const void* data;
            size_t element_size;
            size_t count;
        };

        std::vector<Section> binned_sections(const BinnedForest& f) {
            return {
                {f.nodes, sizeof(BNode), f.n_nodes},
                {f.roots, sizeof(int32_t), f.n_trees},
                {f.tree_kind, sizeof(uint8_t), f.n_trees},
                {f.feature_of, sizeof(uint32_t), f.n_features},
                {f.feature_kind, sizeof(uint8_t), f.n_features},
                {f.zero_bin, sizeof(uint16_t), f.n_features},
                {f.cut_offsets, sizeof(uint32_t), f.n_features + 1},
                {f.cuts, sizeof(double), f.n_cuts},
                {f.cat_features, sizeof(BinnedCatFeature), f.n_cat_features},
                {f.cat_tables, sizeof(uint64_t), f.n_table_words},
                {f.q16_columns, sizeof(uint32_t), f.n_q16},  // format 0.10
                {f.onodes, sizeof(ONode), f.n_onodes},       // format 0.10
            };
        }

        size_t align(size_t size) {
            return (size + 63) & ~size_t(63); // aligns data to 64B
        }

        // An element count read from the file: no section can be larger than the file, so a count
        // above size / element_size is corrupt. Checked before any count is multiplied, so that
        // count * element_size cannot wrap around (and pass the size checks with a tiny value).
        void check_count(uint64_t count, size_t element_size, size_t file_size) {
            if (count > file_size / element_size) throw std::runtime_error("Binary file is truncated or corrupted.");
        }

        void padded_write(std::ofstream& out, const char* data, size_t size_bytes) {
            if (size_bytes == 0) return;
            
            out.write(data, size_bytes);
            
            size_t padded_size = align(size_bytes);
            if (padded_size > size_bytes) {
                std::vector<char> padding(padded_size - size_bytes, 0);
                out.write(padding.data(), padding.size());
            }
        }

        // Categories of training: uint8 by_position, uint8 unseen_is_missing, uint16 0, uint32 lists;
        // per list uint32 feature (0 when by position), uint32 values; per value uint8 kind, then
        // Text: uint32 length + UTF-8; Integer, Boolean: int64; Number: double.
        template <typename T>
        void append(std::string& out, T v) { out.append(reinterpret_cast<const char*>(&v), sizeof(v)); }

        std::string write_categories(const TrainingCategories* c) {
            std::string out;
            if (!c) return out;
            append<uint8_t>(out, c->by_position);
            append<uint8_t>(out, c->unseen_is_missing);
            append<uint16_t>(out, 0);
            append<uint32_t>(out, static_cast<uint32_t>(c->lists.size()));
            for (size_t k = 0; k < c->lists.size(); k++) {
                append<uint32_t>(out, c->by_position ? 0 : c->features[k]);
                append<uint32_t>(out, static_cast<uint32_t>(c->lists[k].size()));
                for (const CategoryValue& v : c->lists[k]) {
                    append<uint8_t>(out, static_cast<uint8_t>(v.kind));
                    if (v.kind == CategoryValue::Kind::Text) {
                        append<uint32_t>(out, static_cast<uint32_t>(v.text.size()));
                        out += v.text;
                    } else if (v.kind == CategoryValue::Kind::Number) {
                        append<double>(out, v.number);
                    } else {
                        append<int64_t>(out, v.integer);
                    }
                }
            }
            return out;
        }

        // Reads write_categories' bytes; every length is checked against the bytes left.
        class CategoryReader {
            public:
                CategoryReader(const char* p, size_t n) : p_(p), end_(p + n) {}
                template <typename T>
                T get() {
                    if (static_cast<size_t>(end_ - p_) < sizeof(T)) bad();
                    T v;
                    std::memcpy(&v, p_, sizeof(T));
                    p_ += sizeof(T);
                    return v;
                }
                std::string text(uint32_t n) {
                    if (static_cast<size_t>(end_ - p_) < n) bad();
                    std::string s(p_, n);
                    p_ += n;
                    return s;
                }
                size_t left() const { return static_cast<size_t>(end_ - p_); }
                [[noreturn]] static void bad() { throw std::runtime_error("Binary file is truncated or corrupted."); }
            private:
                const char* p_;
                const char* end_;
        };

        std::shared_ptr<const TrainingCategories> read_categories(const char* p, size_t n, uint32_t n_features) {
            if (n == 0) return nullptr;
            CategoryReader r(p, n);
            auto c = std::make_shared<TrainingCategories>();
            const uint8_t by_position = r.get<uint8_t>(), unseen_is_missing = r.get<uint8_t>();
            if (by_position > 1 || unseen_is_missing > 1 || r.get<uint16_t>() != 0) CategoryReader::bad();
            c->by_position = by_position != 0;
            c->unseen_is_missing = unseen_is_missing != 0;
            const uint32_t n_lists = r.get<uint32_t>();
            if (n_lists == 0 || n_lists > r.left() / 8) CategoryReader::bad();  // every list takes 8 bytes at least
            c->lists.resize(n_lists);
            std::unordered_set<uint32_t> seen_features;
            for (uint32_t k = 0; k < n_lists; k++) {
                const uint32_t feature = r.get<uint32_t>(), n_values = r.get<uint32_t>();
                if (c->by_position ? feature != 0 : feature >= n_features) CategoryReader::bad();
                if (!c->by_position) {
                    if (!seen_features.insert(feature).second) CategoryReader::bad();
                    c->features.push_back(feature);
                }
                if (n_values > r.left()) CategoryReader::bad();  // every value takes a byte at least
                c->lists[k].resize(n_values);
                for (CategoryValue& v : c->lists[k]) {
                    const uint8_t kind = r.get<uint8_t>();
                    if (kind > static_cast<uint8_t>(CategoryValue::Kind::Boolean)) CategoryReader::bad();
                    v.kind = static_cast<CategoryValue::Kind>(kind);
                    if (v.kind == CategoryValue::Kind::Text) v.text = r.text(r.get<uint32_t>());
                    else if (v.kind == CategoryValue::Kind::Number) v.number = r.get<double>();
                    else v.integer = r.get<int64_t>();
                    if (v.kind == CategoryValue::Kind::Boolean && v.integer != 0 && v.integer != 1) CategoryReader::bad();
                }
            }
            if (r.left() != 0) CategoryReader::bad();
            index_categories(*c);
            return c;
        }

        void write_info(std::ofstream& out, const Model& model) {
            InfoHeader info;
            std::strncpy(info.writer, LIGNUM_VERSION, sizeof(info.writer) - 1);
            info.source = model.source;
            info.n_names = static_cast<uint32_t>(model.feature_names.size());
            std::string names;
            for (const std::string& name : model.feature_names) {
                const uint32_t length = static_cast<uint32_t>(name.size());
                names.append(reinterpret_cast<const char*>(&length), sizeof(length));
                names += name;
            }
            info.names_bytes = names.size();
            info.objective_bytes = static_cast<uint32_t>(model.objective.size());
            names += model.objective;
            const std::string categories = write_categories(model.categories.get());
            if (categories.size() > UINT32_MAX) throw std::length_error("The model's categories are too large for the binary format.");
            info.categories_bytes = static_cast<uint32_t>(categories.size());
            names += categories;
            if (model.freq_columns.size() > UINT32_MAX / sizeof(FreqColumn)) {
                throw std::length_error("The model has too many freq columns for the binary format.");
            }
            info.freq_columns_bytes = static_cast<uint32_t>(model.freq_columns.size() * sizeof(FreqColumn));
            names.append(reinterpret_cast<const char*>(model.freq_columns.data()), info.freq_columns_bytes);
            out.write(reinterpret_cast<const char*>(&info), sizeof(info));
            padded_write(out, names.data(), names.size());
        }

        // Reads the InfoHeader, the names and the categories into `model`; returns the offset of the
        // first section.
        size_t read_info(const char* data, size_t size, uint32_t n_features, bool has_freq, Model& model) {
            const size_t start = 64 + sizeof(InfoHeader);
            if (size < start) throw std::runtime_error("Binary file is truncated or corrupted.");
            InfoHeader info;
            std::memcpy(&info, data + 64, sizeof(info));
            if (info.source > model_source::Miter || info.names_bytes > size - start ||
                info.objective_bytes > size - start - info.names_bytes || info.n_names > info.names_bytes / sizeof(uint32_t) ||
                info.categories_bytes > size - start - info.names_bytes - info.objective_bytes) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            const uint32_t freq_bytes = has_freq ? info.freq_columns_bytes : 0;
            if (freq_bytes % sizeof(FreqColumn) != 0 ||
                freq_bytes > size - start - info.names_bytes - info.objective_bytes - info.categories_bytes) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            const char* p = data + start;
            const char* end = p + info.names_bytes;
            model.source = info.source;
            model.written_by.assign(info.writer, std::find(info.writer, info.writer + sizeof(info.writer), '\0'));
            model.feature_names.reserve(info.n_names);
            for (uint32_t i = 0; i < info.n_names; i++) {
                uint32_t length = 0;
                if (end - p < static_cast<ptrdiff_t>(sizeof(length))) throw std::runtime_error("Binary file is truncated or corrupted.");
                std::memcpy(&length, p, sizeof(length));
                p += sizeof(length);
                if (static_cast<size_t>(end - p) < length) throw std::runtime_error("Binary file is truncated or corrupted.");
                model.feature_names.emplace_back(p, length);
                p += length;
            }
            if (p != end) throw std::runtime_error("Binary file is truncated or corrupted.");
            model.objective.assign(end, info.objective_bytes);
            model.categories = read_categories(end + info.objective_bytes, info.categories_bytes, n_features);
            model.freq_columns.resize(freq_bytes / sizeof(FreqColumn));
            if (freq_bytes > 0) {
                std::memcpy(model.freq_columns.data(), end + info.objective_bytes + info.categories_bytes, freq_bytes);
            }
            return start + align(info.names_bytes + info.objective_bytes + info.categories_bytes + freq_bytes);
        }

        std::string unique_temp_suffix() {
            static std::atomic<uint64_t> counter{0};
            std::random_device device;
            const uint64_t v = (uint64_t{device()} << 32 ^ device()) ^ (counter++ * 0x9e3779b97f4a7c15ULL) ^
                               static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
            char text[24];
            std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(v));
            return text;
        }

    } // namespace

    class MmapData : public Data {
        public:
            const char* data = nullptr;
            size_t size = 0;
        
        #if defined(_WIN32)
            HANDLE hFile = INVALID_HANDLE_VALUE;
            HANDLE hMap = NULL;
        #endif

        MmapData(const std::string& filepath) {
            #if defined(_WIN32)
                const std::wstring wfilepath = utf8_path(filepath).wstring();
                hFile = CreateFileW(wfilepath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
                if (hFile == INVALID_HANDLE_VALUE) throw std::runtime_error("Error opening file.");

                LARGE_INTEGER file_size;
                if (!GetFileSizeEx(hFile, &file_size)) {
                    CloseHandle(hFile);
                    hFile = INVALID_HANDLE_VALUE;
                    throw std::runtime_error("Error getting file size.");
                }
                size = file_size.QuadPart;

                if (size == 0) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; throw std::runtime_error("File is empty."); }
                
                hMap = CreateFileMappingW(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
                if (!hMap) { CloseHandle(hFile); hFile = INVALID_HANDLE_VALUE; throw std::runtime_error("Error running mmap."); }

                data = static_cast<const char*>(MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0));
                if (!data) {
                    CloseHandle(hMap);
                    hMap = NULL;
                    CloseHandle(hFile);
                    hFile = INVALID_HANDLE_VALUE;
                    throw std::runtime_error("Error mapping view of file.");
                }

            #else
                const int fd = open(filepath.c_str(), O_RDONLY);
                if (fd < 0) throw std::runtime_error("Error opening file: " + filepath);

                struct stat sb;
                if (fstat(fd, &sb) < 0) { close(fd); throw std::runtime_error("Error getting file size."); }
                size = sb.st_size;

                if (size == 0) { close(fd); throw std::runtime_error("File is empty."); }

                data = static_cast<const char*>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
                close(fd);
                if (data == MAP_FAILED) throw std::runtime_error("Error running mmap.");
            #endif
        }

        ~MmapData() override {
            #if defined(_WIN32)
                if (data) UnmapViewOfFile(data);
                if (hMap) CloseHandle(hMap);
                if (hFile != INVALID_HANDLE_VALUE) CloseHandle(hFile);
            #else
                if (data && data != MAP_FAILED) munmap(const_cast<char*>(data), size);
            #endif
        }
    };

    void Model::save(const std::string& filepath) const {
        if (!oblivious && !base_scores) throw std::logic_error("Model is empty (not loaded).");
        if (symmetric_only) {
            throw std::logic_error("A model built from oblivious trees keeps them only in its symmetric kernel and cannot be "
                                   "saved: build it from complete trees (ir::Tree::nodes) to save it.");
        }
        if (n_outputs == 0 || n_outputs > 65535) throw std::length_error("Number of outputs exceeds binary format limit.");

        namespace fs = std::filesystem;
        const fs::path target = utf8_path(filepath);
        const fs::path tmp = target.parent_path() / (target.filename().string() + ".tmp-" + unique_temp_suffix());
        auto cleanup = [&] {
            std::error_code ignored;
            fs::remove(tmp, ignored);
        };

        try {
            std::ofstream out(tmp, std::ios::binary);
            if (!out) throw std::runtime_error("Can't save the file.");

            FileHeader header;
            if (!freq_columns.empty()) header.version_minor = 11;  // older readers refuse the file
            if (oblivious) {
                header.flags = header_flags::Oblivious;
                header.n_outputs = static_cast<uint16_t>(n_outputs);
                header.transform = transform;
                header.sigmoid = sigmoid;
                header.n_features = n_features;
                out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
                write_info(out, *this);
                padded_write(out, reinterpret_cast<const char*>(base_scores), n_outputs * sizeof(double));
                save_oblivious(out, *oblivious);
            } else {
                header.n_outputs = static_cast<uint16_t>(n_outputs);
                header.n_cat_words = n_cat_words;
                header.sigmoid = sigmoid;
                header.transform = transform;
                header.flags = static_cast<uint8_t>((float32 ? header_flags::Float32 : 0) | (has_special_trees ? header_flags::SpecialTrees : 0) |
                                                    (binned ? header_flags::Binned : 0));
                header.n_features = n_features;
                header.n_nodes = n_nodes;
                header.n_offsets = n_offsets;
                header.n_leaves = n_leaves;

                out.write(reinterpret_cast<const char*>(&header), sizeof(FileHeader));
                write_info(out, *this);

                padded_write(out, reinterpret_cast<const char*>(k_nodes), n_nodes * sizeof(KNode));
                padded_write(out, reinterpret_cast<const char*>(tree_offsets), n_offsets * sizeof(int32_t));
                padded_write(out, reinterpret_cast<const char*>(leaf_values), n_leaves * sizeof(double));
                padded_write(out, reinterpret_cast<const char*>(tree_kinds), n_offsets * sizeof(uint8_t));
                padded_write(out, reinterpret_cast<const char*>(base_scores), n_outputs * sizeof(double));
                if (n_outputs > 1) {
                    padded_write(out, reinterpret_cast<const char*>(tree_outputs), n_offsets * sizeof(uint16_t));
                }
                padded_write(out, reinterpret_cast<const char*>(cat_bitsets), n_cat_words * sizeof(uint32_t));

                ExtensionHeader ext;
                ext.n_leaf_widths = n_offsets;
                ext.n_oblique = n_oblique;
                ext.n_quantizers = n_oblique > 0 ? n_quantizers : 0;
                ext.n_quantizer_knots = (ext.n_quantizers > 0 && quantizer_knot_offsets) ? n_quantizer_knots : 0;
                ext.n_ctr_tables = n_ctr_tables;
                ext.n_ctr_keys = n_ctr_keys;
                ext.n_ctr_slots = n_ctr_slots;
                ext.n_ctr_values = n_ctr_values;
                out.write(reinterpret_cast<const char*>(&ext), sizeof(ext));
                std::vector<uint16_t> widths(n_offsets, 1);
                for (size_t t = 0; n_outputs > 1 && t < n_offsets; t++) {
                    if (tree_outputs[t] == tree_output::All) widths[t] = static_cast<uint16_t>(n_outputs);
                }
                padded_write(out, reinterpret_cast<const char*>(widths.data()), widths.size() * sizeof(uint16_t));
                padded_write(out, reinterpret_cast<const char*>(oblique_splits), ext.n_oblique * sizeof(ObliqueSplit));
                padded_write(out, reinterpret_cast<const char*>(quantizers), ext.n_quantizers * sizeof(FeatureQuantizer));
                padded_write(out, reinterpret_cast<const char*>(quantizer_constant), ext.n_quantizers * sizeof(uint8_t));
                if (ext.n_quantizer_knots > 0) {
                    padded_write(out, reinterpret_cast<const char*>(quantizer_knot_offsets), (ext.n_quantizers + 1) * sizeof(uint32_t));
                    padded_write(out, reinterpret_cast<const char*>(quantizer_knots), ext.n_quantizer_knots * sizeof(double));
                }
                if (ext.n_ctr_tables > 0) {
                    padded_write(out, reinterpret_cast<const char*>(ctr_tables), ext.n_ctr_tables * sizeof(CtrTableHeader));
                    padded_write(out, reinterpret_cast<const char*>(ctr_keys), ext.n_ctr_keys * sizeof(uint64_t));
                    padded_write(out, reinterpret_cast<const char*>(ctr_slots), ext.n_ctr_slots * sizeof(uint32_t));
                    padded_write(out, reinterpret_cast<const char*>(ctr_values), ext.n_ctr_values * sizeof(float));
                }

                // The binned kernel is stored too, so a mapped model needs no preparation at load time.
                if (binned) {
                    BinnedFileHeader bh;
                    bh.n_nodes = binned->n_nodes;
                    bh.n_trees = binned->n_trees;
                    bh.n_features = binned->n_features;
                    bh.n_cuts = binned->n_cuts;
                    bh.n_cat_features = binned->n_cat_features;
                    bh.n_table_words = binned->n_table_words;
                    bh.decision_words = binned->decision_words;
                    bh.n_q16 = static_cast<uint32_t>(binned->n_q16);
                    bh.n_onodes = binned->n_onodes;
                    out.write(reinterpret_cast<const char*>(&bh), sizeof(bh));
                    for (const Section& sec : binned_sections(*binned)) {
                        padded_write(out, static_cast<const char*>(sec.data), sec.element_size * sec.count);
                    }
                }
            }
            out.close();
            if (!out) throw std::runtime_error("Failed to write the model file.");
            fs::rename(tmp, target);
        } catch (...) {
            cleanup();
            throw;
        }
    }

    Model load_binary(const std::string& filepath, bool binned) {
        auto binary_data = std::make_shared<MmapData>(filepath);

        if (binary_data->size < sizeof(FileHeader)) {
            throw std::runtime_error("File is too small to contain valid header.");
        }

        FileHeader header;
        std::memcpy(&header, binary_data->data, sizeof(FileHeader));

        if (std::memcmp(header.magic, "LIGNUM", 6) != 0) {
            throw std::runtime_error("Binary file does not contain LIGNUM signature.");
        }

        if (header.endian_check != 0x12345678) {
            throw std::runtime_error("Endianness mismatch.");
        }

        constexpr uint8_t kKnownFlags = header_flags::Float32 | header_flags::SpecialTrees | header_flags::Binned | header_flags::Oblivious;
        if (header.flags & ~kKnownFlags) throw std::runtime_error("Binary file is truncated or corrupted.");
        const bool is_oblivious = (header.flags & header_flags::Oblivious) != 0;
        // 0.9 adds the categories of training in what was padding in 0.8, 0.10 adds ExtensionHeader,
        // 0.11 freq columns (in what was padding of the InfoHeader).
        if (header.version_major != 0 || header.version_minor < 8 || header.version_minor > 11) {
            throw std::runtime_error("Unsupported lignum binary format version " + std::to_string(header.version_major) + "." +
                                     std::to_string(header.version_minor) + " (this lignum reads 0.8 to 0.11); save the model again " +
                                     "from its LightGBM, XGBoost, CatBoost or miter file.");
        }
        const bool has_extension = header.version_minor >= 10;
        const bool has_freq = header.version_minor >= 11;

        Model info;  // source, feature names, objective, categories, freq columns and writer
        const size_t base = read_info(binary_data->data, binary_data->size, header.n_features, has_freq, info);
        auto adopt_info = [&](Model& model) {
            model.source = info.source;
            model.feature_names = std::move(info.feature_names);
            model.objective = std::move(info.objective);
            model.written_by = std::move(info.written_by);
            model.categories = std::move(info.categories);
            model.freq_columns = std::move(info.freq_columns);
            if (!model.feature_names.empty() && model.feature_names.size() < model.n_features) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
        };

        check_count(header.n_nodes, sizeof(KNode), binary_data->size);
        check_count(header.n_offsets, sizeof(int32_t), binary_data->size);
        check_count(header.n_leaves, sizeof(double), binary_data->size);
        check_count(header.n_cat_words, sizeof(uint32_t), binary_data->size);
        const size_t expected_size = base + align(header.n_nodes * sizeof(KNode)) +
                                     align(header.n_offsets * sizeof(int32_t)) + align(header.n_leaves * sizeof(double)) +
                                     align(header.n_offsets * sizeof(uint8_t)) + align(header.n_outputs * sizeof(double)) +
                                     (header.n_outputs > 1 ? align(header.n_offsets * sizeof(uint16_t)) : 0) +
                                     align(header.n_cat_words * sizeof(uint32_t));
        if (header.n_outputs == 0) {
            throw std::runtime_error("Binary file declares zero outputs.");
        }
        if (is_oblivious) {
            // CatBoost: the header, the bias (as base scores) and the forest arrays.
            const size_t start = base + align(header.n_outputs * sizeof(double));
            if (header.n_nodes || header.n_offsets || header.n_leaves || header.n_cat_words || binary_data->size < start) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            auto forest = load_oblivious(binary_data->data, binary_data->size, start);
            // CatBoost models use these transforms only (see transform_of in catboost.cpp).
            const bool catboost_transform = header.transform == transform::Identity || header.transform == transform::Sigmoid ||
                                            header.transform == transform::Exp || header.transform == transform::Softmax;
            if (forest->dim != header.n_outputs || forest->n_columns != header.n_features || !catboost_transform) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            Model model;
            model.n_outputs = header.n_outputs;
            model.transform = header.transform;
            model.sigmoid = header.sigmoid;
            model.n_features = header.n_features;
            model.base_scores = forest->bias.data();
            model.oblivious = forest;
            model.data = forest;
            adopt_info(model);
            return model;
        }
        if (binary_data->size < expected_size) {
            throw std::runtime_error("Binary file is truncated or corrupted.");
        }

        Model model;
        model.n_outputs = header.n_outputs;
        model.sigmoid = header.sigmoid;
        model.transform = header.transform;
        model.float32 = (header.flags & header_flags::Float32) != 0;
        model.has_special_trees = (header.flags & header_flags::SpecialTrees) != 0;
        model.n_cat_words = header.n_cat_words;
        model.n_features = header.n_features;
        model.n_nodes = header.n_nodes;
        model.n_offsets = header.n_offsets;
        model.n_leaves = header.n_leaves;
        model.data = binary_data;
        adopt_info(model);

        size_t offset = base;

        if (model.n_nodes > 0) {
            model.k_nodes = reinterpret_cast<const KNode*>(binary_data->data + offset);
            offset += align(model.n_nodes * sizeof(KNode));
        }
        if (model.n_offsets > 0) {
            model.tree_offsets = reinterpret_cast<const int32_t*>(binary_data->data + offset);
            offset += align(model.n_offsets * sizeof(int32_t));
        }
        if (model.n_leaves > 0) {
            model.leaf_values = reinterpret_cast<const double*>(binary_data->data + offset);
            offset += align(model.n_leaves * sizeof(double));
        }
        if (model.n_offsets > 0) {
            model.tree_kinds = reinterpret_cast<const uint8_t*>(binary_data->data + offset);
            offset += align(model.n_offsets * sizeof(uint8_t));
        }
        model.base_scores = reinterpret_cast<const double*>(binary_data->data + offset);
        offset += align(model.n_outputs * sizeof(double));
        if (model.n_outputs > 1 && model.n_offsets > 0) {
            model.tree_outputs = reinterpret_cast<const uint16_t*>(binary_data->data + offset);
            offset += align(model.n_offsets * sizeof(uint16_t));
        }
        if (model.n_cat_words > 0) {
            model.cat_bitsets = reinterpret_cast<const uint32_t*>(binary_data->data + offset);
        }
        offset += align(model.n_cat_words * sizeof(uint32_t));

        if (has_extension) {
            if (binary_data->size < offset + sizeof(ExtensionHeader)) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            ExtensionHeader ext;
            std::memcpy(&ext, binary_data->data + offset, sizeof(ext));
            offset += sizeof(ext);

            auto add_bytes = [&](size_t& cur, uint64_t count, size_t elem) {
                check_count(count, elem, binary_data->size);
                const size_t bytes = align(static_cast<size_t>(count) * elem);
                if (bytes > binary_data->size - cur) throw std::runtime_error("Binary file is truncated or corrupted.");
                cur += bytes;
            };
            if (ext.n_leaf_widths != model.n_offsets || (ext.n_oblique > 0) != (ext.n_quantizers > 0) ||
                (ext.n_quantizer_knots > 0 && ext.n_quantizers == 0) ||
                (ext.n_ctr_tables == 0 && (ext.n_ctr_keys || ext.n_ctr_slots || ext.n_ctr_values))) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            size_t needed = offset;
            add_bytes(needed, ext.n_leaf_widths, sizeof(uint16_t));
            add_bytes(needed, ext.n_oblique, sizeof(ObliqueSplit));
            add_bytes(needed, ext.n_quantizers, sizeof(FeatureQuantizer));
            add_bytes(needed, ext.n_quantizers, sizeof(uint8_t));
            if (ext.n_quantizer_knots > 0) {
                add_bytes(needed, ext.n_quantizers + 1, sizeof(uint32_t));
                add_bytes(needed, ext.n_quantizer_knots, sizeof(double));
            }
            if (ext.n_ctr_tables > 0) {
                add_bytes(needed, ext.n_ctr_tables, sizeof(CtrTableHeader));
                add_bytes(needed, ext.n_ctr_keys, sizeof(uint64_t));
                add_bytes(needed, ext.n_ctr_slots, sizeof(uint32_t));
                add_bytes(needed, ext.n_ctr_values, sizeof(float));
            }
            (void)needed;

            const auto* widths = reinterpret_cast<const uint16_t*>(binary_data->data + offset);
            for (size_t t = 0; t < ext.n_leaf_widths; t++) {
                uint16_t w;
                std::memcpy(&w, widths + t, sizeof(w));
                // Width n_outputs exactly for the trees whose output is tree_output::All (vector
                // leaves; their leaf ranges are checked by validate_model), 1 for the others.
                const bool vector_tree = model.n_outputs > 1 && model.tree_outputs[t] == tree_output::All;
                if (w != (vector_tree ? model.n_outputs : 1U)) {
                    throw std::runtime_error("Invalid model file: leaf width " + std::to_string(w) +
                                             " does not match the tree's output.");
                }
            }
            offset += align(ext.n_leaf_widths * sizeof(uint16_t));
            model.n_oblique = ext.n_oblique;
            model.oblique_splits = ext.n_oblique ? reinterpret_cast<const ObliqueSplit*>(binary_data->data + offset) : nullptr;
            offset += align(ext.n_oblique * sizeof(ObliqueSplit));
            model.n_quantizers = ext.n_quantizers;
            model.quantizers = ext.n_quantizers ? reinterpret_cast<const FeatureQuantizer*>(binary_data->data + offset) : nullptr;
            offset += align(ext.n_quantizers * sizeof(FeatureQuantizer));
            model.quantizer_constant = ext.n_quantizers ? reinterpret_cast<const uint8_t*>(binary_data->data + offset) : nullptr;
            offset += align(ext.n_quantizers * sizeof(uint8_t));
            if (ext.n_quantizer_knots > 0) {
                model.quantizer_knot_offsets = reinterpret_cast<const uint32_t*>(binary_data->data + offset);
                offset += align((ext.n_quantizers + 1) * sizeof(uint32_t));
                model.n_quantizer_knots = ext.n_quantizer_knots;
                model.quantizer_knots = reinterpret_cast<const double*>(binary_data->data + offset);
                offset += align(ext.n_quantizer_knots * sizeof(double));
            }
            if (ext.n_ctr_tables > 0) {
                model.n_ctr_tables = ext.n_ctr_tables;
                model.ctr_tables = reinterpret_cast<const CtrTableHeader*>(binary_data->data + offset);
                offset += align(ext.n_ctr_tables * sizeof(CtrTableHeader));
                model.n_ctr_keys = ext.n_ctr_keys;
                model.ctr_keys = ext.n_ctr_keys ? reinterpret_cast<const uint64_t*>(binary_data->data + offset) : nullptr;
                offset += align(ext.n_ctr_keys * sizeof(uint64_t));
                model.n_ctr_slots = ext.n_ctr_slots;
                model.ctr_slots = ext.n_ctr_slots ? reinterpret_cast<const uint32_t*>(binary_data->data + offset) : nullptr;
                offset += align(ext.n_ctr_slots * sizeof(uint32_t));
                model.n_ctr_values = ext.n_ctr_values;
                model.ctr_values = ext.n_ctr_values ? reinterpret_cast<const float*>(binary_data->data + offset) : nullptr;
                offset += align(ext.n_ctr_values * sizeof(float));
            }
        } else if (model.n_outputs > 1) {
            for (size_t t = 0; t < model.n_offsets; t++) {
                if (model.tree_outputs[t] == tree_output::All) {
                    throw std::runtime_error("Invalid model file: vector leaves require binary format 0.10 or later.");
                }
            }
        }

        std::shared_ptr<BinnedForest> binned_mut;
        if (binned && (header.flags & header_flags::Binned)) {
            if (binary_data->size < offset + sizeof(BinnedFileHeader)) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }
            BinnedFileHeader bh;
            std::memcpy(&bh, binary_data->data + offset, sizeof(bh));
            offset += sizeof(bh);
            check_count(bh.n_nodes, sizeof(BNode), binary_data->size);
            check_count(bh.n_trees, sizeof(int32_t), binary_data->size);
            check_count(bh.n_features, sizeof(uint32_t), binary_data->size);
            check_count(bh.n_cuts, sizeof(double), binary_data->size);
            check_count(bh.n_cat_features, sizeof(BinnedCatFeature), binary_data->size);
            check_count(bh.n_table_words, sizeof(uint64_t), binary_data->size);
            check_count(bh.n_q16, sizeof(uint32_t), binary_data->size);
            check_count(bh.n_onodes, sizeof(ONode), binary_data->size);
            if (!has_extension && (bh.n_q16 || bh.n_onodes)) {
                throw std::runtime_error("Binary file is truncated or corrupted.");
            }

            auto f = std::make_shared<BinnedForest>();
            f->n_nodes = bh.n_nodes;
            f->n_trees = bh.n_trees;
            f->n_features = bh.n_features;
            f->n_cuts = bh.n_cuts;
            f->n_cat_features = bh.n_cat_features;
            f->n_table_words = bh.n_table_words;
            f->decision_words = bh.decision_words;
            f->n_q16 = bh.n_q16;
            f->n_onodes = bh.n_onodes;
            if (f->n_trees != model.n_offsets) throw std::runtime_error("Binary file is truncated or corrupted.");

            size_t needed = offset;
            for (const Section& sec : binned_sections(*f)) {
                const size_t bytes = align(sec.element_size * sec.count);
                if (bytes > binary_data->size - needed) throw std::runtime_error("Binary file is truncated or corrupted.");
                needed += bytes;
            }

            auto at = [&](size_t bytes) {
                const char* p = binary_data->data + offset;
                offset += align(bytes);
                return p;
            };
            f->nodes = reinterpret_cast<const BNode*>(at(f->n_nodes * sizeof(BNode)));
            f->roots = reinterpret_cast<const int32_t*>(at(f->n_trees * sizeof(int32_t)));
            f->tree_kind = reinterpret_cast<const uint8_t*>(at(f->n_trees * sizeof(uint8_t)));
            f->feature_of = reinterpret_cast<const uint32_t*>(at(f->n_features * sizeof(uint32_t)));
            f->feature_kind = reinterpret_cast<const uint8_t*>(at(f->n_features * sizeof(uint8_t)));
            f->zero_bin = reinterpret_cast<const uint16_t*>(at(f->n_features * sizeof(uint16_t)));
            f->cut_offsets = reinterpret_cast<const uint32_t*>(at((f->n_features + 1) * sizeof(uint32_t)));
            f->cuts = reinterpret_cast<const double*>(at(f->n_cuts * sizeof(double)));
            f->cat_features = reinterpret_cast<const BinnedCatFeature*>(at(f->n_cat_features * sizeof(BinnedCatFeature)));
            f->cat_tables = reinterpret_cast<const uint64_t*>(at(f->n_table_words * sizeof(uint64_t)));
            f->q16_columns = reinterpret_cast<const uint32_t*>(at(f->n_q16 * sizeof(uint32_t)));
            f->onodes = reinterpret_cast<const ONode*>(at(f->n_onodes * sizeof(ONode)));
            f->owner = binary_data;
            binned_mut = f;
            model.binned = f;
        }

        validate_model(model);
        if (binned_mut) {
            binned_mut->has_ctr_features = compute_has_ctr_features(*binned_mut);
            binned_mut->sym = detect_symmetric_forest(model, *binned_mut);
            binned_mut->fits_u8_codes = compute_fits_u8_codes(*binned_mut);
        }
        return model;
    }

} // namespace lignum