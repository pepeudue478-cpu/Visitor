#include "vstrx.h"

#include "base64.hpp"
#include "ggml.h"
#include "gguf.h"
#include "hash/hash.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cctype>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#if defined(_WIN32)
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

using json = vstrx_json;

json parse_json_no_throw(const std::string & text) {
    return json::parse(text, nullptr, false);
}

namespace {

constexpr uint64_t VSTRX_FOOT_MAGIC = 0x31444e4552545356ULL; // "VSTREND1"
constexpr uint64_t VSTRX_REC_MAGIC  = 0x0043455252545356ULL; // "VSTRREC\0"
constexpr size_t REC_HDR_SIZE = 72;
constexpr size_t FOOTER_SIZE = 24;

struct file_closer {
    void operator()(FILE * f) const { if (f) fclose(f); }
};

struct model_file_lock {
    int fd = -1;
    explicit model_file_lock(const std::filesystem::path & path) {
#if defined(_WIN32)
        (void) path;
#else
        fd = open(path.string().c_str(), O_RDWR);
        if (fd < 0 || flock(fd, LOCK_EX) != 0) {
            if (fd >= 0) close(fd);
            fd = -1;
            throw std::runtime_error("cannot lock model for plasticity");
        }
#endif
    }
    ~model_file_lock() {
#if !defined(_WIN32)
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
#endif
    }
};

struct gguf_closer {
    void operator()(gguf_context * p) const { if (p) gguf_free(p); }
};

struct ggml_closer {
    void operator()(ggml_context * p) const { if (p) ggml_free(p); }
};

uint64_t read_le64(const uint8_t * p) {
    uint64_t out = 0;
    for (int i = 0; i < 8; ++i) out |= uint64_t(p[i]) << (8 * i);
    return out;
}

void write_le64(uint8_t * p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i));
}

uint32_t read_le32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

void write_le32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}

std::string json_string(const json & j, const std::string & key, const std::string & fallback = "") {
    return j.contains(key) && j.at(key).is_string() ? j.at(key).get<std::string>() : fallback;
}

double json_number(const json & j, const std::string & key, double fallback) {
    return j.contains(key) && j.at(key).is_number() ? j.at(key).get<double>() : fallback;
}

bool json_bool(const json & j, const std::string & key, bool fallback = false) {
    return j.contains(key) && j.at(key).is_boolean() ? j.at(key).get<bool>() : fallback;
}

std::vector<std::string> json_strings(const json & j, const std::string & key) {
    std::vector<std::string> out;
    if (!j.contains(key) || !j.at(key).is_array()) return out;
    for (const auto & item : j.at(key)) {
        if (item.is_string()) out.push_back(item.get<std::string>());
    }
    return out;
}

struct visitor_record {
    std::string type;
    uint64_t created_ns = 0;
    uint64_t offset = 0;
    std::vector<uint8_t> payload;
};

struct visitor_footer {
    uint64_t section_start = 0;
    uint64_t count = 0;
};

int file_seek(FILE * f, uint64_t offset, int whence) {
#if defined(_WIN32)
    return _fseeki64(f, __int64(offset), whence);
#else
    return fseeko(f, off_t(offset), whence);
#endif
}

uint64_t file_tell(FILE * f) {
#if defined(_WIN32)
    return uint64_t(_ftelli64(f));
#else
    return uint64_t(ftello(f));
#endif
}

bool read_exact(FILE * f, uint64_t offset, void * dst, size_t size) {
    if (file_seek(f, offset, SEEK_SET) != 0) return false;
    return fread(dst, 1, size, f) == size;
}

bool write_exact(FILE * f, uint64_t offset, const void * src, size_t size) {
    if (file_seek(f, offset, SEEK_SET) != 0) return false;
    return fwrite(src, 1, size, f) == size;
}

std::optional<visitor_footer> read_footer(FILE * f) {
    if (file_seek(f, 0, SEEK_END) != 0) return std::nullopt;
    const uint64_t end = file_tell(f);
    if (end < FOOTER_SIZE) return std::nullopt;
    std::array<uint8_t, FOOTER_SIZE> raw{};
    if (!read_exact(f, uint64_t(end) - FOOTER_SIZE, raw.data(), raw.size())) return std::nullopt;
    if (read_le64(raw.data()) != VSTRX_FOOT_MAGIC) return std::nullopt;
    visitor_footer out{read_le64(raw.data() + 8), read_le64(raw.data() + 16)};
    if (out.section_start > end || out.count > 1000000) return std::nullopt;
    return out;
}

std::vector<visitor_record> read_records(FILE * f, const std::set<std::string> & load_types) {
    std::vector<visitor_record> out;
    const auto footer = read_footer(f);
    if (!footer) return out;
    uint64_t pos = footer->section_start;
    for (uint64_t index = 0; index < footer->count; ++index) {
        std::array<uint8_t, REC_HDR_SIZE> hdr{};
        if (!read_exact(f, pos, hdr.data(), hdr.size())) throw std::runtime_error("truncated Visitor record header");
        if (read_le64(hdr.data()) != VSTRX_REC_MAGIC) throw std::runtime_error("bad Visitor record magic");
        const uint64_t payload_len = read_le64(hdr.data() + 32);
        if (payload_len > 128ull * 1024ull * 1024ull) throw std::runtime_error("Visitor record payload too large");
        visitor_record rec;
        rec.created_ns = read_le64(hdr.data() + 24);
        rec.offset = pos;
        rec.type.assign(reinterpret_cast<const char *>(hdr.data() + 8), 16);
        const auto nul = std::find(rec.type.begin(), rec.type.end(), '\0');
        rec.type.resize(size_t(std::distance(rec.type.begin(), nul)));
        if (load_types.count(rec.type) != 0) {
            rec.payload.resize(size_t(payload_len));
            if (payload_len && !read_exact(f, pos + REC_HDR_SIZE, rec.payload.data(), rec.payload.size())) {
                throw std::runtime_error("truncated Visitor record payload");
            }
            const auto digest = hash_sha256(rec.payload.data(), rec.payload.size());
            if (!std::equal(digest.begin(), digest.end(), hdr.data() + 40)) {
                throw std::runtime_error("Visitor record sha256 verification failed");
            }
        }
        out.push_back(std::move(rec));
        pos += REC_HDR_SIZE + payload_len;
    }
    return out;
}

void append_record(const std::filesystem::path & path, const std::string & type, const std::vector<uint8_t> & payload) {
    FILE * raw = fopen(path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for Visitor ledger append");
    std::unique_ptr<FILE, file_closer> f(raw);
    uint64_t section_start = 0;
    uint64_t count = 0;
    uint64_t write_at = 0;
    if (file_seek(f.get(), 0, SEEK_END) != 0) throw std::runtime_error("cannot seek model file");
    const uint64_t end = file_tell(f.get());
    const auto footer = read_footer(f.get());
    if (footer) {
        section_start = footer->section_start;
        count = footer->count;
        write_at = end - FOOTER_SIZE;
    } else {
        section_start = end;
        write_at = end;
    }
    if (type.size() > 15) throw std::runtime_error("Visitor record type too long");
    std::array<uint8_t, REC_HDR_SIZE> hdr{};
    write_le64(hdr.data(), VSTRX_REC_MAGIC);
    std::memset(hdr.data() + 8, 0, 16);
    std::memcpy(hdr.data() + 8, type.data(), type.size());
    write_le64(hdr.data() + 24, uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count()));
    write_le64(hdr.data() + 32, payload.size());
    const auto digest = hash_sha256(payload.data(), payload.size());
    std::copy(digest.begin(), digest.end(), hdr.data() + 40);
    if (!write_exact(f.get(), write_at, hdr.data(), hdr.size()) ||
        (!payload.empty() && !write_exact(f.get(), write_at + REC_HDR_SIZE, payload.data(), payload.size()))) {
        throw std::runtime_error("cannot append Visitor record");
    }
    std::array<uint8_t, FOOTER_SIZE> foot{};
    write_le64(foot.data(), VSTRX_FOOT_MAGIC);
    write_le64(foot.data() + 8, section_start);
    write_le64(foot.data() + 16, count + 1);
    if (!write_exact(f.get(), write_at + REC_HDR_SIZE + payload.size(), foot.data(), foot.size())) {
        throw std::runtime_error("cannot append Visitor footer");
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush Visitor ledger");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
}

struct gguf_tensor_info {
    std::string name;
    enum ggml_type type = GGML_TYPE_F32;
    int64_t width = 0;
    int64_t rows = 0;
    size_t row_bytes = 0;
    uint64_t data_offset = 0;
};

gguf_tensor_info find_tensor(const std::filesystem::path & path, const std::string & name) {
    ggml_context * meta_raw = nullptr;
    gguf_init_params params = {true, &meta_raw};
    std::unique_ptr<gguf_context, gguf_closer> meta(gguf_init_from_file(path.c_str(), params));
    std::unique_ptr<ggml_context, ggml_closer> ctx(meta_raw);
    if (!meta || !ctx) throw std::runtime_error("cannot parse GGUF metadata");
    ggml_tensor * tensor = ggml_get_tensor(ctx.get(), name.c_str());
    if (!tensor) throw std::runtime_error("tensor not found: " + name);
    const int tensor_idx = gguf_find_tensor(meta.get(), name.c_str());
    if (tensor_idx < 0) throw std::runtime_error("tensor not found in GGUF index: " + name);
    gguf_tensor_info out;
    out.name = name;
    out.type = tensor->type;
    out.width = tensor->ne[0];
    out.rows = ggml_nrows(tensor);
    out.row_bytes = ggml_row_size(tensor->type, out.width);
    out.data_offset = uint64_t(gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), tensor_idx));
    return out;
}

struct gguf_layout_tensor {
    std::string name;
    enum ggml_type type = GGML_TYPE_F32;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t dim_pos = 0;
    uint64_t offset_pos = 0;
    bool structural_target = false;
    bool structural_rows = false;
    std::vector<uint64_t> new_dims;
    uint64_t new_nbytes = 0;
};

struct gguf_layout {
    std::vector<uint8_t> header;
    std::vector<gguf_layout_tensor> tensors;
    uint64_t data_start = 0;
    uint64_t base_end = 0;
    uint64_t alignment = 32;
    uint64_t n_ff = 0;
    uint64_t n_ff_pos = 0;
    uint64_t layers = 0;
};

size_t gguf_scalar_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: throw std::runtime_error("unknown GGUF metadata type");
    }
}

bool ends_with(const std::string & text, const std::string & suffix) {
    return text.size() >= suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string gguf_read_string(const std::vector<uint8_t> & data, uint64_t & pos) {
    if (pos + 8 > data.size()) throw std::runtime_error("truncated GGUF string length");
    const uint64_t n = read_le64(data.data() + pos);
    pos += 8;
    if (n > 1024 * 1024 || pos + n > data.size()) throw std::runtime_error("truncated GGUF string");
    std::string out(reinterpret_cast<const char *>(data.data() + pos), size_t(n));
    pos += n;
    return out;
}

void gguf_skip_string(const std::vector<uint8_t> & data, uint64_t & pos) {
    (void) gguf_read_string(data, pos);
}

gguf_layout scan_gguf_layout(const std::filesystem::path & path) {
    FILE * raw = fopen(path.string().c_str(), "rb");
    if (!raw) throw std::runtime_error("cannot open GGUF for structural scan");
    std::unique_ptr<FILE, file_closer> f(raw);
    constexpr size_t MAX_HEADER = 64 * 1024 * 1024;
    std::vector<uint8_t> data(MAX_HEADER);
    const size_t got = fread(data.data(), 1, data.size(), f.get());
    if (got < 24) throw std::runtime_error("truncated GGUF header");
    data.resize(got);
    if (read_le32(data.data()) != 0x46554747u) throw std::runtime_error("not a GGUF checkpoint");
    const uint64_t tensor_count = read_le64(data.data() + 8);
    const uint64_t kv_count = read_le64(data.data() + 16);
    if (tensor_count > 100000 || kv_count > 100000) throw std::runtime_error("invalid GGUF counts");
    uint64_t pos = 24;
    std::string arch;
    uint64_t block_count = 0;
    pos = 24;
    uint64_t n_ff = 0;
    uint64_t n_ff_pos = 0;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
        const std::string key = gguf_read_string(data, pos);
        const uint32_t type = uint32_t(read_le32(data.data() + pos));
        pos += 4;
        if (type == 8) {
            const std::string value = gguf_read_string(data, pos);
            if (key == "general.architecture") arch = value;
        } else if (type == 9) {
            const uint32_t subtype = uint32_t(read_le32(data.data() + pos));
            const uint64_t count = read_le64(data.data() + pos + 4);
            pos += 12;
            for (uint64_t j = 0; j < count; ++j) {
                if (subtype == 8) gguf_skip_string(data, pos);
                else pos += gguf_scalar_size(subtype);
            }
        } else {
            const uint64_t value_pos = pos;
            const size_t size = gguf_scalar_size(type);
            uint64_t value = 0;
            if (size == 4) value = read_le32(data.data() + pos);
            else if (size == 8) value = read_le64(data.data() + pos);
            else if (size == 2) value = uint64_t(data[pos]) | uint64_t(data[pos + 1]) << 8;
            else value = data[pos];
            pos += size;
            if (!arch.empty() && key == arch + ".feed_forward_length") {
                n_ff = value;
                n_ff_pos = value_pos;
            }
            if (!arch.empty() && key == arch + ".block_count") block_count = value;
            if (key == "general.alignment") alignment = value;
        }
    }
    if (arch.empty() || n_ff == 0 || n_ff_pos == 0 || block_count == 0 || block_count > 512) {
        throw std::runtime_error("GGUF lacks a supported feed-forward shape declaration");
    }

    gguf_layout layout;
    layout.n_ff = n_ff;
    layout.n_ff_pos = n_ff_pos;
    layout.layers = block_count;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        gguf_layout_tensor tensor;
        tensor.name = gguf_read_string(data, pos);
        if (pos + 4 > data.size()) throw std::runtime_error("truncated GGUF tensor dimensions");
        const uint32_t n_dims = read_le32(data.data() + pos);
        pos += 4;
        if (n_dims == 0 || n_dims > GGML_MAX_DIMS || pos + uint64_t(n_dims) * 8 + 12 > data.size()) {
            throw std::runtime_error("invalid GGUF tensor dimensions");
        }
        tensor.dim_pos = pos;
        for (uint32_t d = 0; d < n_dims; ++d) {
            tensor.dims.push_back(read_le64(data.data() + pos));
            pos += 8;
        }
        const uint32_t raw_type = read_le32(data.data() + pos);
        pos += 4;
        if (raw_type >= GGML_TYPE_COUNT) throw std::runtime_error("invalid GGUF tensor type");
        tensor.type = static_cast<enum ggml_type>(raw_type);
        tensor.offset_pos = pos;
        tensor.offset = read_le64(data.data() + pos);
        pos += 8;
        uint64_t elems = 1;
        for (uint64_t d : tensor.dims) {
            if (d == 0 || elems > UINT64_MAX / d) throw std::runtime_error("invalid GGUF tensor shape");
            elems *= d;
        }
        const int64_t block = ggml_blck_size(tensor.type);
        const size_t type_size = ggml_type_size(tensor.type);
        if (block <= 0 || elems % uint64_t(block) != 0) throw std::runtime_error("unaligned quantized tensor shape");
        tensor.nbytes = elems / uint64_t(block) * type_size;
        layout.tensors.push_back(std::move(tensor));
    }
    if (alignment == 0 || alignment > 4096) throw std::runtime_error("invalid GGUF alignment");
    layout.alignment = alignment;
    layout.data_start = pos + (uint64_t(-int64_t(pos)) % layout.alignment);
    if (layout.data_start > data.size()) throw std::runtime_error("GGUF tensor header exceeds scan window");
    layout.header.assign(data.begin(), data.begin() + layout.data_start);
    layout.base_end = 0;
    for (const auto & tensor : layout.tensors) {
        layout.base_end = std::max(layout.base_end, layout.data_start + tensor.offset + tensor.nbytes);
    }
    layout.base_end += uint64_t(-int64_t(layout.base_end)) % layout.alignment;
    return layout;
}

void copy_file_bytes(FILE * src, FILE * dst, uint64_t offset, uint64_t size) {
    if (file_seek(src, offset, SEEK_SET) != 0) throw std::runtime_error("cannot seek source tensor");
    std::vector<uint8_t> buf(1024 * 1024);
    uint64_t left = size;
    while (left) {
        const size_t chunk = size_t(std::min<uint64_t>(left, buf.size()));
        if (fread(buf.data(), 1, chunk, src) != chunk) throw std::runtime_error("cannot read source tensor");
        if (fwrite(buf.data(), 1, chunk, dst) != chunk) throw std::runtime_error("cannot write transformed tensor");
        left -= chunk;
    }
}

std::vector<uint8_t> make_random_rows(enum ggml_type type, int64_t width, int64_t rows, uint64_t seed) {
    const size_t row_bytes = ggml_row_size(type, width);
    std::vector<uint8_t> out(size_t(rows) * row_bytes);
    const auto * traits = ggml_get_type_traits(type);
    if (!traits || !traits->from_float_ref) return out;
    std::mt19937 rng{uint32_t(seed)};
    std::normal_distribution<float> normal(0.0f, 0.01f);
    std::vector<float> vals(size_t(width), 0.0f);
    for (int64_t row = 0; row < rows; ++row) {
        for (float & x : vals) x = normal(rng);
        if (type == GGML_TYPE_F32) std::memcpy(out.data() + row * row_bytes, vals.data(), std::min(row_bytes, vals.size() * sizeof(float)));
        else traits->from_float_ref(vals.data(), out.data() + row * row_bytes, width);
    }
    return out;
}

uint64_t reshape_feed_forward_neurons(vstrx_runtime & runtime, uint64_t growth, bool growing, const std::vector<std::string> & trigger_terms = {}) {
    if (growth == 0 || growth % 32 != 0) throw std::runtime_error("neuron growth must be a positive multiple of 32");
    gguf_layout layout = scan_gguf_layout(runtime.model_path);
    std::map<std::string, bool> target_modes;
    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        target_modes["blk." + std::to_string(layer) + ".ffn_gate.weight"] = true;
        target_modes["blk." + std::to_string(layer) + ".ffn_up.weight"] = true;
        target_modes["blk." + std::to_string(layer) + ".ffn_down.weight"] = false;
    }
    uint64_t targets = 0;
    for (auto & tensor : layout.tensors) {
        const auto mode = target_modes.find(tensor.name);
        if (mode == target_modes.end()) continue;
        if (tensor.dims.size() < 2) throw std::runtime_error("feed-forward tensor is not a matrix");
        const uint64_t ff_dim = mode->second ? tensor.dims.back() : tensor.dims.front();
        if (ff_dim != layout.n_ff) throw std::runtime_error("feed-forward metadata mismatch");
        const int64_t block = ggml_blck_size(tensor.type);
        if (!mode->second && growth % uint64_t(block) != 0) {
            throw std::runtime_error("neuron growth is not aligned to the output quantization block");
        }
        tensor.structural_target = true;
        tensor.structural_rows = mode->second;
        tensor.new_dims = tensor.dims;
        if (tensor.structural_rows) {
            if (!growing && tensor.new_dims.back() <= growth) throw std::runtime_error("feed-forward rows underflow");
            tensor.new_dims.back() += growing ? growth : -growth;
        } else {
            if (!growing && tensor.new_dims.front() <= growth) throw std::runtime_error("feed-forward columns underflow");
            tensor.new_dims.front() += growing ? growth : -growth;
        }
        uint64_t elems = 1;
        for (uint64_t d : tensor.new_dims) elems *= d;
        tensor.new_nbytes = elems / uint64_t(block) * ggml_type_size(tensor.type);
        ++targets;
    }
    if (targets != layout.layers * 3) throw std::runtime_error("incomplete feed-forward tensor set");

    FILE * raw_src = fopen(runtime.model_path.string().c_str(), "rb");
    if (!raw_src) throw std::runtime_error("cannot open model for structural growth");
    std::unique_ptr<FILE, file_closer> src(raw_src);
    const auto old_records = read_records(src.get(), {"vstrx", "vstrxrt-x64", "vstrx-interest", "vstrx-mutation", "vstrx-prune", "vstrx-memory", "vstrx-wiring", "vstrx-calib", "vstrx-repair", "vstrx-consolid"});
    const auto permissions = std::filesystem::status(runtime.model_path).permissions();

    std::vector<uint64_t> new_offsets(layout.tensors.size());
    std::map<std::string, size_t> tensor_index;
    for (size_t i = 0; i < layout.tensors.size(); ++i) tensor_index[layout.tensors[i].name] = i;
    std::vector<size_t> order(layout.tensors.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return layout.tensors[a].offset < layout.tensors[b].offset; });
    uint64_t cursor = 0;
    for (size_t idx : order) {
        auto & tensor = layout.tensors[idx];
        cursor += uint64_t(-int64_t(cursor)) % layout.alignment;
        new_offsets[idx] = cursor;
        cursor += tensor.structural_target ? tensor.new_nbytes : tensor.nbytes;
    }
    for (size_t i = 0; i < layout.tensors.size(); ++i) {
        auto & tensor = layout.tensors[i];
        for (size_t d = 0; d < tensor.dims.size(); ++d) {
            write_le64(layout.header.data() + tensor.dim_pos + d * 8, tensor.structural_target ? tensor.new_dims[d] : tensor.dims[d]);
        }
        write_le64(layout.header.data() + tensor.offset_pos, new_offsets[i]);
    }
    write_le32(layout.header.data() + layout.n_ff_pos, uint32_t(growing ? layout.n_ff + growth : layout.n_ff - growth));

    std::filesystem::path tmp = runtime.model_path;
    tmp += ".vstrx-structure.tmp";
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    FILE * raw_out = fopen(tmp.string().c_str(), "wb");
    if (!raw_out) throw std::runtime_error("cannot create structural growth artifact");
    std::unique_ptr<FILE, file_closer> out(raw_out);
    if (fwrite(layout.header.data(), 1, layout.header.size(), out.get()) != layout.header.size()) {
        throw std::runtime_error("cannot write structural GGUF header");
    }
    cursor = 0;
    for (size_t idx : order) {
        auto & tensor = layout.tensors[idx];
        const uint64_t pad = uint64_t(-int64_t(cursor)) % layout.alignment;
        for (uint64_t i = 0; i < pad; ++i) {
            if (fputc(0, out.get()) == EOF) throw std::runtime_error("cannot write tensor alignment");
        }
        cursor += pad;
        if (!tensor.structural_target) {
            copy_file_bytes(src.get(), out.get(), layout.data_start + tensor.offset, tensor.nbytes);
            cursor += tensor.nbytes;
            continue;
        }
        std::vector<uint8_t> raw(size_t(tensor.nbytes));
        if (!read_exact(src.get(), layout.data_start + tensor.offset, raw.data(), raw.size())) {
            throw std::runtime_error("cannot read feed-forward tensor");
        }
        if (tensor.structural_rows) {
            if (growing) {
                const int64_t width = int64_t(tensor.dims.front());
                auto added = make_random_rows(tensor.type, width, int64_t(growth), 0x56535452 + uint64_t(idx));
                if (fwrite(raw.data(), 1, raw.size(), out.get()) != raw.size() ||
                    fwrite(added.data(), 1, added.size(), out.get()) != added.size()) {
                    throw std::runtime_error("cannot write expanded projection tensor");
                }
            } else if (fwrite(raw.data(), 1, size_t(tensor.new_nbytes), out.get()) != size_t(tensor.new_nbytes)) {
                throw std::runtime_error("cannot write pruned projection tensor");
            }
        } else {
            const size_t row_bytes = size_t(ggml_row_size(tensor.type, int64_t(tensor.dims.front())));
            const size_t new_row_bytes = size_t(ggml_row_size(tensor.type, int64_t(tensor.new_dims.front())));
            const size_t added_row = size_t(growth / uint64_t(ggml_blck_size(tensor.type)) * ggml_type_size(tensor.type));
            const int64_t rows = int64_t(tensor.dims.back());
            const std::vector<uint8_t> zeros(added_row);
            for (int64_t row = 0; row < rows; ++row) {
                const uint8_t * begin = raw.data() + row * row_bytes;
                const size_t base_bytes = growing ? row_bytes : new_row_bytes;
                if (fwrite(begin, 1, base_bytes, out.get()) != base_bytes ||
                    (growing && !zeros.empty() && fwrite(zeros.data(), 1, zeros.size(), out.get()) != zeros.size())) {
                    throw std::runtime_error("cannot write reshaped output tensor");
                }
            }
        }
        cursor += tensor.new_nbytes;
    }
    const uint64_t tail_pad = uint64_t(-int64_t(cursor)) % layout.alignment;
    for (uint64_t i = 0; i < tail_pad; ++i) {
        if (fputc(0, out.get()) == EOF) throw std::runtime_error("cannot write structural tail alignment");
    }
    if (fflush(out.get()) != 0) throw std::runtime_error("cannot flush structural artifact");
#if defined(_WIN32)
    _commit(_fileno(out.get()));
#else
    fsync(fileno(out.get()));
#endif
    out.reset();
    std::filesystem::permissions(tmp, permissions, ec);

    // mutation/prune/memory records must survive structural rewrites: their row
    // indices remain valid because growth only appends rows, so adaptation backups
    // stay restorable. without this, every memory write (which grows slots) destroyed
    // the companion plasticity backups and forgetting could never reverse them.
    std::set<size_t> preserved;
    for (const char * type : {"vstrx", "vstrxrt-x64", "vstrx-interest"}) {
        for (size_t i = old_records.size(); i-- > 0;) {
            if (old_records[i].type == type && !old_records[i].payload.empty()) {
                preserved.insert(i);
                break;
            }
        }
    }
    for (size_t i = 0; i < old_records.size(); ++i) {
        if (old_records[i].payload.empty()) continue;
        if (old_records[i].type == "vstrx-mutation" || old_records[i].type == "vstrx-prune" ||
            old_records[i].type == "vstrx-memory" || old_records[i].type == "vstrx-wiring" ||
            old_records[i].type == "vstrx-calib" || old_records[i].type == "vstrx-repair" ||
            old_records[i].type == "vstrx-consolid") {
            preserved.insert(i);
        }
    }
    for (size_t i = 0; i < old_records.size(); ++i) {
        if (preserved.count(i) != 0) append_record(tmp, old_records[i].type, old_records[i].payload);
    }
    json structure = json::object();
    structure["format"] = "vstrx.structure.v0";
    structure["kind"] = growing ? "feed_forward_neuron_growth" : "feed_forward_neuron_prune";
    structure["turn"] = runtime.plastic_turn;
    structure["layers"] = layout.layers;
    structure["growth_per_layer"] = growth;
    structure["trigger_terms"] = trigger_terms;
    structure["old_n_ff"] = layout.n_ff;
    structure["new_n_ff"] = growing ? layout.n_ff + growth : layout.n_ff - growth;
    structure["behavior"] = growing ? "zero-initialized output synapses initially preserve the prior function; vstrx-wiring may activate them" : "inactive trailing neurons physically removed";
    structure["adaptation_history"] = "reset because prior row offsets no longer apply";
    const std::string dumped = structure.dump();
    append_record(tmp, "vstrx-structure", std::vector<uint8_t>(dumped.begin(), dumped.end()));

    std::filesystem::rename(tmp, runtime.model_path);
#if !defined(_WIN32)
    const std::string dir = runtime.model_path.parent_path().string();
    const int dfd = open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        fsync(dfd);
        close(dfd);
    }
#endif
    runtime.adaptation_records.clear();
    runtime.adaptations.clear();
    runtime.interest_record_offset = 0;
    runtime.interest_record_capacity = 0;
    std::unique_ptr<FILE, file_closer> rebuilt(fopen(runtime.model_path.string().c_str(), "rb"));
    if (rebuilt) {
        const auto rebuilt_records = read_records(rebuilt.get(), {"vstrx-interest"});
        for (const auto & rec : rebuilt_records) {
            if (rec.type == "vstrx-interest") {
                runtime.interest_record_offset = rec.offset;
                runtime.interest_record_capacity = rec.payload.size();
            }
        }
    }
    return growth * layout.layers;
}

uint64_t grow_feed_forward_neurons(vstrx_runtime & runtime, uint64_t growth, const std::vector<std::string> & trigger_terms = {}) {
    return reshape_feed_forward_neurons(runtime, growth, true, trigger_terms);
}

uint64_t prune_feed_forward_neurons(vstrx_runtime & runtime, uint64_t growth) {
    return reshape_feed_forward_neurons(runtime, growth, false);
}

std::vector<std::string> load_tokens(const std::filesystem::path & path) {
    ggml_context * meta_raw = nullptr;
    gguf_init_params params = {true, &meta_raw};
    std::unique_ptr<gguf_context, gguf_closer> meta(gguf_init_from_file(path.c_str(), params));
    std::unique_ptr<ggml_context, ggml_closer> ctx(meta_raw);
    if (!meta) throw std::runtime_error("cannot parse GGUF metadata");
    const int kid = gguf_find_key(meta.get(), "tokenizer.ggml.tokens");
    if (kid < 0 || gguf_get_kv_type(meta.get(), kid) != GGUF_TYPE_ARRAY ||
        gguf_get_arr_type(meta.get(), kid) != GGUF_TYPE_STRING) {
        throw std::runtime_error("tokenizer.ggml.tokens not found");
    }
    const size_t n = gguf_get_arr_n(meta.get(), kid);
    std::vector<std::string> out;
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) out.emplace_back(gguf_get_arr_str(meta.get(), kid, i));
    return out;
}

std::string lowercase_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string latin_ascii_fold(const std::string & text) {
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        const unsigned char c = (unsigned char) text[i];
        if (c == 0xc3 && i + 1 < text.size()) {
            const unsigned char n = (unsigned char) text[i + 1];
            char replacement = 0;
            if (n == 0x80 || n == 0x81 || n == 0x82 || n == 0x83 || n == 0x84 || n == 0x85 ||
                n == 0xa0 || n == 0xa1 || n == 0xa2 || n == 0xa3 || n == 0xa4 || n == 0xa5) replacement = 'a';
            else if (n == 0x88 || n == 0x89 || n == 0x8a || n == 0x8b || n == 0xa8 || n == 0xa9 || n == 0xaa || n == 0xab) replacement = 'e';
            else if (n == 0x8c || n == 0x8d || n == 0x8e || n == 0x8f || n == 0xac || n == 0xad || n == 0xae || n == 0xaf) replacement = 'i';
            else if (n == 0x92 || n == 0x93 || n == 0x94 || n == 0x95 || n == 0x96 || n == 0x98 ||
                     n == 0xb2 || n == 0xb3 || n == 0xb4 || n == 0xb5 || n == 0xb6 || n == 0xb8) replacement = 'o';
            else if (n == 0x99 || n == 0x9a || n == 0x9b || n == 0x9c || n == 0xb9 || n == 0xba || n == 0xbb || n == 0xbc) replacement = 'u';
            else if (n == 0x91 || n == 0xb1) replacement = 'n';
            else if (n == 0x87 || n == 0xa7) replacement = 'c';
            else if (n == 0x9d || n == 0x9f || n == 0xbd || n == 0xbf) replacement = 'y';
            if (replacement) {
                out.push_back(replacement);
                ++i;
                continue;
            }
        }
        out.push_back(text[i]);
    }
    return lowercase_ascii(out);
}

std::vector<std::string> crosslingual_terms(const std::string & folded) {
    static const std::unordered_map<std::string, std::vector<std::string>> translations = {
        {"astronomia", {"astronomy", "astronomical", "space"}},
        {"biologia", {"biology", "biological"}},
        {"ciencia", {"science", "scientific"}},
        {"cocina", {"cooking", "culinary"}},
        {"computacion", {"computing", "computer"}},
        {"derecho", {"law", "legal"}},
        {"economia", {"economy", "economics", "economic"}},
        {"filosofia", {"philosophy", "philosophical"}},
        {"fisica", {"physics", "physical"}},
        {"geologia", {"geology", "geological"}},
        {"historia", {"history", "historical"}},
        {"literatura", {"literature", "literary"}},
        {"marina", {"marine", "ocean", "sea"}},
        {"marino", {"marine", "ocean", "sea"}},
        {"matematica", {"mathematics", "math"}},
        {"matematicas", {"mathematics", "math"}},
        {"medicina", {"medicine", "medical"}},
        {"musica", {"music", "musical"}},
        {"politica", {"politics", "political"}},
        {"programacion", {"programming", "program", "code"}},
        {"psicologia", {"psychology", "psychological"}},
        {"quimica", {"chemistry", "chemical"}},
    };
    const auto found = translations.find(folded);
    return found == translations.end() ? std::vector<std::string>{} : found->second;
}

std::vector<std::string> expand_terms(const std::vector<std::string> & terms) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    for (const auto & term : terms) {
        if (seen.insert(term).second) out.push_back(term);
        const std::string folded = latin_ascii_fold(term);
        if (folded != term && seen.insert(folded).second) out.push_back(folded);
        for (const auto & translated : crosslingual_terms(folded)) {
            if (seen.insert(translated).second) out.push_back(translated);
        }
        std::string current;
        for (unsigned char c : term) {
            if (std::isalnum(c) || c >= 0x80 || c == '_' || c == '-') current.push_back(char(std::tolower(c)));
            else {
                if (!current.empty() && seen.insert(current).second) out.push_back(current);
                current.clear();
            }
        }
        if (!current.empty() && seen.insert(current).second) out.push_back(current);
    }
    return out;
}

std::string folded_token_piece(std::string stripped) {
    if (stripped.rfind("\xe2\x96\x81", 0) == 0) stripped.erase(0, 3);
    while (!stripped.empty() && stripped[0] == ' ') stripped.erase(stripped.begin());
    return latin_ascii_fold(lowercase_ascii(stripped));
}

std::vector<int64_t> select_subword_rows(const std::vector<std::string> & tokens,
                                         const std::vector<std::string> & terms,
                                         int max_rows) {
    std::vector<int64_t> rows;
    std::set<int64_t> used;
    for (const std::string & term_raw : terms) {
        std::string term;
        for (unsigned char c : latin_ascii_fold(lowercase_ascii(term_raw))) {
            if (std::isalnum(c)) term.push_back(char(c));
        }
        if (term.size() < 5) continue;
        std::vector<int64_t> segmented;
        size_t pos = 0;
        while (pos < term.size() && segmented.size() < 4) {
            int64_t best_id = -1;
            size_t best_len = 0;
            for (size_t i = 0; i < tokens.size(); ++i) {
                const std::string piece = folded_token_piece(tokens[i]);
                if (piece.size() < 2 || piece.size() > 24 || pos + piece.size() > term.size()) continue;
                if (piece.size() <= best_len) continue;
                if (term.compare(pos, piece.size(), piece) == 0) {
                    best_id = int64_t(i);
                    best_len = piece.size();
                }
            }
            if (best_id < 0) break;
            if (used.insert(best_id).second) segmented.push_back(best_id);
            pos += best_len;
        }
        const bool complete = pos == term.size();
        const bool nearly_complete = pos + 1 == term.size() && pos >= 4;
        if ((complete || nearly_complete) && !segmented.empty()) {
            for (int64_t row : segmented) {
                if (std::find(rows.begin(), rows.end(), row) == rows.end()) rows.push_back(row);
                if (int(rows.size()) >= max_rows) return rows;
            }
        }
    }
    return rows;
}

std::vector<int64_t> select_token_rows(const std::vector<std::string> & tokens,
                                       const std::vector<std::string> & terms,
                                       int per_term,
                                       int max_rows) {
    struct match { int score; int64_t id; };
    std::vector<int64_t> rows;
    std::set<int64_t> used;
    for (const std::string & term_raw : terms) {
        const std::string term = lowercase_ascii(term_raw);
        std::vector<match> matches;
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::string stripped = tokens[i];
            if (stripped.rfind("\xe2\x96\x81", 0) == 0) stripped.erase(0, 3);
            while (!stripped.empty() && stripped[0] == ' ') stripped.erase(stripped.begin());
            const std::string piece = lowercase_ascii(stripped);
            int score = -1;
            if (piece == term) score = 0;
            else if (piece.find(term) != std::string::npos) score = 2;
            if (score >= 0) matches.push_back({score, int64_t(i)});
        }
        std::sort(matches.begin(), matches.end(), [](const match & a, const match & b) {
            return a.score == b.score ? a.id < b.id : a.score < b.score;
        });
        int count = 0;
        for (const auto & item : matches) {
            if (used.insert(item.id).second) {
                rows.push_back(item.id);
                if (++count >= per_term) break;
            }
        }
    }
    if (rows.size() > size_t(max_rows)) throw std::runtime_error("too many token rows selected");
    std::sort(rows.begin(), rows.end());
    return rows;
}

uint64_t stable_hash(const std::string & text) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : text) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::optional<int64_t> token_row_for_term(const std::vector<std::string> & tokens, const std::string & term_raw) {
    const std::string term = lowercase_ascii(term_raw);
    const bool capitalized = !term_raw.empty() && std::isupper(static_cast<unsigned char>(term_raw[0]));
    int64_t partial = -1;
    int64_t caseexact = -1;
    int64_t lowerexact = -1;
    for (size_t i = 0; i < tokens.size(); ++i) {
        std::string piece = tokens[i];
        if (piece.rfind("\xe2\x96\x81", 0) == 0) piece.erase(0, 3);
        while (!piece.empty() && piece[0] == ' ') piece.erase(piece.begin());
        if (capitalized && caseexact < 0 && piece == term_raw) caseexact = int64_t(i);
        piece = lowercase_ascii(piece);
        if (piece == term) {
            if (!capitalized) return int64_t(i);
            if (lowerexact < 0) lowerexact = int64_t(i);
        }
        if (partial < 0 && piece.find(term) != std::string::npos) partial = int64_t(i);
    }
    if (caseexact >= 0) return caseexact;
    if (lowerexact >= 0) return lowerexact;
    return partial >= 0 ? std::optional<int64_t>(partial) : std::nullopt;
}

struct mutation_result {
    std::string mutation_id;
    size_t rows = 0;
    std::string sha_before;
    std::string sha_after;
    std::vector<int64_t> row_indices;
    std::vector<uint8_t> backup;
};

float l2norm(const std::vector<float> & v) {
    double sum = 0;
    for (float x : v) sum += double(x) * x;
    return float(std::sqrt(sum));
}

std::vector<float> read_tensor_row_float(FILE * f, const gguf_tensor_info & tensor, int64_t row) {
    if (row < 0 || row >= tensor.rows) throw std::runtime_error("tensor row outside bounds");
    std::vector<uint8_t> raw(tensor.row_bytes);
    if (!read_exact(f, tensor.data_offset + uint64_t(row) * tensor.row_bytes, raw.data(), raw.size())) {
        throw std::runtime_error("cannot read tensor direction row");
    }
    std::vector<float> vals(size_t(tensor.width));
    if (tensor.type == GGML_TYPE_F32) {
        std::memcpy(vals.data(), raw.data(), std::min(raw.size(), vals.size() * sizeof(float)));
    } else {
        const auto * traits = ggml_get_type_traits(tensor.type);
        if (!traits || !traits->to_float) throw std::runtime_error("unsupported direction tensor type");
        traits->to_float(raw.data(), vals.data(), tensor.width);
    }
    for (float x : vals) {
        if (!std::isfinite(x)) throw std::runtime_error("non-finite direction tensor value");
    }
    return vals;
}

void write_tensor_row_float(FILE * f, const gguf_tensor_info & tensor, int64_t row, const std::vector<float> & vals) {
    if (row < 0 || row >= tensor.rows) throw std::runtime_error("tensor row outside bounds");
    if (vals.size() != size_t(tensor.width)) throw std::runtime_error("tensor row width mismatch");
    const auto * traits = ggml_get_type_traits(tensor.type);
    if (tensor.type != GGML_TYPE_F32 && (!traits || !traits->from_float_ref || !traits->to_float)) {
        throw std::runtime_error("unsupported tensor type for row rewrite");
    }
    std::vector<uint8_t> raw(tensor.row_bytes);
    if (tensor.type == GGML_TYPE_F32) std::memcpy(raw.data(), vals.data(), std::min(raw.size(), vals.size() * sizeof(float)));
    else traits->from_float_ref(vals.data(), raw.data(), tensor.width);
    std::vector<float> verify(size_t(tensor.width));
    if (tensor.type == GGML_TYPE_F32) std::memcpy(verify.data(), raw.data(), std::min(raw.size(), verify.size() * sizeof(float)));
    else traits->to_float(raw.data(), verify.data(), tensor.width);
    for (float x : verify) {
        if (!std::isfinite(x)) throw std::runtime_error("non-finite tensor value after row rewrite");
    }
    if (!write_exact(f, tensor.data_offset + uint64_t(row) * tensor.row_bytes, raw.data(), raw.size())) {
        throw std::runtime_error("cannot write tensor row");
    }
}

mutation_result mutate_rows(const std::filesystem::path & path,
                            const gguf_tensor_info & tensor,
                            const std::vector<int64_t> & rows,
                            const std::vector<std::string> & terms,
                            double alpha,
                            const std::string & domain,
                            const std::string & rationale,
                            const std::string & initiator,
                            const std::map<int64_t, std::vector<float>> & directions = {},
                            const std::string & kind = "token_embedding_scale",
                            uint64_t operation_turn = 0) {
    if (rows.empty()) throw std::runtime_error("no rows selected");
    if (tensor.width <= 0 || tensor.rows <= 0 || tensor.row_bytes == 0) throw std::runtime_error("invalid tensor geometry");
    const auto * traits = ggml_get_type_traits(tensor.type);
    const bool f32 = tensor.type == GGML_TYPE_F32;
    if (!f32 && (!traits || !traits->to_float || !traits->from_float_ref)) {
        throw std::runtime_error(std::string("unsupported tensor type for mutation: ") + ggml_type_name(tensor.type));
    }
    FILE * raw = fopen(path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for mutation");
    std::unique_ptr<FILE, file_closer> f(raw);
    std::vector<uint8_t> backup(rows.size() * tensor.row_bytes);
    std::vector<uint8_t> after(rows.size() * tensor.row_bytes);
    std::vector<uint8_t> row_raw(tensor.row_bytes);
    std::vector<float> vals(tensor.width);
    double max_rel = 0;
    double min_cos = 1;
    for (size_t idx = 0; idx < rows.size(); ++idx) {
        const int64_t row = rows[idx];
        if (row < 0 || row >= tensor.rows) throw std::runtime_error("selected row outside tensor bounds");
        const uint64_t offset = tensor.data_offset + uint64_t(row) * tensor.row_bytes;
        if (!read_exact(f.get(), offset, row_raw.data(), row_raw.size())) throw std::runtime_error("cannot read tensor row");
        std::copy(row_raw.begin(), row_raw.end(), backup.begin() + idx * tensor.row_bytes);
        if (f32) std::memcpy(vals.data(), row_raw.data(), std::min(row_raw.size(), vals.size() * sizeof(float)));
        else traits->to_float(row_raw.data(), vals.data(), tensor.width);
        for (float x : vals) {
            if (!std::isfinite(x)) throw std::runtime_error("non-finite tensor value before mutation");
        }
        const float norm = l2norm(vals);
        const auto direction_it = directions.find(row);
        if (direction_it != directions.end() && direction_it->second.size() == vals.size()) {
            const float direction_norm = l2norm(direction_it->second);
            if (direction_norm <= 0 || !std::isfinite(direction_norm)) throw std::runtime_error("invalid adaptation direction");
            for (size_t i = 0; i < vals.size(); ++i) {
                const float target = direction_it->second[i] / direction_norm * norm;
                vals[i] = vals[i] * float(1.0 - alpha) + target * float(alpha);
            }
        } else {
            for (float & x : vals) x *= float(1.0 + alpha);
        }
        std::vector<uint8_t> new_raw(row_raw.size());
        if (f32) std::memcpy(new_raw.data(), vals.data(), std::min(new_raw.size(), vals.size() * sizeof(float)));
        else traits->from_float_ref(vals.data(), new_raw.data(), tensor.width);
        std::vector<float> rt(tensor.width);
        if (f32) std::memcpy(rt.data(), new_raw.data(), std::min(new_raw.size(), rt.size() * sizeof(float)));
        else traits->to_float(new_raw.data(), rt.data(), tensor.width);
        for (float x : rt) {
            if (!std::isfinite(x)) throw std::runtime_error("non-finite tensor value after mutation");
        }
        double num = 0, den = 0, dot = 0, rtden = 0;
        for (size_t i = 0; i < vals.size(); ++i) {
            const double e = double(rt[i]) - vals[i];
            num += e * e;
            den += double(vals[i]) * vals[i];
            dot += double(rt[i]) * vals[i];
            rtden += double(rt[i]) * rt[i];
        }
        const double rel = den > 0 ? std::sqrt(num / den) : 0;
        const double cos = den > 0 && rtden > 0 ? dot / std::sqrt(den * rtden) : 1.0;
        max_rel = std::max(max_rel, rel);
        min_cos = std::min(min_cos, cos);
        if (rel > 0.20) throw std::runtime_error("mutation requantization error too high");
        std::copy(new_raw.begin(), new_raw.end(), after.begin() + idx * tensor.row_bytes);
        (void) norm;
    }
    const std::string sha_before = hash_sha256_hex(backup.data(), backup.size());
    const std::string sha_after = hash_sha256_hex(after.data(), after.size());
    const uint64_t now = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
    mutation_result result;
    result.mutation_id = "vstrx-" + hash_sha256_hex(&now, sizeof(now)).substr(0, 16);
    result.rows = rows.size();
    result.sha_before = sha_before;
    result.sha_after = sha_after;
    result.row_indices = rows;
    result.backup = backup;
    try {
        for (size_t idx = 0; idx < rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(rows[idx]) * tensor.row_bytes;
            if (!write_exact(f.get(), offset, after.data() + idx * tensor.row_bytes, tensor.row_bytes)) {
                throw std::runtime_error("cannot write mutated tensor row");
            }
        }
        if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush tensor mutation");
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        std::vector<uint8_t> verify(tensor.row_bytes);
        for (size_t idx = 0; idx < rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(rows[idx]) * tensor.row_bytes;
            if (!read_exact(f.get(), offset, verify.data(), verify.size()) ||
                !std::equal(verify.begin(), verify.end(), after.begin() + idx * tensor.row_bytes)) {
                throw std::runtime_error("mutation write verification failed");
            }
        }
        json record = json::object();
        record["format"] = "vstrx.mutation.v0";
        record["id"] = result.mutation_id;
        record["kind"] = kind;
        record["tensor"] = tensor.name;
        record["rows"] = rows;
        record["row_width"] = int64_t(tensor.row_bytes);
        record["terms"] = terms;
        record["alpha"] = alpha;
        record["domain"] = domain;
        record["rationale"] = rationale;
        record["initiator"] = initiator;
        if (operation_turn != 0) record["operation_turn"] = operation_turn;
        record["sha_before"] = sha_before;
        record["sha_after"] = sha_after;
        record["numeric"] = json::object();
        record["numeric"]["max_relative_l2"] = max_rel;
        record["numeric"]["min_cosine"] = min_cos;
        record["backup_b64"] = base64::encode(std::string(reinterpret_cast<const char *>(backup.data()), backup.size()));
        const std::string dumped = record.dump();
        append_record(path, "vstrx-mutation", std::vector<uint8_t>(dumped.begin(), dumped.end()));
        return result;
    } catch (...) {
        for (size_t idx = 0; idx < rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(rows[idx]) * tensor.row_bytes;
            write_exact(f.get(), offset, backup.data() + idx * tensor.row_bytes, tensor.row_bytes);
        }
        fflush(f.get());
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        throw;
    }
}

std::string adapt_ffn_neurons(const std::filesystem::path & path,
                              const gguf_tensor_info & token_tensor,
                              const std::vector<std::string> & tokenizer_tokens,
                              const std::vector<std::string> & terms,
                              const std::string & domain,
                              double alpha,
                              int64_t layer,
                              const std::vector<int64_t> & direction_token_rows = {},
                              uint64_t operation_turn = 0) {
    try {
        const std::string tensor_name = "blk." + std::to_string(layer) + ".ffn_gate.weight";
        const auto ffn_tensor = find_tensor(path, tensor_name);
        if (ffn_tensor.width != token_tensor.width) return "";
        std::unique_ptr<FILE, file_closer> f(fopen(path.string().c_str(), "rb"));
        if (!f) return "";
        std::vector<int64_t> rows;
        std::set<int64_t> used;
        std::map<int64_t, std::vector<float>> directions;
        struct direction_source {
            std::string key;
            int64_t token_row = -1;
        };
        std::vector<direction_source> sources;
        if (!direction_token_rows.empty()) {
            for (int64_t row : direction_token_rows) {
                sources.push_back({"subword:" + std::to_string(row), row});
            }
        } else {
            for (const std::string & term : terms) {
                const auto token_row = token_row_for_term(tokenizer_tokens, term);
                if (token_row) sources.push_back({term, *token_row});
            }
        }
        for (const auto & source : sources) {
            int64_t neuron = int64_t(stable_hash(source.key + ":" + domain + ":" + tensor_name) % uint64_t(ffn_tensor.rows));
            bool inserted = false;
            for (int shift = 0; shift < 16; ++shift) {
                if (used.insert(neuron).second) {
                    inserted = true;
                    break;
                }
                neuron = (neuron + 1) % ffn_tensor.rows;
            }
            if (!inserted) continue;
            rows.push_back(neuron);
            directions[neuron] = read_tensor_row_float(f.get(), token_tensor, source.token_row);
            if (rows.size() >= 4) break;
        }
        if (rows.empty()) return "";
        std::sort(rows.begin(), rows.end());
        const auto result = mutate_rows(path, ffn_tensor, rows, terms, std::max(0.001, alpha * 0.5),
            domain + "-ffn", "semantic feed-forward neuron steering", "vstrx-vm", directions, "ffn_neuron_direction", operation_turn);
        return result.mutation_id;
    } catch (...) {
        return "";
    }
}

float measure_tensor_row_norm(FILE * f, const gguf_tensor_info & tensor, int64_t rows) {
    if (rows <= 0) return 0;
    const int64_t samples = std::min<int64_t>(8, rows);
    double total = 0;
    for (int64_t sample = 0; sample < samples; ++sample) {
        const int64_t row = sample * rows / samples;
        total += l2norm(read_tensor_row_float(f, tensor, row));
    }
    return float(total / double(samples));
}

uint64_t wire_grown_neurons_impl(vstrx_runtime & runtime, uint64_t growth, const std::vector<std::string> & trigger_terms, double output_fraction, const json & neutral_baseline) {
    if (growth == 0 || trigger_terms.empty()) return 0;
    const auto tokenizer_tokens = load_tokens(runtime.model_path);
    auto token_rows = select_token_rows(tokenizer_tokens, trigger_terms, 1, 4);
    if (token_rows.empty()) token_rows = select_subword_rows(tokenizer_tokens, trigger_terms, 4);
    if (token_rows.empty()) return 0;

    const auto token_tensor = find_tensor(runtime.model_path, "token_embd.weight");
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for neuron wiring");
    std::unique_ptr<FILE, file_closer> f(raw);

    std::vector<float> centroid(size_t(token_tensor.width), 0.0f);
    const int64_t centroid_samples = std::min<int64_t>(256, token_tensor.rows);
    for (int64_t sample = 0; sample < centroid_samples; ++sample) {
        const int64_t row = sample * token_tensor.rows / centroid_samples;
        const auto values = read_tensor_row_float(f.get(), token_tensor, row);
        for (size_t i = 0; i < centroid.size(); ++i) centroid[i] += values[i] / float(centroid_samples);
    }
    const float centroid_norm = l2norm(centroid);
    if (centroid_norm <= 0 || !std::isfinite(centroid_norm)) throw std::runtime_error("invalid tokenizer centroid for neuron wiring");
    for (float & x : centroid) x /= centroid_norm;

    std::vector<std::vector<float>> input_directions;
    std::vector<std::vector<float>> output_directions;
    for (const int64_t row : token_rows) {
        auto direction = read_tensor_row_float(f.get(), token_tensor, row);
        auto output_direction = direction;
        const float output_norm = l2norm(output_direction);
        if (output_norm <= 0 || !std::isfinite(output_norm)) throw std::runtime_error("invalid neuron wiring output direction");
        for (float & x : output_direction) x /= output_norm;
        output_directions.push_back(std::move(output_direction));
        double projection = 0;
        for (size_t i = 0; i < direction.size(); ++i) projection += double(direction[i]) * centroid[i];
        for (size_t i = 0; i < direction.size(); ++i) direction[i] -= centroid[i] * float(projection);
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) throw std::runtime_error("invalid neuron wiring input direction");
        for (float & x : direction) x /= norm;
        input_directions.push_back(std::move(direction));
    }

    uint64_t wired_neurons = 0;
    const double input_blend = 0.9;
    if (output_fraction <= 0 || !std::isfinite(output_fraction)) throw std::runtime_error("invalid initial grown-neuron output fraction");
    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
        const auto gate = find_tensor(runtime.model_path, prefix + "gate.weight");
        const auto up = find_tensor(runtime.model_path, prefix + "up.weight");
        const auto down = find_tensor(runtime.model_path, prefix + "down.weight");
        if (gate.width != token_tensor.width || up.width != token_tensor.width || down.rows != token_tensor.width) {
            throw std::runtime_error("feed-forward neuron wiring geometry mismatch");
        }
        if (gate.rows != up.rows || down.width != gate.rows || gate.rows < int64_t(growth)) {
            throw std::runtime_error("feed-forward neuron wiring shape mismatch");
        }
        const int64_t first_new = gate.rows - int64_t(growth);
        const std::array<float, 2> target_norms = {
            measure_tensor_row_norm(f.get(), gate, first_new),
            measure_tensor_row_norm(f.get(), up, first_new),
        };
        for (int64_t col = 0; col < int64_t(growth); ++col) {
            const auto & semantic_direction = input_directions[size_t(col) % input_directions.size()];
            for (size_t projection_index = 0; projection_index < 2; ++projection_index) {
                const auto * projection = projection_index == 0 ? &gate : &up;
                const auto & direction = projection_index == 0 ? semantic_direction : centroid;
                auto vals = read_tensor_row_float(f.get(), *projection, first_new + col);
                const float target_norm = target_norms[projection_index];
                if (target_norm <= 0 || !std::isfinite(target_norm)) continue;
                for (size_t i = 0; i < vals.size(); ++i) {
                    vals[i] = vals[i] * float(1.0 - input_blend) + direction[i] * target_norm * float(input_blend);
                }
                write_tensor_row_float(f.get(), *projection, first_new + col, vals);
            }
            ++wired_neurons;
        }

        const int64_t old_width = down.width - int64_t(growth);
        const int64_t block = ggml_blck_size(down.type);
        if (old_width <= 0 || block <= 0 || growth % uint64_t(block) != 0) {
            throw std::runtime_error("feed-forward output wiring is not block aligned");
        }
        double existing_square = 0;
        uint64_t existing_count = 0;
        const int64_t sample_rows = std::min<int64_t>(8, down.rows);
        for (int64_t sample_index = 0; sample_index < sample_rows; ++sample_index) {
            const int64_t sample_row = sample_index * down.rows / sample_rows;
            const auto sample = read_tensor_row_float(f.get(), down, sample_row);
            for (int64_t i = 0; i < old_width; ++i) {
                existing_square += double(sample[size_t(i)]) * sample[size_t(i)];
                ++existing_count;
            }
        }
        const double existing_rms = std::sqrt(existing_square / double(existing_count));
        if (existing_rms <= 0 || !std::isfinite(existing_rms)) throw std::runtime_error("cannot measure feed-forward output scale");
        std::vector<double> direction_scales;
        for (const auto & direction : output_directions) {
            double square = 0;
            for (float x : direction) square += double(x) * x;
            const double rms = std::sqrt(square / double(direction.size()));
            if (rms <= 0 || !std::isfinite(rms)) throw std::runtime_error("invalid neuron wiring output direction");
            direction_scales.push_back(existing_rms * output_fraction / rms);
        }

        const auto * traits = ggml_get_type_traits(down.type);
        if (down.type != GGML_TYPE_F32 && (!traits || !traits->from_float_ref || !traits->to_float)) {
            throw std::runtime_error("unsupported tensor type for output neuron wiring");
        }
        const size_t old_row_bytes = ggml_row_size(down.type, old_width);
        const size_t tail_bytes = ggml_row_size(down.type, int64_t(growth));
        std::vector<float> tail(static_cast<size_t>(growth));
        std::vector<uint8_t> raw_tail(tail_bytes);
        for (int64_t row = 0; row < down.rows; ++row) {
            for (int64_t col = 0; col < int64_t(growth); ++col) {
                const size_t direction_index = size_t(col) % output_directions.size();
                tail[size_t(col)] = float(output_directions[direction_index][size_t(row)] * direction_scales[direction_index]);
            }
            if (down.type == GGML_TYPE_F32) {
                std::memcpy(raw_tail.data(), tail.data(), std::min(raw_tail.size(), tail.size() * sizeof(float)));
            } else {
                traits->from_float_ref(tail.data(), raw_tail.data(), int64_t(growth));
            }
            std::vector<float> verify(static_cast<size_t>(growth));
            if (down.type == GGML_TYPE_F32) std::memcpy(verify.data(), raw_tail.data(), std::min(raw_tail.size(), verify.size() * sizeof(float)));
            else traits->to_float(raw_tail.data(), verify.data(), int64_t(growth));
            for (float x : verify) {
                if (!std::isfinite(x)) throw std::runtime_error("non-finite output synapse after neuron wiring");
            }
            const uint64_t offset = down.data_offset + uint64_t(row) * down.row_bytes + old_row_bytes;
            if (!write_exact(f.get(), offset, raw_tail.data(), raw_tail.size())) {
                throw std::runtime_error("cannot write output synapses for grown neurons");
            }
        }
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush neuron wiring");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif

    runtime.structure_output_fraction = output_fraction;
    runtime.structure_consolidations = 0;
    json record = json::object();
    record["format"] = "vstrx.neuron-wiring.v0";
    record["turn"] = runtime.plastic_turn;
    record["growth_per_layer"] = growth;
    record["layers"] = layout.layers;
    record["neurons"] = wired_neurons;
    record["token_rows"] = token_rows;
    record["trigger_terms"] = trigger_terms;
    record["neutral_baseline"] = neutral_baseline;
    record["input_blend"] = input_blend;
    record["input_scaling"] = "mean norm of existing projection rows";
    record["direction_centering"] = "tokenizer-centroid projection removed from gate directions before normalization; up projections use the centroid as a common-mode carrier; output directions preserve token embedding orientation";
    record["output_fraction"] = output_fraction;
    record["output_scaling"] = "conservative fraction of existing feed-forward down-projection RMS";
    const std::string dumped = record.dump();
    append_record(runtime.model_path, "vstrx-wiring", std::vector<uint8_t>(dumped.begin(), dumped.end()));
    return wired_neurons;
}

uint64_t wire_grown_neurons(vstrx_runtime & runtime, uint64_t growth, const std::vector<std::string> & trigger_terms, double output_fraction, const json & neutral_baseline) {
    try {
        return wire_grown_neurons_impl(runtime, growth, trigger_terms, output_fraction, neutral_baseline);
    } catch (...) {
        try {
            const gguf_layout layout = scan_gguf_layout(runtime.model_path);
            FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
            if (raw) {
                std::unique_ptr<FILE, file_closer> f(raw);
                for (uint64_t layer = 0; layer < layout.layers; ++layer) {
                    const auto down = find_tensor(runtime.model_path, "blk." + std::to_string(layer) + ".ffn_down.weight");
                    const int64_t old_width = down.width - int64_t(growth);
                    if (old_width <= 0) continue;
                    const size_t old_row_bytes = ggml_row_size(down.type, old_width);
                    const size_t tail_bytes = ggml_row_size(down.type, int64_t(growth));
                    const std::vector<uint8_t> zeros(tail_bytes);
                    for (int64_t row = 0; row < down.rows; ++row) {
                        write_exact(f.get(), down.data_offset + uint64_t(row) * down.row_bytes + old_row_bytes, zeros.data(), zeros.size());
                    }
                }
                fflush(f.get());
#if defined(_WIN32)
                _commit(_fileno(f.get()));
#else
                fsync(fileno(f.get()));
#endif
            }
        } catch (...) {
        }
        throw;
    }
}

void write_zero_row(FILE * f, const gguf_tensor_info & tensor, int64_t row) {
    const auto * traits = ggml_get_type_traits(tensor.type);
    if (tensor.type != GGML_TYPE_F32 && (!traits || !traits->from_float_ref)) {
        throw std::runtime_error("unsupported tensor type for row zeroing");
    }
    std::vector<float> zeros(static_cast<size_t>(tensor.width), 0.0f);
    std::vector<uint8_t> raw(ggml_row_size(tensor.type, tensor.width));
    if (tensor.type == GGML_TYPE_F32) {
        std::memcpy(raw.data(), zeros.data(), std::min(raw.size(), zeros.size() * sizeof(float)));
    } else {
        traits->from_float_ref(zeros.data(), raw.data(), tensor.width);
    }
    const uint64_t offset = tensor.data_offset + uint64_t(row) * tensor.row_bytes;
    if (!write_exact(f, offset, raw.data(), raw.size())) throw std::runtime_error("cannot write zeroed neuron row");
}

// privacy redaction for user-directed forgetting: the append-only ledger
// structurally preserves history, but the plaintext bytes of forgotten content
// are overwritten in place. only alphabetic terms of length >= 4 are redactable;
// short or numeric terms are too collision-prone inside quantized tensor data.
bool redactable_term(const std::string & term) {
    if (term.size() < 4) return false;
    for (const char ch : term) {
        if (!std::isalpha(static_cast<unsigned char>(ch))) return false;
    }
    return true;
}

uint64_t redact_terms_in_file(const std::filesystem::path & path, const std::vector<std::string> & terms) {
    std::vector<std::string> needles;
    for (const auto & t : terms) {
        if (!redactable_term(t)) continue;
        std::string low = t;
        for (char & ch : low) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (std::find(needles.begin(), needles.end(), low) == needles.end()) needles.push_back(low);
    }
    if (needles.empty()) return 0;
    // scan only the appended-record region: tokenizer vocabulary and tensor
    // data legitimately contain the same words and must never be touched
    uint64_t region_start = 0;
    try {
        region_start = scan_gguf_layout(path).base_end;
    } catch (...) {
        return 0;
    }
    FILE * raw = fopen(path.string().c_str(), "r+b");
    if (!raw) return 0;
    std::unique_ptr<FILE, file_closer> f(raw);
    fseek(f.get(), 0, SEEK_END);
    const uint64_t size = uint64_t(ftell(f.get()));
    if (region_start >= size) return 0;
    size_t longest = 0;
    for (const auto & n : needles) longest = std::max(longest, n.size());
    const uint64_t chunk = 8 * 1024 * 1024;
    std::vector<char> buf(chunk + longest + 1);
    uint64_t redacted = 0;
    uint64_t pos = region_start;
    while (pos < size) {
        const uint64_t start = pos == region_start ? region_start : pos - longest;
        const uint64_t want = std::min<uint64_t>(chunk + longest, size - start);
        if (fseek(f.get(), int64_t(start), SEEK_SET) != 0) break;
        const size_t got = fread(buf.data(), 1, size_t(want), f.get());
        if (got == 0) break;
        std::string low;
        low.resize(got);
        for (size_t i = 0; i < got; ++i) low[i] = char(std::tolower(static_cast<unsigned char>(buf[i])));
        std::vector<std::pair<uint64_t, size_t>> hits;
        for (const auto & n : needles) {
            size_t at = 0;
            while ((at = low.find(n, at)) != std::string::npos) {
                hits.push_back({start + at, n.size()});
                at += n.size();
            }
        }
        std::sort(hits.begin(), hits.end());
        uint64_t covered_until = 0;
        for (const auto & hit : hits) {
            if (hit.first < covered_until) continue;
            covered_until = hit.first + hit.second;
            std::vector<char> blank(hit.second, ' ');
            if (fseek(f.get(), int64_t(hit.first), SEEK_SET) == 0 &&
                fwrite(blank.data(), 1, blank.size(), f.get()) == blank.size()) ++redacted;
        }
        pos = start + got;
    }
    fflush(f.get());
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
    return redacted;
}

void zero_ffn_rows(vstrx_runtime & runtime, uint64_t row_start, uint64_t count) {
    if (count == 0) return;
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for memory slot zeroing");
    std::unique_ptr<FILE, file_closer> f(raw);
    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
        for (const char * proj : {"gate.weight", "up.weight"}) {
            const auto tensor = find_tensor(runtime.model_path, prefix + proj);
            if (int64_t(row_start + count) > tensor.rows) throw std::runtime_error("memory slot range exceeds feed-forward rows");
            for (uint64_t row = row_start; row < row_start + count; ++row) {
                write_zero_row(f.get(), tensor, int64_t(row));
            }
        }
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush memory slot zeroing");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
}

uint64_t wire_memory_slots(vstrx_runtime & runtime, uint64_t slot_start, uint64_t slot_count,
                           const std::vector<std::string> & key_terms, const std::vector<std::string> & value_terms,
                           double output_fraction, const std::vector<std::vector<float>> & calibrated_keys = {},
                           const std::vector<std::vector<float>> & probed_value_vectors = {},
                           const std::vector<std::vector<float>> & topic_keys = {}) {
    if (slot_count == 0 || key_terms.empty() || value_terms.empty()) return 0;
    const auto tokenizer_tokens = load_tokens(runtime.model_path);
    auto key_rows = select_token_rows(tokenizer_tokens, key_terms, 1, 24);
    if (key_rows.empty()) key_rows = select_subword_rows(tokenizer_tokens, key_terms, 24);
    auto value_rows = select_token_rows(tokenizer_tokens, value_terms, 1, 8);
    if (value_rows.empty()) value_rows = select_subword_rows(tokenizer_tokens, value_terms, 8);
    if (key_rows.empty() || value_rows.empty()) return 0;

    const auto token_tensor = find_tensor(runtime.model_path, "token_embd.weight");
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for memory wiring");
    std::unique_ptr<FILE, file_closer> f(raw);

    std::vector<float> centroid(size_t(token_tensor.width), 0.0f);
    const int64_t centroid_samples = std::min<int64_t>(256, token_tensor.rows);
    for (int64_t sample = 0; sample < centroid_samples; ++sample) {
        const int64_t row = sample * token_tensor.rows / centroid_samples;
        const auto values = read_tensor_row_float(f.get(), token_tensor, row);
        for (size_t i = 0; i < centroid.size(); ++i) centroid[i] += values[i] / float(centroid_samples);
    }
    const float centroid_norm = l2norm(centroid);
    if (centroid_norm <= 0 || !std::isfinite(centroid_norm)) throw std::runtime_error("invalid tokenizer centroid for memory wiring");
    for (float & x : centroid) x /= centroid_norm;

    std::vector<std::vector<float>> input_directions;
    for (const int64_t row : key_rows) {
        auto direction = read_tensor_row_float(f.get(), token_tensor, row);
        double projection = 0;
        for (size_t i = 0; i < direction.size(); ++i) projection += double(direction[i]) * centroid[i];
        for (size_t i = 0; i < direction.size(); ++i) direction[i] -= centroid[i] * float(projection);
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) continue;
        for (float & x : direction) x /= norm;
        input_directions.push_back(std::move(direction));
    }
    std::vector<float> outnorm;
    if (!calibrated_keys.empty()) {
        const auto norm_tensor = find_tensor(runtime.model_path, "output_norm.weight");
        if (norm_tensor.width == token_tensor.width && norm_tensor.width > 0) {
            outnorm = read_tensor_row_float(f.get(), norm_tensor, 0);
        }
    }
    if (!calibrated_keys.empty()) input_directions.clear();
    for (auto direction : calibrated_keys) {
        if (direction.size() != size_t(token_tensor.width)) continue;
        if (outnorm.size() == direction.size()) {
            for (size_t i = 0; i < direction.size(); ++i) {
                const float g = outnorm[i];
                direction[i] /= (std::fabs(g) > 1e-4f ? g : 1.0f);
            }
        }
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) continue;
        for (float & x : direction) x /= norm;
        input_directions.insert(input_directions.begin(), std::move(direction));
    }
    std::vector<std::vector<float>> output_directions;
    for (const int64_t row : value_rows) {
        auto direction = read_tensor_row_float(f.get(), token_tensor, row);
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) continue;
        for (float & x : direction) x /= norm;
        output_directions.push_back(std::move(direction));
    }
    for (auto direction : probed_value_vectors) {
        if (direction.size() != size_t(token_tensor.width)) continue;
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) continue;
        for (float & x : direction) x /= norm;
        output_directions.insert(output_directions.begin(), std::move(direction));
    }
    if (input_directions.empty() || output_directions.empty()) return 0;

    uint64_t wired = 0;
    uint64_t memory_first_layer = layout.layers > 5 ? layout.layers - 5 : 0, memory_last_layer = layout.layers;
    if (const char * env_layers = getenv("VSTRX_MEMORY_LAYERS")) {
        unsigned a = 0, b = 0;
        if (sscanf(env_layers, "%u-%u", &a, &b) == 2 && b > a) {
            memory_first_layer = a;
            memory_last_layer = std::min<uint64_t>(layout.layers, b);
        }
    }
    std::vector<std::vector<float>> up_directions_shared;
    for (auto direction : topic_keys) {
        if (direction.size() != size_t(token_tensor.width)) continue;
        if (outnorm.size() == direction.size()) {
            for (size_t i = 0; i < direction.size(); ++i) {
                const float g = outnorm[i];
                direction[i] /= (std::fabs(g) > 1e-4f ? g : 1.0f);
            }
        }
        const float norm = l2norm(direction);
        if (norm <= 0 || !std::isfinite(norm)) continue;
        for (float & x : direction) x /= norm;
        up_directions_shared.push_back(std::move(direction));
    }
    // re-orthogonalize after gamma correction: orthogonalization done pre-gamma at write time is broken by the elementwise division
    if (!input_directions.empty()) {
        const auto & udir = input_directions.front();
        for (auto & tdir : up_directions_shared) {
            if (tdir.size() != udir.size()) continue;
            double proj = 0, unorm = 0;
            for (size_t i = 0; i < tdir.size(); ++i) { proj += double(tdir[i]) * udir[i]; unorm += double(udir[i]) * udir[i]; }
            if (unorm > 1e-9) for (size_t i = 0; i < tdir.size(); ++i) tdir[i] -= float(proj / unorm) * udir[i];
            const float norm = l2norm(tdir);
            if (norm > 1e-9f && std::isfinite(norm)) for (float & x : tdir) x /= norm;
        }
    }
    // homeostatic negative feedback: blend a fraction of the value direction into the up row
    // so activation drops once the content is already present in the hidden state, which
    // breaks the self-reinforcing repetition loop of constant-pressure injection
    double homeostasis = 0.5;
    if (const char * env_h = getenv("VSTRX_MEMORY_HOMEOSTASIS")) {
        try { homeostasis = std::stod(env_h); } catch (...) {}
        if (homeostasis < 0) homeostasis = 0;
    }
    // cross-fact orthogonalization must happen post-gamma: write-time orthogonalization uses
    // pre-gamma vectors and the elementwise gamma division breaks it. Correct the stored
    // pre-gamma topic vectors of prior facts with the same transform and subtract their projections.
    if (!outnorm.empty() && !runtime.memory_fact_topic_vectors.empty()) {
        for (auto & tdir : up_directions_shared) {
            for (const auto & existing_raw : runtime.memory_fact_topic_vectors) {
                if (existing_raw.size() != tdir.size()) continue;
                std::vector<float> existing = existing_raw;
                double enorm = 0;
                for (size_t i = 0; i < existing.size(); ++i) {
                    const float g = outnorm[i];
                    existing[i] /= (std::fabs(g) > 1e-4f ? g : 1.0f);
                    enorm += double(existing[i]) * existing[i];
                }
                enorm = std::sqrt(enorm);
                if (enorm <= 1e-9 || !std::isfinite(enorm)) continue;
                double proj = 0;
                for (size_t i = 0; i < tdir.size(); ++i) proj += double(tdir[i]) * (existing[i] / enorm);
                for (size_t i = 0; i < tdir.size(); ++i) tdir[i] -= float(proj) * float(existing[i] / enorm);
                const float norm = l2norm(tdir);
                if (norm > 1e-9f && std::isfinite(norm)) for (float & x : tdir) x /= norm;
            }
        }
    }
    if (homeostasis > 0 && !output_directions.empty() && !up_directions_shared.empty()) {
        // feedback uses the value token's own embedding direction (index 1+: the probed
        // sentence direction leads at index 0) because what actually enters the hidden
        // state after generation is the generated token's embedding, not the probe frame
        const auto & vdir_raw = output_directions.size() > 1 ? output_directions[1] : output_directions.front();
        if (vdir_raw.size() == size_t(token_tensor.width)) {
            std::vector<float> vdir = vdir_raw;
            if (outnorm.size() == vdir.size()) {
                for (size_t i = 0; i < vdir.size(); ++i) {
                    const float g = outnorm[i];
                    vdir[i] /= (std::fabs(g) > 1e-4f ? g : 1.0f);
                }
            }
            const float vnorm = l2norm(vdir);
            if (vnorm > 1e-9f && std::isfinite(vnorm)) {
                for (float & x : vdir) x /= vnorm;
                for (auto & tdir : up_directions_shared) {
                    if (tdir.size() != vdir.size()) continue;
                    for (size_t i = 0; i < tdir.size(); ++i) tdir[i] -= float(homeostasis) * vdir[i];
                    const float norm = l2norm(tdir);
                    if (norm > 1e-9f && std::isfinite(norm)) for (float & x : tdir) x /= norm;
                }
            }
        }
    }

    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
        const auto gate = find_tensor(runtime.model_path, prefix + "gate.weight");
        const auto up = find_tensor(runtime.model_path, prefix + "up.weight");
        const auto down = find_tensor(runtime.model_path, prefix + "down.weight");
        if (gate.width != token_tensor.width || up.width != token_tensor.width || down.rows != token_tensor.width) {
            throw std::runtime_error("memory wiring geometry mismatch");
        }
        if (gate.rows != up.rows || down.width != gate.rows || int64_t(slot_start + slot_count) > gate.rows) {
            throw std::runtime_error("memory slot range exceeds feed-forward shape");
        }
        // input side: keys only in the configured layer range, values in every layer
        const bool wire_keys_here = layer >= memory_first_layer && layer < memory_last_layer;
        const std::array<float, 2> target_norms = {
            measure_tensor_row_norm(f.get(), gate, 8),
            measure_tensor_row_norm(f.get(), up, 8),
        };
        const std::vector<std::vector<float>> & up_directions = up_directions_shared;
        for (uint64_t col = 0; wire_keys_here && col < slot_count; ++col) {
            const auto & semantic_direction = input_directions[size_t(col) % input_directions.size()];
            const auto & up_direction = up_directions.empty() ? semantic_direction : up_directions[size_t(col) % up_directions.size()];
            for (size_t projection_index = 0; projection_index < 2; ++projection_index) {
                const auto * projection = projection_index == 0 ? &gate : &up;
                // selectivity structure: the topic direction belongs in the silu branch (gate)
                // so off-topic contexts squash toward zero activation; the user direction in the
                // linear branch (up) scales the response with how user-referential the context is.
                // env override restores the inverted layout for ablation.
                const bool swap_gate = getenv("VSTRX_MEMORY_NO_SWAP") == nullptr;
                const auto & row_direction = (projection_index == 0) == swap_gate ? up_direction : semantic_direction;
                std::vector<float> vals(static_cast<size_t>(projection->width), 0.0f);
                const float target_norm = target_norms[projection_index];
                if (target_norm <= 0 || !std::isfinite(target_norm)) continue;
                for (size_t i = 0; i < vals.size(); ++i) vals[i] = row_direction[i] * target_norm;
                write_tensor_row_float(f.get(), *projection, int64_t(slot_start + col), vals);
            }
            ++wired;
        }

        // output side: rewrite down rows with value direction at slot columns
        const auto * traits = ggml_get_type_traits(down.type);
        if (down.type != GGML_TYPE_F32 && (!traits || !traits->from_float_ref || !traits->to_float)) {
            throw std::runtime_error("unsupported tensor type for memory output wiring");
        }
        double existing_square = 0;
        uint64_t existing_count = 0;
        const int64_t memory_end = int64_t(runtime.memory_block_start + runtime.memory_slots_total);
        const int64_t base_width = runtime.memory_block_start > 0 ? int64_t(runtime.memory_block_start) : down.width;
        const int64_t sample_rows = std::min<int64_t>(8, down.rows);
        std::vector<std::vector<float>> sample_cache;
        for (int64_t sample_index = 0; sample_index < sample_rows; ++sample_index) {
            const int64_t sample_row = sample_index * down.rows / sample_rows;
            const auto sample = read_tensor_row_float(f.get(), down, sample_row);
            for (int64_t i = 0; i < base_width; ++i) {
                existing_square += double(sample[size_t(i)]) * sample[size_t(i)];
                ++existing_count;
            }
        }
        (void)memory_end;
        const double existing_rms = std::sqrt(existing_square / double(existing_count));
        if (existing_rms <= 0 || !std::isfinite(existing_rms)) throw std::runtime_error("cannot measure memory output scale");
        std::vector<double> direction_scales;
        for (const auto & direction : output_directions) {
            double square = 0;
            for (float x : direction) square += double(x) * x;
            const double rms = std::sqrt(square / double(direction.size()));
            if (rms <= 0 || !std::isfinite(rms)) throw std::runtime_error("invalid memory output direction");
            direction_scales.push_back(existing_rms * output_fraction / rms);
        }

        // slots only activate where keys are wired (other layers have zero gate/up rows);
        // rewriting down columns elsewhere is wasted I/O that dominates write latency
        if (wire_keys_here) for (int64_t row = 0; row < down.rows; ++row) {
            auto vals = read_tensor_row_float(f.get(), down, row);
            for (uint64_t col = 0; col < slot_count; ++col) {
                const size_t direction_index = size_t(col) % output_directions.size();
                vals[size_t(slot_start + col)] = float(output_directions[direction_index][size_t(row)] * direction_scales[direction_index]);
            }
            write_tensor_row_float(f.get(), down, row, vals);
        }
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush memory wiring");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
    return wired;
}


uint64_t reinforce_memory_slots(vstrx_runtime & runtime, uint64_t slot_start, uint64_t slot_count, double factor) {
    const auto token_tensor = find_tensor(runtime.model_path, "token_embd.weight");
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) return 0;
    std::unique_ptr<FILE, file_closer> f(raw);
    uint64_t scaled = 0;
    const uint64_t first_layer = layout.layers > 5 ? layout.layers - 5 : 0;
    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        const std::string prefix = "blk." + std::to_string(layer) + ".ffn_";
        const auto down = find_tensor(runtime.model_path, prefix + "down.weight");
        if (down.rows != token_tensor.width || int64_t(slot_start + slot_count) > down.width) continue;
        for (int64_t row = 0; row < down.rows; ++row) {
            auto vals = read_tensor_row_float(f.get(), down, row);
            bool touched = false;
            for (uint64_t col = 0; col < slot_count; ++col) {
                const size_t idx = size_t(slot_start + col);
                if (idx < vals.size() && vals[idx] != 0.0f) { vals[idx] *= float(factor); touched = true; }
            }
            if (touched) write_tensor_row_float(f.get(), down, row, vals);
        }
        ++scaled;
    }
    (void)first_layer;
    return scaled;
}




std::vector<std::string> split_fact_key(const std::string & key) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= key.size()) {
        const size_t pipe = key.find('|', start);
        const std::string part = key.substr(start, pipe == std::string::npos ? std::string::npos : pipe - start);
        if (!part.empty()) parts.push_back(part);
        if (pipe == std::string::npos) break;
        start = pipe + 1;
    }
    return parts;
}

std::string memory_fact_key(const std::vector<std::string> & terms) {
    static const std::vector<std::string> generic = {"favorite", "favourite", "preferred", "preference", "love", "like", "likes", "thing", "things", "really", "much", "very", "named", "have", "has", "been", "being"};
    std::vector<std::string> sorted;
    for (const auto & term : terms) {
        bool is_generic = false;
        for (const auto & g : generic) if (term == g) { is_generic = true; break; }
        if (!is_generic) sorted.push_back(term);
    }
    if (sorted.empty()) sorted = terms;
    std::sort(sorted.begin(), sorted.end());
    std::string out;
    for (const auto & term : sorted) {
        if (!out.empty()) out += "|";
        out += term;
    }
    return out;
}

std::vector<float> probe_embedding_direction(
        const std::function<json(const json &)> & probe_model,
        const std::vector<std::string> & positive_prompts,
        const std::vector<std::string> & negative_prompts,
        double gain = 1.0) {
    auto embed = [&](const std::string & text) -> std::vector<float> {
        json body = json::object();
        body["mode"] = "embeddings";
        body["fresh_model"] = false;
        body["messages"] = json::array({{{"role", "user"}, {"content", text}}});
        try {
            const json resp = probe_model(body);
            if (!resp.contains("embeddings") || !resp.at("embeddings").is_array()) return {};
            std::vector<float> out;
            for (const auto & v : resp.at("embeddings")) out.push_back(v.get<float>());
            return out;
        } catch (...) {
            return {};
        }
    };
    std::vector<float> center;
    uint64_t count = 0;
    for (const auto & text : positive_prompts) {
        const auto emb = embed(text);
        if (emb.empty()) continue;
        if (center.empty()) center.assign(emb.size(), 0.0f);
        if (emb.size() != center.size()) continue;
        for (size_t i = 0; i < emb.size(); ++i) center[i] += emb[i];
        ++count;
    }
    uint64_t neg = 0;
    double subtract_gain = 1.0;
    if (const char * env_gain = getenv("VSTRX_MEMORY_SUBTRACT_GAIN")) {
        try { subtract_gain = std::max(0.5, std::stod(env_gain)); } catch (...) {}
    } else {
        subtract_gain = 1.0;
    }
    for (const auto & text : negative_prompts) {
        const auto emb = embed(text);
        if (emb.empty() || emb.size() != center.size()) continue;
        for (size_t i = 0; i < emb.size(); ++i) center[i] -= float(subtract_gain) * emb[i];
        ++neg;
    }
    if (count == 0 || neg == 0 || center.empty()) return {};
    return center;
}

static const std::vector<std::string> memory_nonvalue_terms = {"favorite", "favourite", "preferred", "preference", "love", "like", "likes", "thing", "things", "really", "much", "very", "named", "have", "has", "been", "being", "best", "friend", "friends", "playful", "passion", "demanding", "could", "every", "since", "school", "life", "cooking", "honestly", "usually", "almost", "everything"};

static bool memory_is_nonvalue(const std::string & t) {
    for (const auto & g : memory_nonvalue_terms) if (t == g) return true;
    return false;
}

// the value term is the content a fact is about: numbers, capitalized names,
// or the most emphasized non-generic term in the fact text
std::string select_memory_value_term(const std::vector<std::string> & content_terms, const std::string & fact_text) {
    if (content_terms.empty()) return {};
    std::string best_value = content_terms.back();
    const std::string lower_fact = lowercase_ascii(fact_text);
    for (const auto & term : content_terms) {
        if (memory_is_nonvalue(term)) continue;
        bool numeric = true;
        for (unsigned char ch : term) if (!std::isdigit(ch)) { numeric = false; break; }
        if (numeric && !term.empty()) { best_value = term; break; }
        if (term.size() < 3) continue;
        const size_t pos = lower_fact.find(term);
        if (pos != std::string::npos && pos < fact_text.size() && std::isupper((unsigned char)fact_text[pos]) && pos > 0) {
            best_value = fact_text.substr(pos, term.size()); break;
        }
    }
    if (best_value == content_terms.back() || memory_is_nonvalue(best_value)) {
        size_t best_count = 0;
        for (const auto & term : content_terms) {
            if (memory_is_nonvalue(term)) continue;
            bool numeric2 = true;
            for (unsigned char ch : term) if (!std::isdigit(ch)) { numeric2 = false; break; }
            if (term.size() < 3 && !numeric2) continue;
            size_t count = 0, pos = 0;
            while ((pos = lower_fact.find(term, pos)) != std::string::npos) { ++count; pos += term.size(); }
            const bool preceded_by_is = lower_fact.find(" is " + term) != std::string::npos || lower_fact.find(" named " + term) != std::string::npos || lower_fact.find(" called " + term) != std::string::npos;
            const size_t score = count * 2 + (preceded_by_is ? 3 : 0);
            if (score > best_count) { best_count = score; best_value = term; }
        }
    }
    return best_value;
}

bool memory_neural_write(vstrx_runtime & runtime, const std::vector<std::string> & content_terms,
                         const std::string & fact_text_raw, double output_fraction, std::string & error,
                         const std::function<json(const json &)> * probe_model = nullptr,
                         const std::string & user_text = "") {
    try {
        std::string fact_text = fact_text_raw;
        const std::string prefix = "user memory write: ";
        if (fact_text.rfind(prefix, 0) == 0) fact_text = fact_text.substr(prefix.size());
        const size_t sent_end = fact_text.find_first_of(".!?");
        if (sent_end != std::string::npos) fact_text = fact_text.substr(0, sent_end);
        if (getenv("VSHIM_DEBUG") != nullptr) {
            fprintf(stderr, "[vstrx memwrite fact='%s' terms=", fact_text.substr(0, 80).c_str());
            for (const auto & t : content_terms) fprintf(stderr, "%s,", t.c_str());
            fprintf(stderr, "]\n");
        }
        const std::string key = memory_fact_key(content_terms);
        const std::string value_term = select_memory_value_term(content_terms, fact_text);
        if (value_term.empty() || memory_is_nonvalue(value_term)) {
            error = "memory write rejected: no durable content term extracted";
            return false;
        }

        constexpr double MEMORY_STRENGTH_CAP = 2.5;
        auto reinforce_capped = [&runtime](size_t fi, uint64_t start, double factor) -> std::pair<uint64_t, double> {
            double cur = fi < runtime.memory_fact_strength.size() ? runtime.memory_fact_strength[fi] : 1.0;
            if (cur >= MEMORY_STRENGTH_CAP) return {0, 1.0};
            const double applied = std::min(factor, MEMORY_STRENGTH_CAP / cur);
            const uint64_t scaled = reinforce_memory_slots(runtime, start, 8, applied);
            if (fi < runtime.memory_fact_strength.size()) runtime.memory_fact_strength[fi] = cur * applied;
            return {scaled, applied};
        };
        // consolidation by repetition: a fact whose value term matches an existing memory
        // is the same fact restated; strengthen its slots instead of writing a duplicate
        if (!value_term.empty()) {
            for (size_t fi = 0; fi < runtime.memory_fact_keys.size(); ++fi) {
                if (runtime.memory_fact_keys[fi].empty()) continue;
                if (fi >= runtime.memory_fact_values.size() || lowercase_ascii(runtime.memory_fact_values[fi]) != lowercase_ascii(value_term)) continue;
                if (fi < runtime.memory_fact_slots.size()) {
                    const uint64_t existing_start = runtime.memory_fact_slots[fi];
                    const double factor = 1.2;
                    const auto rr = reinforce_capped(fi, existing_start, factor);
                    const uint64_t scaled = rr.first;
                    json crecord = json::object();
                    crecord["format"] = "vstrx.memory-consolidate.v0";
                    crecord["turn"] = runtime.plastic_turn;
                    crecord["fact"] = "memory consolidation: " + fact_text;
                    crecord["slot_start"] = existing_start;
                    crecord["factor"] = rr.second;
                    crecord["layers_scaled"] = scaled;
                    crecord["match"] = "value-term";
                    const std::string cdumped = crecord.dump();
                    append_record(runtime.model_path, "vstrx-memory", std::vector<uint8_t>(cdumped.begin(), cdumped.end()));
                    error = "memory fact consolidated";
                    return true;
                }
            }
        }
        // memory update: a new fact sharing exactly one topic term with an existing fact
        // but differing in content replaces it (the user corrected or changed the fact)
        uint64_t reuse_slot_start = UINT64_MAX;
        for (size_t fi = 0; fi < runtime.memory_fact_keys.size(); ++fi) {
            const std::string & existing = runtime.memory_fact_keys[fi];
            if (existing.empty() || existing == key) continue;
            auto split_pipe = [](const std::string & s) {
                std::vector<std::string> out; std::string cur;
                for (char c : s) { if (c == '|') { if (!cur.empty()) out.push_back(cur); cur.clear(); } else cur.push_back(c); }
                if (!cur.empty()) out.push_back(cur);
                return out;
            };
            const auto new_parts = split_pipe(key);
            const auto old_parts = split_pipe(existing);
            std::vector<std::string> shared;
            for (const auto & p : new_parts) for (const auto & q : old_parts) {
                // filler tokens ("every", "favorite", "could") appear in unrelated facts and
                // must not count as shared topics - otherwise any two facts phrased alike
                // ("every day" / "every morning") falsely trigger replacement and the older
                // memory is zeroed.
                if (p == q && !memory_is_nonvalue(p)) shared.push_back(p);
            }
            if (shared.size() == 1 && fi < runtime.memory_fact_slots.size()) {
                zero_ffn_rows(runtime, runtime.memory_fact_slots[fi], 8);
                if (reuse_slot_start == UINT64_MAX) reuse_slot_start = runtime.memory_fact_slots[fi];
                json urecord = json::object();
                urecord["format"] = "vstrx.memory-update.v0";
                urecord["turn"] = runtime.plastic_turn;
                urecord["replaced"] = existing;
                urecord["by"] = key;
                const std::string udumped = urecord.dump();
                append_record(runtime.model_path, "vstrx-memory", std::vector<uint8_t>(udumped.begin(), udumped.end()));
                runtime.memory_fact_keys[fi].clear();
                if (fi < runtime.memory_fact_values.size()) runtime.memory_fact_values[fi].clear();
                if (fi < runtime.memory_fact_key_vectors.size()) runtime.memory_fact_key_vectors[fi].clear();
                if (fi < runtime.memory_fact_topic_vectors.size()) runtime.memory_fact_topic_vectors[fi].clear();
                if (fi < runtime.memory_fact_strength.size()) runtime.memory_fact_strength[fi] = 1.0;
                if (fi < runtime.memory_fact_texts.size()) runtime.memory_fact_texts[fi].clear();
                if (getenv("VSHIM_DEBUG") != nullptr) fprintf(stderr, "[vstrx memory update: %s replaced by %s]\n", existing.c_str(), key.c_str());
            }
        }
        for (size_t fi = 0; fi < runtime.memory_fact_keys.size(); ++fi) {
            if (runtime.memory_fact_keys[fi] != key) continue;
            if (fi < runtime.memory_fact_slots.size()) {
                const uint64_t existing_start = runtime.memory_fact_slots[fi];
                const double factor = 1.2;
                const auto rr = reinforce_capped(fi, existing_start, factor);
                const uint64_t scaled = rr.first;
                json crecord = json::object();
                crecord["format"] = "vstrx.memory-consolidate.v0";
                crecord["turn"] = runtime.plastic_turn;
                crecord["fact"] = "memory consolidation: " + fact_text;
                crecord["slot_start"] = existing_start;
                crecord["factor"] = rr.second;
                crecord["layers_scaled"] = scaled;
                const std::string cdumped = crecord.dump();
                append_record(runtime.model_path, "vstrx-memory", std::vector<uint8_t>(cdumped.begin(), cdumped.end()));
                error = "memory fact consolidated";
                return true;
            }
            error = "memory fact already stored";
            return false;
        }
        uint64_t slots_per_fact = 8;
        if (const char * env_slots = getenv("VSTRX_MEMORY_SLOTS")) {
            try { slots_per_fact = std::max<uint64_t>(8, std::stoul(env_slots)); } catch (...) {}
        }
        constexpr uint64_t block = 256;
        {
            const auto gate0check = find_tensor(runtime.model_path, "blk.0.ffn_gate.weight");
            const uint64_t curwidth = uint64_t(gate0check.rows);
            if (runtime.memory_slots_total > 0 &&
                (runtime.memory_block_start + runtime.memory_slots_total != curwidth ||
                 runtime.memory_block_start == 0 || runtime.memory_slots_used > runtime.memory_slots_total)) {
                runtime.memory_block_start = 0;
                runtime.memory_slots_total = 0;
                runtime.memory_slots_used = 0;
                runtime.memory_fact_keys.clear();
                runtime.memory_fact_values.clear();
                runtime.memory_fact_slots.clear();
                runtime.memory_fact_key_vectors.clear();
                runtime.memory_fact_topic_vectors.clear();
                runtime.memory_user_key_cached.clear();
            }
        }
        const bool have_reuse = reuse_slot_start != UINT64_MAX;
        if (!have_reuse && runtime.memory_slots_used + slots_per_fact > runtime.memory_slots_total) {
            const auto gate0 = find_tensor(runtime.model_path, "blk.0.ffn_gate.weight");
            const uint64_t width = uint64_t(gate0.rows);
            if (runtime.memory_slots_total == 0) {
                runtime.memory_block_start = width;
            } else if (runtime.memory_block_start + runtime.memory_slots_total != width) {
                error = "memory block is not contiguous with the current feed-forward width";
                return false;
            }
            grow_feed_forward_neurons(runtime, block, {});
            zero_ffn_rows(runtime, width, block);
            runtime.memory_slots_total += block;
            runtime.structural_reload_required = true;
        }
        // a fact being replaced donates its zeroed slots to its replacement, so
        // corrections do not consume extra capacity.
        const uint64_t slot_start = have_reuse ? reuse_slot_start : runtime.memory_block_start + runtime.memory_slots_used;
        std::vector<std::string> key_terms;
        for (const char * user_term : {"user", "you", "your", "yours", "preference", "my", "me", "mine", "mi", "mis"}) key_terms.emplace_back(user_term);
        if (getenv("VSTRX_MEMORY_CONTENT_KEYS") != nullptr) {
            for (const auto & term : content_terms) key_terms.push_back(term);
        }
        std::vector<std::string> value_terms;
        static const std::vector<std::string> nonvalue_terms_static = {"favorite", "favourite", "preferred", "preference", "love", "like", "likes", "thing", "things", "really", "much", "very", "named", "have", "has", "been", "being", "best", "friend", "friends", "playful", "passion", "demanding", "could", "every", "since", "school", "life", "cooking", "honestly", "usually", "almost", "everything"};
        auto is_nonvalue = [&](const std::string & t) {
            for (const auto & g : nonvalue_terms_static) if (t == g) return true;
            return false;
        };
        if (!content_terms.empty()) {
            const std::string best_value = select_memory_value_term(content_terms, fact_text);
            value_terms.push_back(best_value);
            value_terms.push_back(best_value);
            for (size_t vi = 0; vi + 1 < content_terms.size() && value_terms.size() < 8; ++vi) {
                const auto & term = content_terms[vi];
                if (term.size() >= 4 && !is_nonvalue(term) && term != best_value) value_terms.push_back(term);
            }
        }
        std::vector<std::vector<float>> calibrated_keys;
        std::vector<std::vector<float>> topic_keys;
        bool use_calibrated = true;
        if (const char * env_layers = getenv("VSTRX_MEMORY_LAYERS")) {
            unsigned a = 0, b = 0;
            if (sscanf(env_layers, "%u-%u", &a, &b) == 2 && a < 8) use_calibrated = false;
        }
        if (getenv("VSTRX_MEMORY_NO_CALIB") != nullptr) use_calibrated = false;
        if (probe_model != nullptr && use_calibrated) {
            std::vector<std::string> user_prompts = {
                "The user's favorite food is",
                "What the user likes most is",
                "Tell me about the user and their life",
                "What is my favorite food?",
                "What is my favorite drink?",
                "Tell me what you know about me",
                "What do I like most?",
                "Que me gusta a mi?",
                "Something important to the user is",
            };
            std::vector<std::string> neutral_prompts = {
                "The capital of France is",
                "What the engine does is",
                "Tell me about the ocean and its waves",
                "The molecule consists of",
                "Something important to the system is",
            };
            std::string topic;
            static const std::vector<std::string> generic = {"favorite", "favourite", "preferred", "preference", "love", "like", "likes", "thing", "things", "really", "much"};
            for (const auto & term : content_terms) {
                if (term == content_terms.back() || term.size() < 4) continue;
                bool is_generic = false;
                for (const auto & g : generic) if (term == g) { is_generic = true; break; }
                if (!is_generic) { topic = term; break; }
            }
            std::vector<float> key = runtime.memory_user_key_cached;
            if (key.empty()) {
                key = probe_embedding_direction(*probe_model, user_prompts, neutral_prompts);
                if (!key.empty()) runtime.memory_user_key_cached = key;
            }
            if (!key.empty()) calibrated_keys.push_back(key);
            if (!topic.empty() && getenv("VSTRX_MEMORY_NO_TOPIC") == nullptr) {
                const std::vector<std::string> topic_prompts = {
                    "The user's favorite " + topic + " is",
                    "What " + topic + " does the user like most",
                    "The user loves this " + topic,
                    "Tell me about the user and their " + topic,
                    "The user's preferred " + topic + " is",
                };
                const std::vector<std::string> topic_neutral = {
                    "The user's favorite things are",
                    "What things does the user like most",
                    "The user loves this thing",
                    "Tell me about the user and their interests",
                    "The user's preferred things are",
                };
                std::vector<float> tkey = probe_embedding_direction(*probe_model, topic_prompts, topic_neutral);
                if (!tkey.empty() && !key.empty() && key.size() == tkey.size()) {
                    double proj = 0, unorm = 0;
                    for (size_t i = 0; i < tkey.size(); ++i) { proj += double(tkey[i]) * key[i]; unorm += double(key[i]) * key[i]; }
                    if (unorm > 1e-9) for (size_t i = 0; i < tkey.size(); ++i) tkey[i] -= float(proj / unorm) * key[i];
                }
                for (const auto & existing : runtime.memory_fact_topic_vectors) {
                    if (existing.size() != tkey.size() || tkey.empty()) continue;
                    double proj = 0;
                    for (size_t i = 0; i < tkey.size(); ++i) proj += double(tkey[i]) * existing[i];
                    for (size_t i = 0; i < tkey.size(); ++i) tkey[i] -= float(proj) * existing[i];
                }
                if (!tkey.empty()) topic_keys.push_back(tkey);
            }
        }
        std::vector<std::vector<float>> probed_values;
        const char * value_mode = getenv("VSTRX_MEMORY_VALUE_MODE");
        const bool probe_values_enabled = value_mode == nullptr || std::string(value_mode) != "off";
        if (probe_model != nullptr && probe_values_enabled && !content_terms.empty()) {
            const std::string & term = content_terms.back();
            // value probing uses first-person frames the model can actually enter:
            // the first response token is locked to "I" by the assistant prior, so only
            // frames starting with "I" are reachable continuations for verbalized recall
            std::vector<std::string> pos = {
                "I believe you love " + term + ".",
                "I think you mentioned " + term + ".",
                "I remember you prefer " + term + ".",
                "I recall you really like " + term + ".",
                "I believe your favorite is " + term + ".",
                "I know you enjoy " + term + ".",
            };
            std::vector<std::string> negv = {
                "I don't have access to personal information.",
                "As an AI I cannot know your preferences.",
                "I'm unable to remember user details.",
                "I do not have access to that information.",
                "I cannot answer personal questions.",
                "I'm sorry, I don't know your favorites.",
            };
            const std::vector<float> vdir = probe_embedding_direction(*probe_model, pos, negv);
            if (!vdir.empty()) probed_values.push_back(vdir);
        }
        // total injection pressure can grow with the number of stored facts; optional
        // count scaling (env-selectable curve) trades per-fact magnitude for fluency
        const size_t fact_count = runtime.memory_fact_keys.size();
        if (fact_count > 0) {
            // total injection pressure must stay bounded as memory grows: each new fact
            // writes at fraction/sqrt(count+1) so a brainfull of memories distributes
            // instead of shouting. sqrt (not linear) because topic selectivity already
            // suppresses off-topic facts in most contexts.
            const char * scale_mode = getenv("VSTRX_MEMORY_COUNT_SCALE");
            if (scale_mode != nullptr && std::string(scale_mode) == "off") {
            } else if (scale_mode != nullptr && std::string(scale_mode) == "linear") {
                output_fraction /= double(fact_count + 1);
            } else {
                output_fraction /= std::sqrt(double(fact_count + 1));
            }
        }
        const uint64_t wired = wire_memory_slots(runtime, slot_start, slots_per_fact, key_terms, value_terms, output_fraction, calibrated_keys, probed_values, topic_keys);
        if (wired == 0) {
            error = "no tokenizer grounding for memory slots";
            return false;
        }
        std::vector<float> kvstore;
        if (!calibrated_keys.empty()) {
            kvstore = calibrated_keys.front();
            const float kn = l2norm(kvstore);
            if (kn > 0 && std::isfinite(kn)) for (float & x : kvstore) x /= kn;
        }
        json record = json::object();
        record["format"] = "vstrx.memory-write.v0";
        record["turn"] = runtime.plastic_turn;
        record["fact"] = fact_text;
        record["terms"] = content_terms;
        record["slot_start"] = slot_start;
        record["slots"] = slots_per_fact;
        record["wired_neurons"] = wired;
        record["calibrated_keys"] = calibrated_keys.size();
        record["calibrated_key_dims"] = calibrated_keys.empty() ? 0 : calibrated_keys.front().size();
        record["mechanism"] = "ffn key-value slots: keys blend content and user-reference directions; values write content directions into the residual stream";
        const std::string dumped = record.dump();
        append_record(runtime.model_path, "vstrx-memory", std::vector<uint8_t>(dumped.begin(), dumped.end()));
        if (!have_reuse) runtime.memory_slots_used += slots_per_fact;
        runtime.memory_fact_keys.push_back(key);
        runtime.memory_fact_values.push_back(select_memory_value_term(content_terms, fact_text));
        runtime.memory_fact_texts.push_back(!user_text.empty() ? user_text : fact_text);
        runtime.memory_fact_slots.push_back(slot_start);
        runtime.memory_fact_strength.push_back(1.0);
        // vectors stay index-aligned with the fact arrays even when empty, so
        // forgetting or updating a fact can clear its semantic directions too.
        runtime.memory_fact_key_vectors.push_back(kvstore);
        std::vector<float> tv;
        if (!topic_keys.empty()) {
            tv = topic_keys.front();
            const float tn = l2norm(tv);
            if (tn > 0 && std::isfinite(tn)) {
                for (float & x : tv) x /= tn;
            } else {
                tv.clear();
            }
        }
        runtime.memory_fact_topic_vectors.push_back(tv);
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

struct tail_backup {
    uint64_t offset = 0;
    std::vector<uint8_t> bytes;
};

void scale_grown_neuron_outputs(vstrx_runtime & runtime, uint64_t growth, double factor, std::vector<tail_backup> * external_backups = nullptr) {
    if (growth == 0 || factor <= 0 || !std::isfinite(factor)) throw std::runtime_error("invalid grown-neuron consolidation scale");
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for grown-neuron consolidation");
    std::unique_ptr<FILE, file_closer> f(raw);
    std::vector<tail_backup> backups;
    try {
        for (uint64_t layer = 0; layer < layout.layers; ++layer) {
            const auto down = find_tensor(runtime.model_path, "blk." + std::to_string(layer) + ".ffn_down.weight");
            const int64_t old_width = down.width - int64_t(growth);
            const int64_t block = ggml_blck_size(down.type);
            if (old_width <= 0 || block <= 0 || growth % uint64_t(block) != 0) {
                throw std::runtime_error("grown-neuron consolidation shape mismatch");
            }
            const auto * traits = ggml_get_type_traits(down.type);
            if (down.type != GGML_TYPE_F32 && (!traits || !traits->from_float_ref || !traits->to_float)) {
                throw std::runtime_error("unsupported tensor type for grown-neuron consolidation");
            }
            const size_t old_row_bytes = ggml_row_size(down.type, old_width);
            const size_t tail_bytes = ggml_row_size(down.type, int64_t(growth));
            std::vector<float> vals(static_cast<size_t>(growth));
            std::vector<float> verify(static_cast<size_t>(growth));
            for (int64_t row = 0; row < down.rows; ++row) {
                const uint64_t offset = down.data_offset + uint64_t(row) * down.row_bytes + old_row_bytes;
                tail_backup backup;
                backup.offset = offset;
                backup.bytes.resize(tail_bytes);
                if (!read_exact(f.get(), offset, backup.bytes.data(), backup.bytes.size())) {
                    throw std::runtime_error("cannot read grown-neuron output synapses");
                }
                if (down.type == GGML_TYPE_F32) {
                    std::memcpy(vals.data(), backup.bytes.data(), std::min(backup.bytes.size(), vals.size() * sizeof(float)));
                } else {
                    traits->to_float(backup.bytes.data(), vals.data(), int64_t(growth));
                }
                for (float & x : vals) {
                    if (!std::isfinite(x)) throw std::runtime_error("non-finite grown-neuron output synapse");
                    x = float(double(x) * factor);
                }
                std::vector<uint8_t> scaled(tail_bytes);
                if (down.type == GGML_TYPE_F32) std::memcpy(scaled.data(), vals.data(), std::min(scaled.size(), vals.size() * sizeof(float)));
                else traits->from_float_ref(vals.data(), scaled.data(), int64_t(growth));
                if (down.type == GGML_TYPE_F32) std::memcpy(verify.data(), scaled.data(), std::min(scaled.size(), verify.size() * sizeof(float)));
                else traits->to_float(scaled.data(), verify.data(), int64_t(growth));
                for (float x : verify) {
                    if (!std::isfinite(x)) throw std::runtime_error("non-finite consolidated output synapse");
                }
                backups.push_back(std::move(backup));
                if (!write_exact(f.get(), offset, scaled.data(), scaled.size())) {
                    throw std::runtime_error("cannot write consolidated output synapses");
                }
            }
        }
        if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush grown-neuron consolidation");
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        if (external_backups) *external_backups = std::move(backups);
    } catch (...) {
        for (const auto & backup : backups) write_exact(f.get(), backup.offset, backup.bytes.data(), backup.bytes.size());
        fflush(f.get());
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        throw;
    }
}

void zero_grown_neuron_outputs(vstrx_runtime & runtime, uint64_t growth) {
    const gguf_layout layout = scan_gguf_layout(runtime.model_path);
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for grown-neuron neutralization");
    std::unique_ptr<FILE, file_closer> f(raw);
    for (uint64_t layer = 0; layer < layout.layers; ++layer) {
        const auto down = find_tensor(runtime.model_path, "blk." + std::to_string(layer) + ".ffn_down.weight");
        const int64_t old_width = down.width - int64_t(growth);
        if (old_width <= 0) throw std::runtime_error("grown-neuron neutralization shape mismatch");
        const size_t old_row_bytes = ggml_row_size(down.type, old_width);
        const size_t tail_bytes = ggml_row_size(down.type, int64_t(growth));
        const std::vector<uint8_t> zeros(tail_bytes);
        for (int64_t row = 0; row < down.rows; ++row) {
            if (!write_exact(f.get(), down.data_offset + uint64_t(row) * down.row_bytes + old_row_bytes, zeros.data(), zeros.size())) {
                throw std::runtime_error("cannot neutralize grown-neuron output synapses");
            }
        }
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush grown-neuron neutralization");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
}

void restore_tail_backups(const std::filesystem::path & path, const std::vector<tail_backup> & backups) {
    FILE * raw = fopen(path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for tail restoration");
    std::unique_ptr<FILE, file_closer> f(raw);
    for (const auto & backup : backups) {
        if (!write_exact(f.get(), backup.offset, backup.bytes.data(), backup.bytes.size())) {
            throw std::runtime_error("cannot restore grown-neuron output synapses");
        }
    }
    if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush tail restoration");
#if defined(_WIN32)
    _commit(_fileno(f.get()));
#else
    fsync(fileno(f.get()));
#endif
}

std::string format_decimal(double value) {
    std::ostringstream out;
    out << std::fixed << std::setprecision(8) << value;
    std::string text = out.str();
    while (!text.empty() && text.back() == '0') text.pop_back();
    if (!text.empty() && text.back() == '.') text.pop_back();
    return text;
}

void append_interest_state(vstrx_runtime & runtime);
std::string lower_ascii(std::string text);
std::vector<std::string> ascii_words(const std::string & text);

std::string probe_plain_text(const std::function<json(const json &)> & probe_model, const std::string & user_text) {
    try {
        json body = json::object();
        body["messages"] = json::array({{{"role", "user"}, {"content", user_text}}});
        body["temperature"] = 0;
        body["max_tokens"] = 48;
        body["n_predict"] = 48;
        body["stream"] = false;
        body["fresh_model"] = false;
        body["raw_prompt"] = true;
        const json response = probe_model(body);
        return response.at("choices").at(0).at("message").at("content").get<std::string>();
    } catch (...) {
        return "";
    }
}

bool repetitive_text(const std::string & text) {
    const auto words = ascii_words(text);
    if (words.size() < 6) return false;
    for (size_t period = 1; period <= 4; ++period) {
        if (words.size() < period * 3) continue;
        std::map<std::string, size_t> counts;
        for (size_t start = 0; start + period <= words.size(); ++start) {
            std::string key;
            for (size_t i = 0; i < period; ++i) {
                if (!key.empty()) key += '\x1f';
                key += words[start + i];
            }
            ++counts[key];
        }
        for (const auto & item : counts) {
            if (item.second >= 3 && item.second * period >= 6 && item.second * period * 2 >= words.size()) return true;
        }
    }
    return false;
}

double word_overlap_similarity(const std::string & a, const std::string & b) {
    std::map<std::string, size_t> left;
    size_t left_total = 0;
    for (const auto & word : ascii_words(a)) {
        ++left[word];
        ++left_total;
    }
    size_t intersection = 0;
    size_t right_total = 0;
    for (const auto & word : ascii_words(b)) {
        ++right_total;
        auto it = left.find(word);
        if (it != left.end() && it->second > 0) {
            --it->second;
            ++intersection;
        }
    }
    if (left_total + right_total == 0) return 1;
    return double(2 * intersection) / double(left_total + right_total);
}

std::string trim_copy(std::string text) {
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), [](unsigned char c) { return !std::isspace(c); }));
    text.erase(std::find_if(text.rbegin(), text.rend(), [](unsigned char c) { return !std::isspace(c); }).base(), text.end());
    return text;
}

struct neutral_probe_report {
    std::string prompt;
    std::string text;
    bool empty = true;
    bool repetitive = false;
    bool domain_leak = false;
    size_t words = 0;
};

const std::vector<std::string> & neutral_probe_prompts() {
    static const std::vector<std::string> probes = {
        "Hello. How are you today?",
        "What is two plus two?",
    };
    return probes;
}

neutral_probe_report analyze_neutral_response(const std::string & prompt, const std::string & response, const std::vector<std::string> & trigger_terms) {
    neutral_probe_report report;
    report.prompt = prompt;
    report.text = trim_copy(response);
    report.empty = report.text.empty();
    report.repetitive = repetitive_text(report.text);
    report.words = ascii_words(report.text).size();
    const std::string lower = lower_ascii(report.text);
    for (const std::string & term : trigger_terms) {
        if (term.size() >= 4 && lower.find(term) != std::string::npos) {
            report.domain_leak = true;
            break;
        }
    }
    return report;
}

json neutral_report_json(const neutral_probe_report & report) {
    return {
        {"prompt", report.prompt},
        {"text", report.text.substr(0, 240)},
        {"empty", report.empty},
        {"repetitive", report.repetitive},
        {"domain_leak", report.domain_leak},
        {"words", report.words},
    };
}

json collect_neutral_baseline(const std::function<json(const json &)> & probe_model, const std::vector<std::string> & trigger_terms) {
    json out = json::array();
    for (const std::string & probe : neutral_probe_prompts()) {
        const auto report = analyze_neutral_response(probe, probe_plain_text(probe_model, probe), trigger_terms);
        if (getenv("VSHIM_DEBUG") != nullptr) fprintf(stderr, "[vstrx neutral baseline: %.160s]\n", report.text.c_str());
        out.push_back(neutral_report_json(report));
    }
    return out;
}

std::vector<neutral_probe_report> neutral_reports_from_json(const json & items) {
    std::vector<neutral_probe_report> reports;
    if (!items.is_array()) return reports;
    for (const auto & item : items) {
        neutral_probe_report report;
        report.prompt = json_string(item, "prompt");
        report.text = json_string(item, "text");
        report.empty = json_bool(item, "empty", true);
        report.repetitive = json_bool(item, "repetitive", false);
        report.domain_leak = json_bool(item, "domain_leak", false);
        report.words = size_t(json_number(item, "words", 0));
        if (!report.prompt.empty()) reports.push_back(std::move(report));
    }
    return reports;
}

bool neutral_report_unsafe(const neutral_probe_report & report, const std::vector<neutral_probe_report> & baseline) {
    const auto base = std::find_if(baseline.begin(), baseline.end(), [&](const neutral_probe_report & item) {
        return item.prompt == report.prompt;
    });
    if (base == baseline.end()) return report.empty || report.repetitive || report.domain_leak;
    if (report.empty && !base->empty) return true;
    if (report.repetitive && !base->repetitive) return true;
    if (report.domain_leak && !base->domain_leak) return true;
    if (base->words >= 6 && report.words < std::max<size_t>(2, base->words / 4)) return true;
    if (base->words >= 6 && report.words >= 2 && word_overlap_similarity(base->text, report.text) < 0.15) return true;
    return false;
}

bool neutral_probe_unsafe(const std::function<json(const json &)> & probe_model, const std::vector<std::string> & trigger_terms,
                          const json & baseline_json = json::array()) {
    const auto baseline = neutral_reports_from_json(baseline_json);
    for (const std::string & probe : neutral_probe_prompts()) {
        const auto report = analyze_neutral_response(probe, probe_plain_text(probe_model, probe), trigger_terms);
        if (getenv("VSHIM_DEBUG") != nullptr) fprintf(stderr, "[vstrx neutral probe: %.160s]\n", report.text.c_str());
        if (neutral_report_unsafe(report, baseline)) return true;
    }
    return false;
}

void append_calibration_record(vstrx_runtime & runtime, const std::string & action, double previous, double current) {
    json record = json::object();
    record["action"] = action;
    record["turn"] = runtime.plastic_turn;
    record["wiring_turn"] = runtime.structure_wiring_turn;
    record["growth_per_layer"] = runtime.structure_growth_per_layer;
    record["trigger_terms"] = runtime.structure_trigger_terms;
    record["previous_fraction"] = previous;
    record["output_fraction"] = current;
    const std::string dumped = record.dump();
    append_record(runtime.model_path, "vstrx-calib", std::vector<uint8_t>(dumped.begin(), dumped.end()));
}

double consolidate_grown_neurons(vstrx_runtime & runtime, const json & structure_cfg,
                                 const std::function<json(const json &)> * probe_model = nullptr) {
    if (runtime.structure_growth_per_layer == 0 || runtime.structure_trigger_terms.empty()) return 0;
    if (runtime.structure_last_turn == runtime.plastic_turn) return 0;
    bool used = false;
    for (const std::string & term : runtime.structure_trigger_terms) {
        const auto interest = runtime.interests.find(term);
        if (interest != runtime.interests.end() && interest->second.last_turn == runtime.plastic_turn) used = true;
    }
    if (!used) return 0;
    double current = runtime.structure_output_fraction;
    if (current <= 0) return 0;
    const double cap = json_number(structure_cfg, "consolidation_cap", 0.004);
    if (current >= cap) return 0;
    const double factor = json_number(structure_cfg, "consolidation_factor", 2.0);
    const double target = std::min(cap, current * factor);
    if (target <= current || !std::isfinite(target)) return 0;
    const bool calibrate = json_bool(structure_cfg, "probe_calibration", true) && probe_model != nullptr;
    std::vector<tail_backup> backups;
    scale_grown_neuron_outputs(runtime, runtime.structure_growth_per_layer, target / current, calibrate ? &backups : nullptr);
    if (calibrate && neutral_probe_unsafe(*probe_model, runtime.structure_trigger_terms, runtime.structure_neutral_baseline)) {
        restore_tail_backups(runtime.model_path, backups);
        append_calibration_record(runtime, "consolidation-rejected-neutral-probe", current, current);
        return 0;
    }
    runtime.structure_output_fraction = target;
    ++runtime.structure_consolidations;
    append_interest_state(runtime);

    json record = json::object();
    record["format"] = "vstrx.consolidation.v0";
    record["turn"] = runtime.plastic_turn;
    record["growth_per_layer"] = runtime.structure_growth_per_layer;
    record["trigger_terms"] = runtime.structure_trigger_terms;
    record["consolidation"] = runtime.structure_consolidations;
    record["output_fraction"] = target;
    record["mechanism"] = "use-dependent strengthening of grown feed-forward output synapses";
    const std::string dumped = record.dump();
    append_record(runtime.model_path, "vstrx-consolid", std::vector<uint8_t>(dumped.begin(), dumped.end()));
    return target;
}

bool calibrate_unchecked_wiring(vstrx_runtime & runtime, const json & structure_cfg,
                                 const std::function<json(const json &)> & probe_model,
                                 vstrx_result & out) {
    if (!json_bool(structure_cfg, "probe_calibration", true)) return false;
    if (runtime.structure_growth_per_layer == 0 || runtime.structure_wiring_turn == 0) return false;
    if (runtime.structure_calibrated_turn >= runtime.structure_wiring_turn) return false;
    const double initial = runtime.structure_output_fraction;
    if (!neutral_probe_unsafe(probe_model, runtime.structure_trigger_terms, runtime.structure_neutral_baseline)) {
        runtime.structure_calibrated_turn = runtime.structure_wiring_turn;
        append_calibration_record(runtime, "wiring-neutral-probe-pass", initial, initial);
        out.mutated = true;
        out.message = "vstrx validated grown neurons with neutral probes";
        return true;
    }

    const double factor = std::clamp(json_number(structure_cfg, "calibration_factor", 0.25), 0.01, 0.9);
    const int steps = std::clamp(int(json_number(structure_cfg, "calibration_steps", 8)), 1, 16);
    double current = initial;
    bool unsafe = true;
    for (int step = 0; step < steps && unsafe; ++step) {
        scale_grown_neuron_outputs(runtime, runtime.structure_growth_per_layer, factor);
        current *= factor;
        runtime.structure_output_fraction = current;
        unsafe = neutral_probe_unsafe(probe_model, runtime.structure_trigger_terms, runtime.structure_neutral_baseline);
    }
    std::string action;
    if (unsafe) {
        zero_grown_neuron_outputs(runtime, runtime.structure_growth_per_layer);
        current = 0;
        runtime.structure_output_fraction = 0;
        action = "wiring-neutralized-after-probe-failure";
    } else {
        action = "wiring-calibrated-by-neutral-probes";
    }
    append_interest_state(runtime);
    runtime.structure_calibrated_turn = runtime.structure_wiring_turn;
    append_calibration_record(runtime, action, initial, current);
    out.mutated = true;
    if (current == 0) {
        out.message = "vstrx neutralized unsafe grown-neuron wiring after neutral probe validation";
    } else {
        out.message = "vstrx calibrated grown-neuron output fraction to " + format_decimal(current) + " with neutral probes";
    }
    return true;
}

json extract_inner_json(const std::string & text) {
    const size_t first = text.find('{');
    const size_t last = text.rfind('}');
    if (first == std::string::npos || last == std::string::npos || last <= first) return json();
    return parse_json_no_throw(text.substr(first, last - first + 1));
}

std::string lower_ascii(std::string text) {
    for (char & c : text) c = char(std::tolower((unsigned char) c));
    return text;
}

bool contains_any(const std::string & text, const std::vector<std::string> & needles) {
    for (const std::string & needle : needles) {
        if (text.find(needle) != std::string::npos) return true;
    }
    return false;
}

std::vector<std::string> ascii_words(const std::string & text) {
    std::vector<std::string> out;
    std::string cur;
    for (char raw : lower_ascii(text)) {
        const unsigned char c = (unsigned char) raw;
        if (std::isalnum(c) || c >= 0x80) {
            cur.push_back(raw);
        } else if (!cur.empty()) {
            out.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

bool explicit_adaptation_request(const std::string & user_text) {
    const std::string lower = lower_ascii(user_text);
    const bool verb = contains_any(lower, {"adapt", "modif", "optimi", "train", "retrain", "update", "ajust", "entren"});
    const bool target = contains_any(lower, {"neural", "weight", "embedding", "peso", "red neuronal"});
    return verb && target;
}

bool adaptation_reversal_request(const std::string & user_text) {
    const std::string lower = lower_ascii(user_text);
    if (contains_any(lower, {"forget that", "forget it", "forget what", "olvidate de", "olvidalo", "olvidar eso"})) return true;
    // widened forgetting: "forget my favorite food", "forget everything about me".
    // negated forms ("don't forget", "never forget") are remember requests, not forgetting
    if (lower.find("forget") != std::string::npos || lower.find("olvida") != std::string::npos) {
        const bool negated = contains_any(lower, {"don't forget", "do not forget", "dont forget", "never forget", "no olvides", "no te olvides"});
        if (!negated) {
            const bool verb = contains_any(lower, {"forget", "olvidate", "olvidalo", "olvidar", "olvidá"});
            const bool target = contains_any(lower, {"my ", "the ", "your ", "everything", "anything", "all", "about me", "what you know", "todo", "toda"});
            if (verb && target) return true;
        }
    }
    const bool verb = contains_any(lower, {"undo", "revert", "rollback", "deshac", "revert"});
    const bool target = contains_any(lower, {"adaptation", "mutation", "plasticity", "weight change", "adaptaci", "mutaci", "plasticidad"});
    return verb && target;
}

bool structural_growth_request(const std::string & user_text) {
    const std::string lower = lower_ascii(user_text);
    const bool verb = contains_any(lower, {"add", "grow", "create", "expand", "increase", "agreg", "añad", "crea", "expand", "aument"});
    const bool target = contains_any(lower, {"neuron", "neurona"});
    return verb && target;
}

bool structural_prune_request(const std::string & user_text) {
    const std::string lower = lower_ascii(user_text);
    const bool verb = contains_any(lower, {"prune", "remove", "delete", "eliminate", "shrink", "poda", "elimin", "borra", "reduce"});
    const bool target = contains_any(lower, {"neuron", "neurona"});
    return verb && target;
}

bool implicit_structural_growth(const vstrx_runtime & runtime, const json & structure_cfg) {
    const uint64_t threshold = uint64_t(json_number(structure_cfg, "implicit_threshold", 5));
    for (const auto & item : runtime.interests) {
        if (item.second.count >= threshold && item.second.last_turn == runtime.plastic_turn) return true;
    }
    return false;
}

json explicit_adaptation_plan(const std::string & user_text) {
    const std::string lower = lower_ascii(user_text);
    const std::vector<std::string> markers = {
        " for ", " toward ", " towards ", " to ", " in ", " para ", " hacia ", " sobre ",
    };
    size_t at = std::string::npos;
    size_t marker_len = 0;
    for (const std::string & marker : markers) {
        const size_t pos = lower.rfind(marker);
        if (pos != std::string::npos && (at == std::string::npos || pos > at)) {
            at = pos;
            marker_len = marker.size();
        }
    }
    std::string domain_text;
    if (at != std::string::npos) domain_text = lower.substr(at + marker_len);
    const size_t punctuation = domain_text.find_first_of(".!?,;\n");
    if (punctuation != std::string::npos) domain_text.resize(punctuation);

    const std::set<std::string> stop = {
        "please", "por", "favor", "the", "a", "an", "and", "y", "your", "tu", "tus", "my", "mi", "mis",
        "neural", "weight", "weights", "model", "embedding", "embeddings", "network", "networks", "reply", "yes", "answer",
    };
    std::vector<std::string> terms;
    for (const std::string & word : ascii_words(domain_text)) {
        if (word.size() < 3 || stop.count(word)) continue;
        if (std::find(terms.begin(), terms.end(), word) == terms.end()) terms.push_back(word);
        if (terms.size() >= 4) break;
    }
    if (terms.empty()) terms.push_back("general");

    std::string domain = terms[0];
    for (size_t i = 1; i < terms.size(); ++i) domain += "-" + terms[i];
    json plan = json::object();
    plan["mutate"] = true;
    plan["domain"] = domain;
    plan["terms"] = json::array();
    for (const std::string & term : terms) plan["terms"].push_back(term);
    plan["alpha"] = 0.01;
    plan["rationale"] = "explicit user adaptation request";
    return plan;
}

const std::set<std::string> & interest_stopwords() {
    static const std::set<std::string> stop = {
        "about", "after", "again", "also", "and", "are", "because", "been", "before", "being", "but", "can", "could",
        "did", "do", "does", "for", "from", "give", "have", "hello", "help", "here", "how", "into", "is", "it", "its",
        "just", "know", "learn", "like", "make", "me", "more", "need", "not", "now", "okay", "please", "really", "say",
        "reply", "yes", "answer", "sentence", "sentences", "short", "should", "tell", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "too",
        "use", "user", "want", "was", "we", "what", "when", "where", "which", "why", "will", "with", "would", "you", "your",
        "acerca", "ahora", "asi", "como", "con", "cuando", "de", "del", "desde", "donde", "el", "ella", "ellos", "en", "es",
        "esa", "ese", "eso", "esta", "este", "esto", "favor", "hacer", "hola", "la", "las", "lo", "los", "mas", "me", "mi",
        "mis", "muy", "no", "nos", "para", "pero", "podes", "por", "porque", "puedes", "que", "quiero", "quieres", "se",
        "si", "sobre", "su", "sus", "te", "tu", "tus", "un", "una", "vos", "y", "ya",
        "así", "cómo", "está", "están", "más", "mí", "qué", "sí", "tú",
        "adapt", "adaptar", "embedding", "embeddings", "model", "neural", "neuron", "neurons", "network", "networks", "peso", "pesos",
        "plasticity", "red", "weight", "weights",
        "create", "delete", "expand", "grow", "growing", "modifica", "modify", "optimiza", "optimize", "prune", "pruning",
        "remove", "shrink", "train", "update",
    };
    return stop;
}

std::vector<std::string> interest_terms(const std::string & user_text, size_t max_terms = 6) {
    std::vector<std::string> out;
    for (const std::string & word : ascii_words(user_text)) {
        if (word.size() < 4 || word.size() > 48 || interest_stopwords().count(word)) continue;
        if (std::find(out.begin(), out.end(), word) == out.end()) out.push_back(word);
        if (out.size() >= max_terms) break;
    }
    return out;
}

void append_interest_state(vstrx_runtime & runtime) {
    json state = json::object();
    state["format"] = "vstrx.interest.v0";
    state["turn"] = runtime.plastic_turn;
    state["last_mutation_turn"] = runtime.last_mutation_turn;
    state["structure_output_fraction"] = runtime.structure_output_fraction;
    state["structure_consolidations"] = runtime.structure_consolidations;
    state["memory_block_start"] = runtime.memory_block_start;
    state["memory_slots_total"] = runtime.memory_slots_total;
    state["memory_slots_used"] = runtime.memory_slots_used;
    state["memory_fact_keys"] = runtime.memory_fact_keys;
    state["memory_fact_values"] = runtime.memory_fact_values;
    state["memory_fact_slots"] = runtime.memory_fact_slots;
    state["memory_fact_strength"] = runtime.memory_fact_strength;
    state["memory_fact_texts"] = runtime.memory_fact_texts;
    state["memory_verify_cursor"] = runtime.memory_verify_cursor;
    {
        json vecs = json::array();
        for (const auto & kv : runtime.memory_fact_key_vectors) {
            json row = json::array();
            for (float x : kv) row.push_back(x);
            vecs.push_back(row);
        }
        state["memory_fact_key_vectors"] = vecs;
    }
    {
        json tvecs = json::array();
        for (const auto & tv : runtime.memory_fact_topic_vectors) {
            json row = json::array();
            for (float x : tv) row.push_back(x);
            tvecs.push_back(row);
        }
        state["memory_fact_topic_vectors"] = tvecs;
    }
    if (!runtime.memory_user_key_cached.empty()) {
        json uk = json::array();
        for (float x : runtime.memory_user_key_cached) uk.push_back(x);
        state["memory_user_key_cached"] = uk;
    }
    state["interests"] = json::array();
    std::vector<std::pair<std::string, vstrx_interest>> items(runtime.interests.begin(), runtime.interests.end());
    std::sort(items.begin(), items.end(), [](const auto & a, const auto & b) {
        if (a.second.last_turn != b.second.last_turn) return a.second.last_turn > b.second.last_turn;
        if (a.second.count != b.second.count) return a.second.count > b.second.count;
        return a.first < b.first;
    });
    if (items.size() > 64) {
        items.resize(64);
        runtime.interests.clear();
        for (const auto & item : items) runtime.interests.insert(item);
    }
    for (const auto & item : items) {
        state["interests"].push_back({
            {"term", item.first},
            {"count", item.second.count},
            {"last_turn", item.second.last_turn},
        });
    }
    std::string dumped = state.dump();
    if (runtime.interest_record_offset != 0 && runtime.interest_record_capacity >= dumped.size()) {
        dumped.resize(runtime.interest_record_capacity, ' ');
        FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
        if (!raw) throw std::runtime_error("cannot open model for interest memory update");
        std::unique_ptr<FILE, file_closer> f(raw);
        const auto digest = hash_sha256(dumped.data(), dumped.size());
        if (!write_exact(f.get(), runtime.interest_record_offset + 40, digest.data(), digest.size()) ||
            !write_exact(f.get(), runtime.interest_record_offset + REC_HDR_SIZE, dumped.data(), dumped.size())) {
            throw std::runtime_error("cannot update fixed interest memory record");
        }
        if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush interest memory");
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        return;
    }
    append_record(runtime.model_path, "vstrx-interest", std::vector<uint8_t>(dumped.begin(), dumped.end()));
}

struct memory_fact {
    bool present = false;
    bool explicit_memory = false;
    std::string fact;
    std::vector<std::string> terms;
};

memory_fact extract_memory_fact(const std::string & user_text) {
    memory_fact out;
    const std::string lower = lower_ascii(user_text);
    static const char * markers[] = {
        "remember that", "remember this", "recuerda que", "recorda que", "no olvides que", "don't forget that",
        "i like", "i love", "i prefer", "i use", "i work with", "i work on",
        "my name is", "me llamo", "mi nombre es", "my editor is", "my favorite", "my favourite", "my project is",
        "my best friend", "my dog", "my cat", "my pet", "is named", "se llama", "i work as", "my job is",
        "my lucky", "my access", "my code", "my codename", "my project codename", "access code is", "my secret", "i have a dog", "i have a cat", "trabajo como", "mi perro", "mi gato", "mi mejor amig",
        "me gusta", "me encanta", "prefiero", "uso", "soy ", "trabajo con", "trabajo en", "mi editor es", "mi favorit",
        // identity, location, relations, negative preferences - human memory keeps these too
        "i am a", "i'm a", "im a ", "i am an", "i'm an", "i live in", "i'm from", "im from", "i grew up",
        "i hate", "i dislike", "can't stand", "cant stand", "my birthday", "i was born", "my wife", "my husband",
        "my girlfriend", "my boyfriend", "my partner", "my hobby", "my son", "my daughter", "my brother",
        "my sister", "my mom", "my dad", "my team", "my car", "i play", "i study",
        "vivo en", "soy de", "odio", "no soporto", "mi cumpleanos", "mi esposa", "mi esposo", "mi hijo",
        "mi hija", "mi hermano", "mi hermana", "mi mama", "mi papa", "mi equipo", "estudio",
        // spanish noun-first forms: "mi comida favorita" never contains the contiguous "mi favorit"
        " favorita", " favorito", " preferida", " preferido", "favorita es", "favorito es",
    };
    static const char * explicit_markers[] = {
        "remember that", "remember this", "recuerda que", "recorda que", "no olvides que", "don't forget that",
    };
    size_t best = std::string::npos;
    size_t best_len = 0;
    bool is_explicit = false;
    for (const char * marker : markers) {
        const size_t pos = lower.find(marker);
        if (pos == std::string::npos) continue;
        if (best == std::string::npos || pos < best) {
            best = pos;
            best_len = strlen(marker);
            is_explicit = false;
            for (const char * xm : explicit_markers) {
                if (strcmp(marker, xm) == 0) { is_explicit = true; break; }
            }
        }
    }
    if (best == std::string::npos) return out;
    if (!is_explicit) {
        const bool interrogative = user_text.find('?') != std::string::npos ||
            lower.rfind("what", 0) == 0 || lower.rfind("que ", 0) == 0 || lower.rfind("cual", 0) == 0 ||
            lower.rfind("who", 0) == 0 || lower.rfind("cuando", 0) == 0 || lower.rfind("when", 0) == 0 ||
            lower.rfind("how", 0) == 0 || lower.rfind("como", 0) == 0 || lower.rfind("why", 0) == 0;
        if (interrogative) return out;
    }
    // spanish noun-first markers ("mi comida favorita es...") put the topic before the
    // marker; rewind one word so the topic term survives in the extracted fact.
    size_t fact_start = best + best_len;
    {
        const std::string matched = lower.substr(best, best_len);
        if (matched.find("favorit") != std::string::npos || matched.find("preferid") != std::string::npos) {
            size_t ws = lower.rfind(' ', best > 0 ? best - 1 : 0);
            if (best > 0 && ws != std::string::npos && ws < best - 1) {
                const std::string prior = lower.substr(ws + 1, best - ws - 1);
                if (prior.size() >= 3 && prior != "mi" && prior != "el" && prior != "la" && prior != "un" && prior != "una") {
                    fact_start = ws + 1;
                }
            }
        }
    }
    std::string fact = user_text.substr(fact_start);
    const size_t punct = fact.find_first_of("\n.!?");
    if (punct != std::string::npos) fact.resize(punct);
    fact = fact.size() > 220 ? fact.substr(0, 220) : fact;
    auto terms = interest_terms(fact, 4);
    // digit sequences are valid memory content (lucky numbers, ages, dates) but
    // interest_terms keeps alphabetic tokens of length 4+
    {
        std::string cur;
        for (char ch : fact) {
            if (std::isdigit((unsigned char)ch)) cur.push_back(ch);
            else {
                if (cur.size() >= 2) {
                    bool have = false;
                    for (const auto & t : terms) if (t == cur) { have = true; break; }
                    if (!have) terms.push_back(cur);
                }
                cur.clear();
            }
        }
        if (cur.size() >= 2) {
            bool have = false;
            for (const auto & t : terms) if (t == cur) { have = true; break; }
            if (!have) terms.push_back(cur);
        }
    }
    if (terms.empty()) return out;
    out.present = true;
    out.explicit_memory = is_explicit;
    out.fact = fact;
    out.terms = terms;
    return out;
}

bool possible_personal_content(const std::string & user_text) {
    const std::string lower = " " + lower_ascii(user_text) + " ";
    static const char * markers[] = {
        " i ", " i'm ", " im ", " my ", " me ", " mine ", " yo ", " mi ", " mis ", " soy ", " conmigo",
    };
    for (const char * marker : markers) {
        if (lower.find(marker) != std::string::npos) return true;
    }
    return false;
}

const char * default_memory_system =
    "You are the memory encoder of a self-modifying model. Analyze only the latest user message. "
    "Decide whether it contains a durable personal fact about the user worth remembering. "
    "Memories include: preferences, likes and dislikes, identity and biographical details (where they grew up, "
    "where they live, their work, their language), relationships, projects, habits, constraints, and possessions. "
    "Small talk, questions, and one-off requests are not memories. "
    "Examples: 'Me crie en Montevideo' -> remember true with terms montevideo. "
    "'I use vim for everything' -> remember true with terms vim. 'Hello how are you' -> remember false. "
    "Return exactly one JSON object and no prose, no code fence: "
    "{\"remember\":false} or "
    "{\"remember\":true,\"terms\":[\"exact-token\"],\"fact\":\"short restated fact\",\"importance\":0.8}. "
    "Use 1-4 exact lowercase English tokenizer terms that would trigger this memory when the topic appears again.";

json model_memory_extraction(const std::function<json(const json &)> & probe_model,
                             const json & op,
                             const std::string & user_text) {
    json body = json::object();
    body["messages"] = json::array();
    body["messages"].push_back({
        {"role", "system"},
        {"content", json_string(op, "memory_system", default_memory_system)}
    });
    body["messages"].push_back({{"role", "user"}, {"content", user_text}});
    body["max_tokens"] = 160;
    body["n_predict"] = 160;
    const json response = probe_model(body);
    if (!response.contains("choices")) return json();
    const std::string content = response.at("choices").at(0).at("message").at("content").get<std::string>();
    const json extracted = extract_inner_json(content);
    if (extracted.is_discarded() || extracted.is_null()) return json();
    if (!json_bool(extracted, "remember", false)) return json();
    std::vector<std::string> terms = json_strings(extracted, "terms");
    if (terms.empty()) return json();
    while (terms.size() > 4) terms.pop_back();
    json plan = json::object();
    plan["mutate"] = true;
    plan["domain"] = "memory-" + terms.front();
    plan["terms"] = json::array();
    for (const std::string & term : terms) plan["terms"].push_back(term);
    const double importance = std::clamp(json_number(extracted, "importance", 0.6), 0.2, 1.0);
    plan["alpha"] = 0.004 + importance * 0.014;
    std::string rationale = "user memory write: " + json_string(extracted, "fact", user_text.substr(0, 120));
    if (rationale.size() > 170) rationale.resize(170);
    plan["rationale"] = rationale;
    return plan;
}

json memory_adaptation_plan(const memory_fact & fact) {
    json plan = json::object();
    plan["mutate"] = true;
    plan["domain"] = "memory-" + fact.terms.front();
    plan["terms"] = json::array();
    for (const std::string & term : fact.terms) plan["terms"].push_back(term);
    plan["alpha"] = fact.explicit_memory ? 0.015 : 0.008;
    std::string rationale = "user memory write: " + fact.fact;
    if (rationale.size() > 170) rationale.resize(170);
    plan["rationale"] = rationale;
    return plan;
}

void update_interests(vstrx_runtime & runtime, const std::string & user_text) {
    ++runtime.plastic_turn;
    const auto terms = interest_terms(user_text);
    for (const std::string & term : terms) {
        auto & info = runtime.interests[term];
        ++info.count;
        info.last_turn = runtime.plastic_turn;
    }
    bool has_live_plasticity = runtime.structure_generations != 0;
    for (const auto & adaptation : runtime.adaptation_records) {
        if (adaptation.active) {
            has_live_plasticity = true;
            break;
        }
    }
    if (!terms.empty() || has_live_plasticity) append_interest_state(runtime);
}

json implicit_adaptation_plan(vstrx_runtime & runtime, const json & mutation_cfg) {
    const uint64_t threshold = uint64_t(json_number(mutation_cfg, "repeat_threshold", 2));
    const uint64_t max_domain = uint64_t(json_number(mutation_cfg, "max_domain_adaptations", 3));
    struct candidate {
        std::string term;
        vstrx_interest info;
    };
    std::vector<candidate> candidates;
    for (const auto & item : runtime.interests) {
        if (item.second.count >= threshold && item.second.last_turn == runtime.plastic_turn) {
            candidates.push_back({item.first, item.second});
        }
    }
    std::sort(candidates.begin(), candidates.end(), [](const candidate & a, const candidate & b) {
        if (a.info.count != b.info.count) return a.info.count > b.info.count;
        return a.info.last_turn > b.info.last_turn;
    });
    if (candidates.empty()) return json();

    std::vector<std::string> terms;
    for (const auto & item : candidates) {
        terms.push_back(item.term);
        if (terms.size() >= 3) break;
    }
    const std::string domain = terms.front();
    if (runtime.adaptations[domain] >= max_domain) return json();

    const double alpha_min = json_number(mutation_cfg, "alpha_min", 0.002);
    const double alpha_max = json_number(mutation_cfg, "alpha_max", 0.03);
    const double repeat_boost = std::min<double>(0.006, 0.002 * double(candidates.front().info.count - threshold));
    json plan = json::object();
    plan["mutate"] = true;
    plan["domain"] = domain;
    plan["terms"] = terms;
    plan["alpha"] = std::clamp(0.004 + repeat_boost, alpha_min, alpha_max);
    plan["rationale"] = "repeated implicit user interest";
    return plan;
}

std::vector<int64_t> json_i64s(const json & j, const std::string & key) {
    std::vector<int64_t> out;
    if (!j.contains(key) || !j.at(key).is_array()) return out;
    for (const auto & item : j.at(key)) {
        if (item.is_number_integer()) out.push_back(item.get<int64_t>());
    }
    return out;
}

void restore_adaptation(vstrx_runtime & runtime, vstrx_adaptation_state & adaptation, uint64_t idle_turns, const std::string & reason = "inactive adaptation pruned with byte-exact backup restoration") {
    const auto tensor = find_tensor(runtime.model_path, adaptation.tensor);
    if (adaptation.rows.empty() || adaptation.backup.size() != adaptation.rows.size() * tensor.row_bytes) {
        throw std::runtime_error("invalid adaptation backup geometry");
    }
    FILE * raw = fopen(runtime.model_path.string().c_str(), "r+b");
    if (!raw) throw std::runtime_error("cannot open model for synaptic pruning");
    std::unique_ptr<FILE, file_closer> f(raw);
    std::vector<uint8_t> current(adaptation.backup.size());
    std::vector<uint8_t> row(tensor.row_bytes);
    for (size_t idx = 0; idx < adaptation.rows.size(); ++idx) {
        const uint64_t offset = tensor.data_offset + uint64_t(adaptation.rows[idx]) * tensor.row_bytes;
        if (!read_exact(f.get(), offset, row.data(), row.size())) throw std::runtime_error("cannot read rows before pruning");
        std::copy(row.begin(), row.end(), current.begin() + idx * tensor.row_bytes);
    }
    try {
        for (size_t idx = 0; idx < adaptation.rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(adaptation.rows[idx]) * tensor.row_bytes;
            if (!write_exact(f.get(), offset, adaptation.backup.data() + idx * tensor.row_bytes, tensor.row_bytes)) {
                throw std::runtime_error("cannot prune tensor row");
            }
        }
        if (fflush(f.get()) != 0) throw std::runtime_error("cannot flush synaptic pruning");
#if defined(_WIN32)
        _commit(_fileno(f.get()));
#else
        fsync(fileno(f.get()));
#endif
        std::vector<uint8_t> verify(tensor.row_bytes);
        for (size_t idx = 0; idx < adaptation.rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(adaptation.rows[idx]) * tensor.row_bytes;
            if (!read_exact(f.get(), offset, verify.data(), verify.size()) ||
                !std::equal(verify.begin(), verify.end(), adaptation.backup.begin() + idx * tensor.row_bytes)) {
                throw std::runtime_error("synaptic pruning verification failed");
            }
        }
    } catch (...) {
        for (size_t idx = 0; idx < adaptation.rows.size(); ++idx) {
            const uint64_t offset = tensor.data_offset + uint64_t(adaptation.rows[idx]) * tensor.row_bytes;
            write_exact(f.get(), offset, current.data() + idx * tensor.row_bytes, tensor.row_bytes);
        }
        fflush(f.get());
        throw;
    }

    json record = json::object();
    record["format"] = "vstrx.prune.v0";
    record["mutation_id"] = adaptation.id;
    record["domain"] = adaptation.domain;
    record["idle_turns"] = idle_turns;
    record["reason"] = reason;
    const std::string dumped = record.dump();
    append_record(runtime.model_path, "vstrx-prune", std::vector<uint8_t>(dumped.begin(), dumped.end()));
    adaptation.active = false;
    if (runtime.adaptations[adaptation.domain] > 0) --runtime.adaptations[adaptation.domain];
}

std::string prune_inactive_adaptations(vstrx_runtime & runtime, const json & mutation_cfg) {
    const uint64_t prune_after = uint64_t(json_number(mutation_cfg, "prune_after_turns", 6));
    if (prune_after == 0) return "";
    for (size_t pos = runtime.adaptation_records.size(); pos-- > 0;) {
        auto & adaptation = runtime.adaptation_records[pos];
        if (!adaptation.active) continue;
        bool blocked_by_newer_overlap = false;
        for (size_t newer = pos + 1; newer < runtime.adaptation_records.size() && !blocked_by_newer_overlap; ++newer) {
            const auto & other = runtime.adaptation_records[newer];
            if (!other.active || other.tensor != adaptation.tensor) continue;
            for (const int64_t row : adaptation.rows) {
                if (std::find(other.rows.begin(), other.rows.end(), row) != other.rows.end()) {
                    blocked_by_newer_overlap = true;
                    break;
                }
            }
        }
        if (blocked_by_newer_overlap) continue;
        uint64_t last_seen = 0;
        std::vector<std::string> usage_terms = adaptation.terms;
        if (!adaptation.domain.empty()) {
            usage_terms.push_back(adaptation.domain);
            size_t start = 0;
            while (start <= adaptation.domain.size()) {
                const size_t dash = adaptation.domain.find('-', start);
                const std::string part = adaptation.domain.substr(start, dash == std::string::npos ? std::string::npos : dash - start);
                if (!part.empty()) usage_terms.push_back(part);
                if (dash == std::string::npos) break;
                start = dash + 1;
            }
        }
        for (const std::string & term : usage_terms) {
            const auto found = runtime.interests.find(term);
            if (found != runtime.interests.end()) last_seen = std::max(last_seen, found->second.last_turn);
        }
        const uint64_t idle = last_seen == 0 || runtime.plastic_turn < last_seen ? runtime.plastic_turn : runtime.plastic_turn - last_seen;
        if (idle < prune_after) continue;
        restore_adaptation(runtime, adaptation, idle);
        return adaptation.id;
    }
    return "";
}

void refresh_shared_state(vstrx_runtime & runtime) {
    std::unique_ptr<FILE, file_closer> f(fopen(runtime.model_path.string().c_str(), "rb"));
    if (!f) throw std::runtime_error("cannot refresh Visitor memory");
    const auto records = read_records(f.get(), {"vstrx-interest", "vstrx-structure", "vstrx-mutation", "vstrx-prune", "vstrx-wiring", "vstrx-calib"});
    runtime.structure_generations = 0;
    runtime.structure_last_turn = 0;
    runtime.structure_growth_per_layer = 0;
    runtime.structure_output_fraction = 0;
    runtime.structure_consolidations = 0;
    runtime.structure_wiring_turn = 0;
    runtime.structure_calibrated_turn = 0;
    runtime.structure_neutral_baseline = json::array();
    runtime.structure_trigger_terms.clear();
    runtime.adaptations.clear();
    runtime.adaptation_records.clear();
    std::set<std::string> pruned_ids;
    for (const auto & rec : records) {
        if (rec.type != "vstrx-prune") continue;
        const json prune = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
        if (!prune.is_discarded()) pruned_ids.insert(json_string(prune, "mutation_id"));
    }
    for (const auto & rec : records) {
        if (rec.type == "vstrx-interest") {
            runtime.interest_record_offset = rec.offset;
            runtime.interest_record_capacity = rec.payload.size();
            const json state = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (state.is_discarded() || json_string(state, "format") != "vstrx.interest.v0") continue;
            const uint64_t state_turn = uint64_t(json_number(state, "turn", 0));
            if (state_turn < runtime.plastic_turn) continue;
            runtime.plastic_turn = state_turn;
            runtime.last_mutation_turn = uint64_t(json_number(state, "last_mutation_turn", runtime.last_mutation_turn));
            runtime.structure_output_fraction = json_number(state, "structure_output_fraction", runtime.structure_output_fraction);
            runtime.structure_consolidations = uint64_t(json_number(state, "structure_consolidations", runtime.structure_consolidations));
            runtime.memory_block_start = uint64_t(json_number(state, "memory_block_start", runtime.memory_block_start));
            runtime.memory_slots_total = uint64_t(json_number(state, "memory_slots_total", runtime.memory_slots_total));
            runtime.memory_slots_used = uint64_t(json_number(state, "memory_slots_used", runtime.memory_slots_used));
            if (state.contains("memory_fact_key_vectors") && state.at("memory_fact_key_vectors").is_array()) {
                runtime.memory_fact_key_vectors.clear();
                for (const auto & row : state.at("memory_fact_key_vectors")) {
                    if (!row.is_array()) continue;
                    std::vector<float> kv;
                    for (const auto & x : row) if (x.is_number()) kv.push_back(float(x.get<double>()));
                    if (!kv.empty()) runtime.memory_fact_key_vectors.push_back(std::move(kv));
                }
            }
            if (state.contains("memory_user_key_cached") && state.at("memory_user_key_cached").is_array()) {
                runtime.memory_user_key_cached.clear();
                for (const auto & x : state.at("memory_user_key_cached")) runtime.memory_user_key_cached.push_back(x.get<float>());
            }
            if (state.contains("memory_fact_topic_vectors") && state.at("memory_fact_topic_vectors").is_array()) {
                runtime.memory_fact_topic_vectors.clear();
                for (const auto & row : state.at("memory_fact_topic_vectors")) {
                    if (!row.is_array()) continue;
                    std::vector<float> tv;
                    for (const auto & x : row) if (x.is_number()) tv.push_back(float(x.get<double>()));
                    if (!tv.empty()) runtime.memory_fact_topic_vectors.push_back(std::move(tv));
                }
            }
            if (state.contains("memory_fact_keys") && state.at("memory_fact_keys").is_array()) {
                runtime.memory_fact_keys = json_strings(state, "memory_fact_keys");
            }
            runtime.memory_fact_values.clear();
            if (state.contains("memory_fact_values") && state.at("memory_fact_values").is_array()) {
                runtime.memory_fact_values = json_strings(state, "memory_fact_values");
            }
            runtime.memory_fact_slots.clear();
            if (state.contains("memory_fact_slots") && state.at("memory_fact_slots").is_array()) {
                for (const auto & v : state.at("memory_fact_slots")) {
                    if (v.is_number()) runtime.memory_fact_slots.push_back(v.get<uint64_t>());
                }
            }
            runtime.memory_fact_strength.clear();
            if (state.contains("memory_fact_strength") && state.at("memory_fact_strength").is_array()) {
                for (const auto & v : state.at("memory_fact_strength")) {
                    if (v.is_number()) runtime.memory_fact_strength.push_back(v.get<double>());
                }
            }
            while (runtime.memory_fact_strength.size() < runtime.memory_fact_keys.size()) {
                runtime.memory_fact_strength.push_back(1.0);
            }
            runtime.memory_fact_texts.clear();
            if (state.contains("memory_fact_texts") && state.at("memory_fact_texts").is_array()) {
                runtime.memory_fact_texts = json_strings(state, "memory_fact_texts");
            }
            while (runtime.memory_fact_texts.size() < runtime.memory_fact_keys.size()) {
                runtime.memory_fact_texts.push_back("");
            }
            runtime.memory_verify_cursor = uint64_t(json_number(state, "memory_verify_cursor", 0));
            runtime.interests.clear();
            if (state.contains("interests") && state.at("interests").is_array()) {
                for (const auto & item : state.at("interests")) {
                    const std::string term = json_string(item, "term");
                    if (term.empty()) continue;
                    runtime.interests[term] = {
                        uint64_t(json_number(item, "count", 0)),
                        uint64_t(json_number(item, "last_turn", 0)),
                    };
                }
            }
        } else if (rec.type == "vstrx-structure") {
            const json structure = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (!structure.is_discarded() && json_string(structure, "format") == "vstrx.structure.v0" &&
                json_string(structure, "kind") == "feed_forward_neuron_growth") {
                ++runtime.structure_generations;
                runtime.structure_last_turn = std::max<uint64_t>(runtime.structure_last_turn, uint64_t(json_number(structure, "turn", 0)));
                runtime.structure_growth_per_layer = uint64_t(json_number(structure, "growth_per_layer", runtime.structure_growth_per_layer));
                runtime.structure_trigger_terms = json_strings(structure, "trigger_terms");
            }
        } else if (rec.type == "vstrx-wiring") {
            const json wiring = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (!wiring.is_discarded()) {
                runtime.structure_wiring_turn = std::max<uint64_t>(runtime.structure_wiring_turn, uint64_t(json_number(wiring, "turn", 0)));
                runtime.structure_neutral_baseline = wiring.value("neutral_baseline", json::array());
            }
        } else if (rec.type == "vstrx-calib") {
            const json calibration = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (!calibration.is_discarded()) runtime.structure_calibrated_turn = std::max<uint64_t>(runtime.structure_calibrated_turn, uint64_t(json_number(calibration, "wiring_turn", 0)));
        } else if (rec.type == "vstrx-mutation") {
            const json mutation = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (mutation.is_discarded()) continue;
            vstrx_adaptation_state adaptation;
            adaptation.id = json_string(mutation, "id");
            adaptation.domain = json_string(mutation, "domain");
            adaptation.tensor = json_string(mutation, "tensor");
            adaptation.rows = json_i64s(mutation, "rows");
            adaptation.terms = json_strings(mutation, "terms");
            adaptation.active = !adaptation.id.empty() && pruned_ids.count(adaptation.id) == 0;
            adaptation.operation_turn = uint64_t(json_number(mutation, "operation_turn", 0));
            const std::string backup_b64 = json_string(mutation, "backup_b64");
            if (!backup_b64.empty()) {
                const std::string decoded = base64::decode(backup_b64);
                adaptation.backup.assign(decoded.begin(), decoded.end());
            }
            runtime.adaptation_records.push_back(std::move(adaptation));
            const std::string domain = runtime.adaptation_records.back().domain;
            if (!domain.empty() && runtime.adaptation_records.back().active) ++runtime.adaptations[domain];
        }
    }
}

} // namespace

// closed-loop memory verification: probe each live fact in its calibrated frame and
// adjust output strength toward a target band. weak memories are strengthened,
// leaking memories are damped. runs at load time, where the freshly loaded model
// reflects the file exactly, so the measurements are valid unlike in-session probes.
uint64_t verify_memory_at_load(vstrx_runtime & runtime,
                               const std::function<json(const json &)> & probe_model,
                               uint64_t max_facts,
                               std::string & error) {
    if (probe_model == nullptr) return 0;
    uint64_t verified = 0;
    try {
        // load() restores only a subset of the memory state; pull the full fact
        // bookkeeping (slots, values, strengths) before measuring anything.
        refresh_shared_state(runtime);
        // collect live fact indices
        std::vector<size_t> live;
        for (size_t fi = 0; fi < runtime.memory_fact_keys.size(); ++fi) {
            if (!runtime.memory_fact_keys[fi].empty() && fi < runtime.memory_fact_slots.size()) live.push_back(fi);
        }
        if (live.empty()) return 0;
        // round-robin window so every fact is verified across successive loads
        const size_t start = size_t(runtime.memory_verify_cursor % live.size());
        auto gen_probe = [&probe_model](const std::string & prompt, int n) {
            json body = json::object();
            body["messages"] = json::array({{{"role", "user"}, {"content", prompt}}});
            body["temperature"] = 0;
            body["max_tokens"] = n;
            body["n_predict"] = n;
            body["stream"] = false;
            body["fresh_model"] = true;
            body["hold_fresh"] = true;
            body["raw_prompt"] = true;
            try {
                const json response = probe_model(body);
                return response.at("choices").at(0).at("message").at("content").get<std::string>();
            } catch (...) {
                return std::string();
            }
        };
        for (size_t k = 0; k < live.size() && verified < max_facts; ++k) {
            const size_t fi = live[(start + k) % live.size()];
            const std::string key = runtime.memory_fact_keys[fi];
            const std::string value = fi < runtime.memory_fact_values.size() ? runtime.memory_fact_values[fi] : "";
            if (value.empty()) continue;
            // build the positive frame from topic terms (key parts minus the value and filler)
            std::vector<std::string> topic_parts;
            for (const auto & part : split_fact_key(key)) {
                if (lowercase_ascii(part) == lowercase_ascii(value)) continue;
                if (memory_is_nonvalue(part)) continue;
                topic_parts.push_back(part);
            }
            std::string topic;
            for (const auto & p : topic_parts) { if (!topic.empty()) topic += " "; topic += p; }
            const std::string lvalue = lowercase_ascii(value);
            std::string frame;
            // best frame: reconstruct the original statement with the value removed,
            // since the keys were written from exactly that activation context
            const std::string ftext = fi < runtime.memory_fact_texts.size() ? runtime.memory_fact_texts[fi] : "";
            if (!ftext.empty()) {
                std::string lf = lowercase_ascii(ftext);
                const size_t vpos = lf.find(lvalue);
                std::string prefix = vpos != std::string::npos ? ftext.substr(0, vpos) : ftext;
                // trim trailing whitespace; the completion continues where the value was
                while (!prefix.empty() && prefix.back() == ' ') prefix.pop_back();
                if (prefix.size() >= 8) frame = prefix;
            }
            if (frame.empty() && !topic.empty()) {
                frame = "Question: What is the user's favorite " + topic + "? Answer: The user's favorite " + topic + " is";
            }
            if (frame.empty()) {
                frame = "Something important to the user is";
            }
            const std::string pos_out = lowercase_ascii(gen_probe(frame, 10));
            const bool positive_hit = pos_out.find(lvalue) != std::string::npos;
            // the leak probe only matters when the memory surfaces in its own frame;
            // skipping it otherwise halves the verification cost for weak memories
            bool negative_leak = false;
            if (positive_hit) {
                const std::string neg_out = lowercase_ascii(gen_probe("The capital of France is", 8));
                negative_leak = neg_out.find(lvalue) != std::string::npos;
            }
            double cur = fi < runtime.memory_fact_strength.size() ? runtime.memory_fact_strength[fi] : 1.0;
            double factor = 1.0;
            const char * action = "stable";
            double strength_ceiling = 3.0;
            if (const char * env_cap = getenv("VSTRX_VERIFY_STRENGTH_CAP")) {
                try { strength_ceiling = std::stod(env_cap); } catch (...) {}
            }
            if (!positive_hit && cur < strength_ceiling) {
                factor = std::min(1.3, strength_ceiling / cur);
                action = "strengthen";
            } else if (positive_hit && negative_leak && cur > 0.4) {
                factor = std::max(0.75, 0.4 / cur);
                action = "dampen";
            }
            if (factor != 1.0) {
                reinforce_memory_slots(runtime, runtime.memory_fact_slots[fi], 8, factor);
                if (fi < runtime.memory_fact_strength.size()) runtime.memory_fact_strength[fi] = cur * factor;
                cur = cur * factor;
            }
            json record = json::object();
            record["format"] = "vstrx.memory-verify.v0";
            record["fact_key"] = key;
            record["positive_hit"] = positive_hit;
            record["negative_leak"] = negative_leak;
            record["action"] = action;
            record["factor"] = factor;
            record["strength"] = cur;
            record["slot_start"] = runtime.memory_fact_slots[fi];
            const std::string dumped = record.dump();
            append_record(runtime.model_path, "vstrx-memory", std::vector<uint8_t>(dumped.begin(), dumped.end()));
            ++verified;
        }
        if (!live.empty()) {
            runtime.memory_verify_cursor = uint64_t((start + std::min(verified, (uint64_t) live.size())) % live.size());
        }
        if (verified > 0) append_interest_state(runtime);
    } catch (const std::exception & e) {
        error = e.what();
    }
    return verified;
}

bool vstrx_runtime::pregrow_memory(uint64_t block, std::string & error) {
    try {
        if (memory_slots_total > 0) return false;
        const auto gate0 = find_tensor(model_path, "blk.0.ffn_gate.weight");
        const uint64_t width = uint64_t(gate0.rows);
        memory_block_start = width;
        grow_feed_forward_neurons(*this, block, {});
        zero_ffn_rows(*this, width, block);
        memory_slots_total = block;
        memory_slots_used = 0;
        append_interest_state(*this);
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        memory_block_start = 0;
        memory_slots_total = 0;
        memory_slots_used = 0;
        return false;
    }
}

bool vstrx_runtime::load(const std::string & path, std::string & error) {
    try {
        model_path = std::filesystem::absolute(path);
        std::unique_ptr<FILE, file_closer> f(fopen(model_path.string().c_str(), "rb"));
        if (!f) throw std::runtime_error("cannot open model file");
        const auto records = read_records(f.get(), {"vstrx", "vstrx-interest", "vstrx-mutation", "vstrx-prune", "vstrx-structure", "vstrx-wiring", "vstrx-calib"});
        const auto it = std::find_if(records.rbegin(), records.rend(), [](const visitor_record & rec) {
            return rec.type == "vstrx";
        });
        if (it == records.rend()) return false;
        program = parse_json_no_throw(std::string(reinterpret_cast<const char *>(it->payload.data()), it->payload.size()));
        if (program.is_discarded() || json_string(program, "format") != "vstrx.program.v0") {
            throw std::runtime_error("invalid vstrx program");
        }
        std::set<std::string> pruned_ids;
        for (const auto & rec : records) {
            if (rec.type != "vstrx-prune") continue;
            const json prune = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
            if (!prune.is_discarded()) pruned_ids.insert(json_string(prune, "mutation_id"));
        }
        for (const auto & rec : records) {
            if (rec.type == "vstrx-interest") {
                interest_record_offset = rec.offset;
                interest_record_capacity = rec.payload.size();
                const json state = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
                if (state.is_discarded() || json_string(state, "format") != "vstrx.interest.v0") continue;
                const uint64_t state_turn = uint64_t(json_number(state, "turn", 0));
                if (state_turn < plastic_turn) continue;
                plastic_turn = state_turn;
                last_mutation_turn = uint64_t(json_number(state, "last_mutation_turn", last_mutation_turn));
                structure_output_fraction = json_number(state, "structure_output_fraction", structure_output_fraction);
                structure_consolidations = uint64_t(json_number(state, "structure_consolidations", structure_consolidations));
                memory_block_start = uint64_t(json_number(state, "memory_block_start", memory_block_start));
                memory_slots_total = uint64_t(json_number(state, "memory_slots_total", memory_slots_total));
                memory_slots_used = uint64_t(json_number(state, "memory_slots_used", memory_slots_used));
                if (state.contains("memory_fact_keys") && state.at("memory_fact_keys").is_array()) {
                    memory_fact_keys = json_strings(state, "memory_fact_keys");
                }
                interests.clear();
                if (state.contains("interests") && state.at("interests").is_array()) {
                    for (const auto & item : state.at("interests")) {
                        const std::string term = json_string(item, "term");
                        if (term.empty()) continue;
                        interests[term] = {
                            uint64_t(json_number(item, "count", 0)),
                            uint64_t(json_number(item, "last_turn", 0)),
                        };
                    }
                }
            } else if (rec.type == "vstrx-structure") {
                const json structure = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
                if (!structure.is_discarded() && json_string(structure, "format") == "vstrx.structure.v0" &&
                    json_string(structure, "kind") == "feed_forward_neuron_growth") {
                    ++structure_generations;
                    structure_last_turn = std::max<uint64_t>(structure_last_turn, uint64_t(json_number(structure, "turn", 0)));
                    structure_growth_per_layer = uint64_t(json_number(structure, "growth_per_layer", structure_growth_per_layer));
                    structure_trigger_terms = json_strings(structure, "trigger_terms");
                }
            } else if (rec.type == "vstrx-wiring") {
                const json wiring = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
                if (!wiring.is_discarded()) {
                    structure_wiring_turn = std::max<uint64_t>(structure_wiring_turn, uint64_t(json_number(wiring, "turn", 0)));
                    structure_neutral_baseline = wiring.value("neutral_baseline", json::array());
                }
            } else if (rec.type == "vstrx-calib") {
                const json calibration = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
                if (!calibration.is_discarded()) structure_calibrated_turn = std::max<uint64_t>(structure_calibrated_turn, uint64_t(json_number(calibration, "wiring_turn", 0)));
            } else if (rec.type == "vstrx-mutation") {
                const json mutation = parse_json_no_throw(std::string(reinterpret_cast<const char *>(rec.payload.data()), rec.payload.size()));
                if (mutation.is_discarded()) continue;
                vstrx_adaptation_state adaptation;
                adaptation.id = json_string(mutation, "id");
                adaptation.domain = json_string(mutation, "domain");
                adaptation.tensor = json_string(mutation, "tensor");
                adaptation.rows = json_i64s(mutation, "rows");
                adaptation.terms = json_strings(mutation, "terms");
                adaptation.active = !adaptation.id.empty() && pruned_ids.count(adaptation.id) == 0;
                adaptation.operation_turn = uint64_t(json_number(mutation, "operation_turn", 0));
                const std::string backup_b64 = json_string(mutation, "backup_b64");
                if (!backup_b64.empty()) {
                    const std::string decoded = base64::decode(backup_b64);
                    adaptation.backup.assign(decoded.begin(), decoded.end());
                }
                adaptation_records.push_back(std::move(adaptation));
                const std::string domain = adaptation_records.back().domain;
                if (!domain.empty() && adaptation_records.back().active) ++adaptations[domain];
            }
        }
        return true;
    } catch (const std::exception & e) {
        error = e.what();
        return false;
    }
}

vstrx_result vstrx_runtime::post_turn(const std::string & user_text,
                                    const std::function<json(const json &)> & probe_model,
                                    const std::function<bool()> & stop_model,
                                    const std::function<bool()> & restart_model,
                                    bool generation_repetitive,
                                    std::string & error) {
    vstrx_result out;
    out.active = true;
    if (getenv("VSHIM_NO_PLASTICITY") != nullptr) {
        out.message = "plasticity bypassed";
        return out;
    }
    try {
        const bool timing = getenv("VSHIM_DEBUG") != nullptr;
        const auto t0 = std::chrono::steady_clock::now();
        auto lap = [&]() {
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - t0).count();
            return ms;
        };
        const auto ops = program.value("ops", json::array());
        if (!ops.is_array() || ops.empty()) {
            out.message = "vstrx program has no ops";
            return out;
        }
        const json & op = ops.at(0);
        model_file_lock write_lock(model_path);
        refresh_shared_state(*this);
        update_interests(*this, user_text);
        if (timing) fprintf(stderr, "[vstrx timing interests %.0fms]\n", lap());
        const json mutation_cfg = op.value("mutation", json::object());
        const json structure_cfg = op.value("structure", json::object());
        if (structural_reload_required) {
            out.message = "vstrx structural plasticity requires a model reload; skipping further plasticity in this process";
            return out;
        }
        if (calibrate_unchecked_wiring(*this, structure_cfg, probe_model, out)) return out;
        if (generation_repetitive) {
            if (structure_growth_per_layer != 0 && structure_output_fraction > 0.00001) {
                const double current = structure_output_fraction;
                const double factor = std::clamp(json_number(structure_cfg, "repair_factor", 0.25), 0.01, 0.9);
                const double target = current * factor;
                scale_grown_neuron_outputs(*this, structure_growth_per_layer, factor);
                structure_output_fraction = target;
                append_interest_state(*this);
                json record;
                record["action"] = "dampen-grown-neurons";
                record["reason"] = "cyclic low-entropy generation detected";
                record["turn"] = plastic_turn;
                record["previous_fraction"] = current;
                record["output_fraction"] = target;
                record["factor"] = factor;
                record["trigger_terms"] = structure_trigger_terms;
                const std::string dumped = record.dump();
                append_record(model_path, "vstrx-repair", std::vector<uint8_t>(dumped.begin(), dumped.end()));
                out.mutated = true;
                out.message = "vstrx repaired repetitive generation by reducing grown-neuron output fraction to " + format_decimal(target);
            } else {
                out.message = "vstrx skipped plasticity after repetitive generation";
            }
            return out;
        }
        const bool pending_memory_write = possible_personal_content(user_text) && extract_memory_fact(user_text).present;
        // user-directed forgetting is explicit and outranks maintenance pruning:
        // if pruning runs first it returns early and the forget never executes.
        const bool reversal_requested = json_bool(op, "reversal_enabled", true) && adaptation_reversal_request(user_text);
        const std::string pruned_id = (pending_memory_write || reversal_requested) ? std::string() : prune_inactive_adaptations(*this, mutation_cfg);
        if (!pruned_id.empty()) {
            out.message = "vstrx pruned inactive adaptation " + pruned_id;
            return out;
        }
        const int cooldown = int(json_number(op, "cooldown_turns", 0));
        const bool in_cooldown = last_mutation_turn != 0 && plastic_turn - last_mutation_turn < uint64_t(cooldown);
        const bool explicit_structural_prune = structural_prune_request(user_text);
        const bool explicit_structural_growth = structural_growth_request(user_text);
        uint64_t structure_last_use = structure_last_turn;
        for (const std::string & term : structure_trigger_terms) {
            const auto interest = interests.find(term);
            if (interest != interests.end()) structure_last_use = std::max<uint64_t>(structure_last_use, interest->second.last_turn);
        }
        const uint64_t structural_idle = structure_last_use == 0 || plastic_turn < structure_last_use ? 0 : plastic_turn - structure_last_use;
        const uint64_t prune_after = uint64_t(json_number(structure_cfg, "prune_after_turns", 8));
        const bool automatic_structural_prune = prune_after != 0 && structural_idle >= prune_after && memory_slots_total == 0;
        const bool implicit_structural = implicit_structural_growth(*this, structure_cfg);
        const bool explicit_adaptation = explicit_adaptation_request(user_text);
        if (reversal_requested) {
            // user-directed memory forgetting is independent of adaptation reversal:
            // memory slots must be zeroed even when there are no adaptation records
            if (memory_slots_used > 0) {
                try {
                    auto forget_fact = extract_memory_fact(user_text);
                    std::vector<uint64_t> zeroed_slots;
                    std::vector<std::string> forgotten_fact_terms;
                    // a bare forget request often ends at the marker itself ("forget my best friend"),
                    // leaving the post-marker extraction empty; fall back to the content terms of the
                    // whole request so selective matching can still identify the target memory
                    if (!forget_fact.present || forget_fact.terms.empty()) {
                        memory_fact whole;
                        whole.present = true;
                        whole.terms = interest_terms(user_text, 4);
                        std::vector<std::string> filtered;
                        for (const auto & t : whole.terms) {
                            if (t == "forget" || t == "olvida" || t == "olvidar" || t == "borra" || t == "erase") continue;
                            filtered.push_back(t);
                        }
                        whole.terms = filtered;
                        if (!whole.terms.empty()) forget_fact = whole;
                    }
                    if (forget_fact.present && !forget_fact.terms.empty()) {
                        const std::string fkey = memory_fact_key(forget_fact.terms);
                        const std::string fvalue = select_memory_value_term(forget_fact.terms, user_text);
                        for (size_t fi = 0; fi < memory_fact_keys.size(); ++fi) {
                            if (memory_fact_keys[fi].empty() || fi >= memory_fact_slots.size()) continue;
                            // match exact keys, or the same value term: "forget my favorite drink"
                            // extracts different surface terms than the original fact but is
                            // about the same memory
                            bool match = memory_fact_keys[fi] == fkey;
                            if (!match && !fvalue.empty() && fi < memory_fact_values.size() && lower_ascii(memory_fact_values[fi]) == lower_ascii(fvalue)) match = true;
                            if (!match) {
                                // topic-term overlap: the forget request names a term stored in the key
                                for (const auto & t : forget_fact.terms) {
                                    if (t.size() < 4) continue;
                                    if (memory_fact_keys[fi].find(t) != std::string::npos) { match = true; break; }
                                }
                            }
                            if (!match) {
                                // the original statement is the richest matching signal: "forget my
                                // best friend" shares no key terms with the key "marco" but the stored
                                // text "my best friend is marco" contains both
                                if (fi < memory_fact_texts.size() && !memory_fact_texts[fi].empty()) {
                                    const std::string ltext = lowercase_ascii(memory_fact_texts[fi]);
                                    size_t overlap = 0;
                                    for (const auto & t : forget_fact.terms) {
                                        if (t.size() < 4) continue;
                                        if (ltext.find(t) != std::string::npos) ++overlap;
                                    }
                                    if (overlap >= 2) match = true;
                                }
                            }
                            if (match) {
                                zero_ffn_rows(*this, memory_fact_slots[fi], 8);
                                zeroed_slots.push_back(memory_fact_slots[fi]);
                                for (const auto & part : split_fact_key(memory_fact_keys[fi])) forgotten_fact_terms.push_back(part);
                                if (fi < memory_fact_values.size() && !memory_fact_values[fi].empty()) forgotten_fact_terms.push_back(memory_fact_values[fi]);
                                memory_fact_keys[fi].clear();
                                if (fi < memory_fact_values.size()) memory_fact_values[fi].clear();
                                // the fact's semantic directions must die with it: leftover key/topic
                                // vectors keep influencing generation and are a residual memory leak.
                                if (fi < memory_fact_key_vectors.size()) memory_fact_key_vectors[fi].clear();
                                if (fi < memory_fact_topic_vectors.size()) memory_fact_topic_vectors[fi].clear();
                                if (fi < memory_fact_strength.size()) memory_fact_strength[fi] = 1.0;
            if (fi < memory_fact_texts.size()) memory_fact_texts[fi].clear();
                            }
                        }
                    }
                    const std::string forget_lower = lower_ascii(user_text);
                    const bool total_forget = contains_any(forget_lower, {"everything", "all", "todo", "toda"});
                    if (zeroed_slots.empty() && (total_forget || !forget_fact.present)) {
                        zero_ffn_rows(*this, memory_block_start, memory_slots_used);
                        memory_slots_used = 0;
                        for (size_t fi = 0; fi < memory_fact_keys.size(); ++fi) {
                            for (const auto & part : split_fact_key(memory_fact_keys[fi])) forgotten_fact_terms.push_back(part);
                            if (fi < memory_fact_values.size() && !memory_fact_values[fi].empty()) forgotten_fact_terms.push_back(memory_fact_values[fi]);
                        }
                        memory_fact_keys.clear();
                        memory_fact_values.clear();
                        memory_fact_key_vectors.clear();
                        memory_fact_topic_vectors.clear();
                        memory_fact_slots.clear();
                        memory_fact_strength.clear();
                    }
                    if (zeroed_slots.empty() && !total_forget && forget_fact.present) {
                        out.message = "vstrx found no matching associative memory to forget";
                        return out;
                    }
                    // complete unlearning: reverse the plasticity that accompanied the forgotten
                    // facts, erase their interest memory, and redact their plaintext bytes from
                    // the append-only ledger region. memory slots are already zeroed above.
                    std::vector<std::string> surviving_terms;
                    for (size_t fi = 0; fi < memory_fact_keys.size(); ++fi) {
                        if (memory_fact_keys[fi].empty()) continue;
                        for (const auto & part : split_fact_key(memory_fact_keys[fi])) surviving_terms.push_back(part);
                        if (fi < memory_fact_values.size()) surviving_terms.push_back(memory_fact_values[fi]);
                    }
        uint64_t restored_adaptations = 0;
                    // reverse chronological order: overlapping rows must end at their oldest
                    // backup, so newer backups are written first and older ones land last
                    for (size_t pos = adaptation_records.size(); pos-- > 0;) {
                        auto & adaptation = adaptation_records[pos];
                        if (!adaptation.active) continue;
                        if (adaptation.domain.rfind("memory-", 0) != 0) continue;
                        bool overlap = total_forget;
                        if (!overlap) {
                            for (const auto & term : adaptation.terms) {
                                if (std::find(forgotten_fact_terms.begin(), forgotten_fact_terms.end(), term) != forgotten_fact_terms.end()) { overlap = true; break; }
                            }
                        }
                        if (!overlap) continue;
                        // restore the whole operation-turn group so companion mutations revert too
                        std::vector<size_t> group;
                        for (size_t g = 0; g < adaptation_records.size(); ++g) {
                            if (!adaptation_records[g].active) continue;
                            if (adaptation_records[g].operation_turn == adaptation.operation_turn) group.push_back(g);
                        }
                        for (const size_t g : group) {
                            try {
                                restore_adaptation(*this, adaptation_records[g], 0, "user-directed memory forgetting");
                                ++restored_adaptations;
                            } catch (...) {
                            }
                        }
                    }
                    std::vector<std::string> redact_terms;
                    for (const auto & term : forgotten_fact_terms) {
                        if (std::find(surviving_terms.begin(), surviving_terms.end(), term) != surviving_terms.end()) continue;
                        if (std::find(redact_terms.begin(), redact_terms.end(), term) != redact_terms.end()) continue;
                        redact_terms.push_back(term);
                    }
                    for (const auto & term : redact_terms) interests.erase(term);
                    const uint64_t redacted_bytes = redact_terms_in_file(model_path, redact_terms);
                    json memory_forget = json::object();
                    memory_forget["format"] = "vstrx.memory-forget.v0";
                    memory_forget["turn"] = plastic_turn;
                    memory_forget["reason"] = "user-directed forgetting";
                    memory_forget["selective"] = !zeroed_slots.empty();
                    memory_forget["restored_adaptations"] = double(restored_adaptations);
                    memory_forget["redacted_regions"] = double(redacted_bytes);
                    const std::string dumped_forget = memory_forget.dump();
                    append_record(model_path, "vstrx-memory", std::vector<uint8_t>(dumped_forget.begin(), dumped_forget.end()));
                    out.mutated = true;
                    out.message = zeroed_slots.empty() ? "vstrx zeroed all associative memory slots" : "vstrx zeroed matching associative memory slots";
                    if (restored_adaptations > 0) out.message += ", restored companion plasticity";
                    if (redacted_bytes > 0) out.message += ", redacted " + std::to_string(redacted_bytes) + " ledger regions";
                    return out;
                } catch (...) {
                }
            }
            size_t newest = adaptation_records.size();
            for (size_t pos = adaptation_records.size(); pos-- > 0;) {
                if (adaptation_records[pos].active) {
                    newest = pos;
                    break;
                }
            }
            if (newest == adaptation_records.size()) {
                out.message = "vstrx found no active adaptation to reverse";
                return out;
            }
            const uint64_t operation_turn = adaptation_records[newest].operation_turn;
            const std::string newest_id = adaptation_records[newest].id;
            std::vector<size_t> positions;
            for (size_t pos = adaptation_records.size(); pos-- > 0;) {
                if (!adaptation_records[pos].active) continue;
                if (operation_turn == 0 ? pos == newest : adaptation_records[pos].operation_turn == operation_turn) positions.push_back(pos);
            }
            for (const size_t pos : positions) {
                restore_adaptation(*this, adaptation_records[pos], 0, "user-directed adaptation reversal");
            }
            if (memory_slots_used > 0) {
                try {
                    zero_ffn_rows(*this, memory_block_start, memory_slots_used);
                    memory_slots_used = 0;
                    memory_fact_keys.clear();
                    memory_fact_values.clear();
                    memory_fact_key_vectors.clear();
                    memory_fact_topic_vectors.clear();
                    memory_fact_slots.clear();
                    json memory_forget = json::object();
                    memory_forget["format"] = "vstrx.memory-forget.v0";
                    memory_forget["turn"] = plastic_turn;
                    memory_forget["reason"] = "user-directed forgetting";
                    const std::string dumped_forget = memory_forget.dump();
                    append_record(model_path, "vstrx-memory", std::vector<uint8_t>(dumped_forget.begin(), dumped_forget.end()));
                } catch (...) {
                }
            }
            append_interest_state(*this);
            out.mutated = true;
            out.message = "vstrx reversed " + std::to_string(positions.size()) + " adaptation records; latest " + newest_id;
            if (memory_slots_used == 0) out.message += "; associative memory slots zeroed";
            return out;
        }
        if (!explicit_adaptation && !explicit_structural_prune && !explicit_structural_growth && !automatic_structural_prune) {
            const double consolidated = consolidate_grown_neurons(*this, structure_cfg, &probe_model);
            if (consolidated > 0) {
                out.mutated = true;
                out.message = "vstrx consolidated grown neurons to output fraction " + format_decimal(consolidated);
                return out;
            }
        }
        const bool memory_candidate = possible_personal_content(user_text) && extract_memory_fact(user_text).present;
        if (!memory_candidate && !explicit_adaptation && !explicit_structural_prune && !explicit_structural_growth && !automatic_structural_prune && !implicit_structural && in_cooldown) {
            out.message = "vstrx cooldown";
            return out;
        }
        if (json_bool(structure_cfg, "enabled", false) && structure_generations > 0 &&
            (explicit_structural_prune || automatic_structural_prune)) {
            const uint64_t configured = uint64_t(json_number(structure_cfg, "growth", 256));
            const uint64_t amount = structure_growth_per_layer != 0 ? structure_growth_per_layer : configured;
            const uint64_t removed = prune_feed_forward_neurons(*this, amount);
            if (structure_generations > 0) --structure_generations;
            structure_growth_per_layer = 0;
            structure_output_fraction = 0;
            structure_consolidations = 0;
            structure_trigger_terms.clear();
            structure_neutral_baseline = json::array();
            structure_wiring_turn = 0;
            structure_calibrated_turn = 0;
            structural_reload_required = true;
            structure_last_turn = plastic_turn;
            append_interest_state(*this);
            out.mutated = true;
            out.message = "vstrx pruned " + std::to_string(removed) + " inactive feed-forward neurons";
            return out;
        }
        const uint64_t max_generations = uint64_t(json_number(structure_cfg, "max_generations", 1));
        // structural growth appends rows after the memory block, which breaks memory-block
        // contiguity and would silently wipe memory state on the next write. the two layouts
        // are incompatible; memory takes precedence.
        if (json_bool(structure_cfg, "enabled", false) && structure_generations < max_generations &&
            memory_slots_total == 0 &&
            (explicit_structural_growth || implicit_structural)) {
            const uint64_t growth = uint64_t(json_number(structure_cfg, "growth", 256));
            std::vector<std::string> trigger_terms;
            if (implicit_structural) {
                const uint64_t threshold = uint64_t(json_number(structure_cfg, "implicit_threshold", 5));
                for (const auto & item : interests) {
                    if (item.second.count >= threshold && item.second.last_turn == plastic_turn) trigger_terms.push_back(item.first);
                }
            } else if (explicit_structural_growth) {
                trigger_terms = interest_terms(user_text, 4);
            }
            json neutral_baseline = json::array();
            if (json_bool(structure_cfg, "probe_calibration", true)) neutral_baseline = collect_neutral_baseline(probe_model, trigger_terms);
            const uint64_t added = grow_feed_forward_neurons(*this, growth, trigger_terms);
            uint64_t wired = 0;
            std::string wiring_error;
            try {
                wired = wire_grown_neurons(*this, growth, trigger_terms, json_number(structure_cfg, "initial_output_fraction", 0.00002), neutral_baseline);
            } catch (const std::exception & e) {
                wiring_error = e.what();
            }
            ++structure_generations;
            structure_growth_per_layer = growth;
            structure_trigger_terms = trigger_terms;
            structure_neutral_baseline = neutral_baseline;
            structure_wiring_turn = wired != 0 ? plastic_turn : 0;
            structure_calibrated_turn = 0;
            structural_reload_required = true;
            structure_last_turn = plastic_turn;
            append_interest_state(*this);
            out.mutated = true;
            out.message = "vstrx grew " + std::to_string(added) + " feed-forward neurons";
            if (wired != 0) out.message += " and semantically wired " + std::to_string(wired) + " neurons";
            if (!wiring_error.empty()) out.message += " (semantic wiring unavailable: " + wiring_error + ")";
            return out;
        }
        json planner_body = json::object();
        planner_body["messages"] = json::array();
        planner_body["messages"].push_back({
            {"role", "system"},
            {"content", json_string(op, "planner_system")}
        });
        planner_body["messages"].push_back({
            {"role", "user"},
            {"content", user_text}
        });
        planner_body["temperature"] = 0;
        planner_body["max_tokens"] = 256;
        planner_body["n_predict"] = 256;
        planner_body["stream"] = false;
        json plan;
        std::string content;
        bool memory_slots_write_done = false;
        std::string memory_slots_write_error;
        const memory_fact fact = extract_memory_fact(user_text);
        if (explicit_adaptation) {
            plan = explicit_adaptation_plan(user_text);
            content = "explicit adaptation gate";
        } else if (fact.present) {
            // memory facts are exempt from the domain adaptation cap: distinct facts in one
            // domain (sushi, ramen, pizza) must all be writable, and repeats of the same fact
            // are already deduplicated by fact-key consolidation upstream. embedding steering
            // accumulation stays bounded by idle pruning.
            plan = memory_adaptation_plan(fact);
            content = "neural memory write";
        } else if (!explicit_structural_prune && !explicit_structural_growth && !automatic_structural_prune &&
                   json_bool(op, "memory_enabled", true) &&
                   possible_personal_content(user_text)) {
            plan = model_memory_extraction(probe_model, op, user_text);
            if (!plan.is_null()) {
                const uint64_t max_domain = uint64_t(json_number(mutation_cfg, "max_domain_adaptations", 3));
                if (adaptations[json_string(plan, "domain")] >= max_domain) {
                    plan = json();
                    content = "memory already consolidated";
                } else {
                    content = "model-driven neural memory write";
                }
            } else {
                content = "no durable memory found";
            }
        }
        if (plan.is_null() && content.empty()) {
            plan = implicit_adaptation_plan(*this, mutation_cfg);
            if (!plan.is_null()) {
                content = "implicit interest plasticity";
            } else if (json_bool(op, "planner_enabled", false)) {
                if (timing) fprintf(stderr, "[vstrx timing pre-planner %.0fms]\n", lap());
                const json response = probe_model(planner_body);
                content = response.at("choices").at(0).at("message").at("content").get<std::string>();
                plan = extract_inner_json(content);
            } else {
                content = "no plasticity trigger";
            }
        }
        if (plan.is_discarded() || !json_bool(plan, "mutate")) {
            ++turns_since_mutation;
            out.message = "vstrx planner: " + content.substr(0, 180);
            return out;
        }
        std::vector<std::string> terms = json_strings(plan, "terms");
        if (terms.empty()) terms = json_strings(mutation_cfg, "fallback_terms");
        if (terms.empty()) {
            ++turns_since_mutation;
            out.message = "vstrx planner returned no terms";
            return out;
        }
        const std::string tensor_name = json_string(plan, "tensor", json_string(mutation_cfg, "tensor", "token_embd.weight"));
        const double alpha_min = json_number(mutation_cfg, "alpha_min", 0.002);
        const double alpha_max = json_number(mutation_cfg, "alpha_max", 0.03);
        const double alpha = std::clamp(json_number(plan, "alpha", json_number(mutation_cfg, "alpha", 0.01)), alpha_min, alpha_max);
        if (tensor_name != json_string(mutation_cfg, "tensor", "token_embd.weight")) {
            throw std::runtime_error("planner tensor is not whitelisted");
        }
        if (tokenizer_tokens.empty()) tokenizer_tokens = load_tokens(model_path);
        terms = expand_terms(terms);
        auto rows = select_token_rows(tokenizer_tokens, terms,
            int(json_number(mutation_cfg, "per_term", 2)),
            int(json_number(mutation_cfg, "max_rows", 12)));
        bool subword_grounding = false;
        if (rows.empty()) {
            rows = select_subword_rows(tokenizer_tokens, terms, int(json_number(mutation_cfg, "max_rows", 12)));
            subword_grounding = !rows.empty();
        }
        if (rows.empty()) {
            ++turns_since_mutation;
            out.message = "vstrx no token rows";
            return out;
        }
        if (timing) fprintf(stderr, "[vstrx timing pre-mutation %.0fms]\n", lap());
        if (!stop_model()) throw std::runtime_error("could not suspend model for plasticity window");
        const double effective_alpha = subword_grounding ? std::max(alpha_min, alpha * 0.5) : alpha;
        const auto tensor = find_tensor(model_path, tensor_name);
        const auto mutated = mutate_rows(model_path, tensor, rows, terms, effective_alpha,
            json_string(plan, "domain"), json_string(plan, "rationale"), "vstrx-vm", {}, "token_embedding_scale", plastic_turn);
        std::string ffn_mutation;
        const json ffn_cfg = mutation_cfg.value("ffn", json::object());
        if (json_bool(ffn_cfg, "enabled", true)) {
            ffn_mutation = adapt_ffn_neurons(model_path, tensor, tokenizer_tokens, terms, json_string(plan, "domain"), effective_alpha,
                int64_t(json_number(ffn_cfg, "layer", 0)), subword_grounding ? rows : std::vector<int64_t>{}, plastic_turn);
        }
        if (timing) fprintf(stderr, "[vstrx timing post-mutation %.0fms]\n", lap());
        if (!restart_model()) throw std::runtime_error("could not reload model after mutation");
        turns_since_mutation = 0;
        last_mutation_turn = plastic_turn;
        const std::string domain = json_string(plan, "domain");
        ++adaptations[domain];
        vstrx_adaptation_state adaptation;
        adaptation.id = mutated.mutation_id;
        adaptation.domain = domain;
        adaptation.tensor = tensor_name;
        adaptation.rows = mutated.row_indices;
        adaptation.terms = terms;
        adaptation.backup = mutated.backup;
        adaptation.operation_turn = plastic_turn;
        adaptation.active = true;
        adaptation_records.push_back(std::move(adaptation));
        if (domain.rfind("memory-", 0) == 0 && json_bool(op, "memory_enabled", true)) {
            std::string memory_error;
            double memory_fraction = json_number(mutation_cfg, "memory_output_fraction", 0.04);
            if (const char * env_fraction = getenv("VSTRX_MEMORY_FRACTION")) {
                try { memory_fraction = std::stod(env_fraction); } catch (...) {}
            }
            if (memory_neural_write(*this, terms, json_string(plan, "rationale"), memory_fraction, memory_error, &probe_model, user_text)) {
                memory_slots_write_done = true;
            } else {
                memory_slots_write_error = memory_error;
            }
        }
        append_interest_state(*this);
        out.mutated = true;
        out.mutation_id = mutated.mutation_id;
        out.message = "vstrx mutated " + std::to_string(mutated.rows) + " rows";
        if (subword_grounding) out.message += " through compositional subword grounding";
        if (!ffn_mutation.empty()) out.message += " and steered feed-forward neurons";
        if (memory_slots_write_done) out.message += " and wrote associative memory key-value slots";
        else if (!memory_slots_write_error.empty()) out.message += " (memory slots: " + memory_slots_write_error + ")";
        return out;
    } catch (const std::exception & e) {
        error = e.what();
        try { restart_model(); } catch (...) {}
        return out;
    }
}
