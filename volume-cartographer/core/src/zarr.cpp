#include "vc/core/util/zarr.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>

#include <blosc.h>

namespace zarr {

// ============================================================================
// Dtype conversion
// ============================================================================

std::string dtype_to_v2(Dtype dt) {
    switch (dt) {
        case Dtype::int8:    return "|i1";
        case Dtype::int16:   return "<i2";
        case Dtype::int32:   return "<i4";
        case Dtype::int64:   return "<i8";
        case Dtype::uint8:   return "|u1";
        case Dtype::uint16:  return "<u2";
        case Dtype::uint32:  return "<u4";
        case Dtype::uint64:  return "<u8";
        case Dtype::float32: return "<f4";
        case Dtype::float64: return "<f8";
    }
    return "|u1";
}

Dtype dtype_from_v2(std::string_view s) {
    // Accept both with and without endian prefix
    auto strip = [](std::string_view sv) -> std::string_view {
        if (sv.size() >= 2 && (sv[0] == '<' || sv[0] == '>' || sv[0] == '|'))
            return sv.substr(1);
        return sv;
    };
    auto core = strip(s);
    if (core == "i1") return Dtype::int8;
    if (core == "i2") return Dtype::int16;
    if (core == "i4") return Dtype::int32;
    if (core == "i8") return Dtype::int64;
    if (core == "u1") return Dtype::uint8;
    if (core == "u2") return Dtype::uint16;
    if (core == "u4") return Dtype::uint32;
    if (core == "u8") return Dtype::uint64;
    if (core == "f4") return Dtype::float32;
    if (core == "f8") return Dtype::float64;
    // Also try plain names
    if (s == "uint8")   return Dtype::uint8;
    if (s == "uint16")  return Dtype::uint16;
    if (s == "uint32")  return Dtype::uint32;
    if (s == "uint64")  return Dtype::uint64;
    if (s == "int8")    return Dtype::int8;
    if (s == "int16")   return Dtype::int16;
    if (s == "int32")   return Dtype::int32;
    if (s == "int64")   return Dtype::int64;
    if (s == "float32") return Dtype::float32;
    if (s == "float64") return Dtype::float64;
    throw std::runtime_error("unknown zarr v2 dtype: " + std::string(s));
}

std::string dtype_to_v3(Dtype dt) {
    switch (dt) {
        case Dtype::int8:    return "int8";
        case Dtype::int16:   return "int16";
        case Dtype::int32:   return "int32";
        case Dtype::int64:   return "int64";
        case Dtype::uint8:   return "uint8";
        case Dtype::uint16:  return "uint16";
        case Dtype::uint32:  return "uint32";
        case Dtype::uint64:  return "uint64";
        case Dtype::float32: return "float32";
        case Dtype::float64: return "float64";
    }
    return "uint8";
}

Dtype dtype_from_v3(std::string_view s) {
    if (s == "int8")    return Dtype::int8;
    if (s == "int16")   return Dtype::int16;
    if (s == "int32")   return Dtype::int32;
    if (s == "int64")   return Dtype::int64;
    if (s == "uint8")   return Dtype::uint8;
    if (s == "uint16")  return Dtype::uint16;
    if (s == "uint32")  return Dtype::uint32;
    if (s == "uint64")  return Dtype::uint64;
    if (s == "float32") return Dtype::float32;
    if (s == "float64") return Dtype::float64;
    throw std::runtime_error("unknown zarr v3 dtype: " + std::string(s));
}

// ============================================================================
// Compressor
// ============================================================================

nlohmann::json Compressor::to_json(size_t typesize) const {
    if (is_none()) return nullptr;
    nlohmann::json j;
    j["id"] = id;
    if (id == "blosc") {
        j["cname"] = codec;
        j["clevel"] = level;
        j["shuffle"] = shuffle;
        j["blocksize"] = blocksize;
        j["typesize"] = static_cast<int>(typesize);
    } else if (id == "zlib" || id == "gzip") {
        j["level"] = level;
    }
    return j;
}

Compressor Compressor::from_json(const nlohmann::json& j) {
    if (j.is_null()) return none();
    Compressor c;
    c.id = j.value("id", "");
    if (c.id.empty()) return none();
    if (c.id == "blosc") {
        c.codec = j.value("cname", "zstd");
        c.level = j.value("clevel", 1);
        c.shuffle = j.value("shuffle", 0);
        c.blocksize = j.value("blocksize", 0);
    } else if (c.id == "zlib" || c.id == "gzip") {
        c.level = j.value("level", 1);
    }
    return c;
}

// ============================================================================
// File I/O helpers
// ============================================================================

static std::vector<char> file_read_bytes(const std::filesystem::path& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open file: " + p.string());
    auto sz = f.tellg();
    if (sz <= 0) return {};
    std::vector<char> buf(static_cast<size_t>(sz));
    f.seekg(0);
    f.read(buf.data(), sz);
    return buf;
}

static void file_write_bytes(const std::filesystem::path& p,
                              const void* data, size_t n) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write file: " + p.string());
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
}

static nlohmann::json file_read_json(const std::filesystem::path& p) {
    std::ifstream f(p);
    if (!f) throw std::runtime_error("cannot open json: " + p.string());
    return nlohmann::json::parse(f, nullptr, true, true);
}

static void file_write_json(const std::filesystem::path& p,
                              const nlohmann::json& j) {
    std::ofstream f(p, std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write json: " + p.string());
    f << j.dump(4) << '\n';
}

// ============================================================================
// Blosc compression
// ============================================================================

static std::vector<char> blosc_compress_buf(const void* src, size_t nbytes,
                                             const Compressor& comp,
                                             size_t typesize) {
    std::vector<char> out(nbytes + BLOSC_MAX_OVERHEAD);
    int cbytes = blosc_compress_ctx(
        comp.level,
        comp.shuffle,
        typesize,
        nbytes,
        src,
        out.data(),
        out.size(),
        comp.codec.c_str(),
        comp.blocksize == 0 ? 0 : static_cast<size_t>(comp.blocksize),
        1 /* single thread — parallelism is handled above */);
    if (cbytes <= 0)
        throw std::runtime_error("blosc compression failed (code " + std::to_string(cbytes) + ")");
    out.resize(static_cast<size_t>(cbytes));
    return out;
}

static void blosc_decompress_buf(const char* src, size_t /*src_size*/,
                                  void* dest, size_t dest_size) {
    int nbytes = blosc_decompress_ctx(src, dest, dest_size, 1);
    if (nbytes < 0)
        throw std::runtime_error("blosc decompression failed (code " + std::to_string(nbytes) + ")");
}

// ============================================================================
// N-dimensional region copy (C-order / row-major)
// ============================================================================

static void copy_nd(const char* src, const Shape& src_shape, const Shape& src_off,
                    char* dst, const Shape& dst_shape, const Shape& dst_off,
                    const Shape& extent, size_t elem_bytes) {
    const size_t ndim = src_shape.size();
    if (ndim == 0) return;

    // Compute strides
    std::vector<size_t> src_strides(ndim), dst_strides(ndim);
    src_strides[ndim - 1] = elem_bytes;
    dst_strides[ndim - 1] = elem_bytes;
    for (int d = static_cast<int>(ndim) - 2; d >= 0; d--) {
        src_strides[d] = src_strides[d + 1] * src_shape[d + 1];
        dst_strides[d] = dst_strides[d + 1] * dst_shape[d + 1];
    }

    size_t inner_bytes = extent[ndim - 1] * elem_bytes;

    // Total number of inner rows
    size_t nrows = 1;
    for (size_t d = 0; d + 1 < ndim; d++) nrows *= extent[d];

    // Iterate with odometer
    std::vector<size_t> idx(ndim > 1 ? ndim - 1 : 0, 0);
    for (size_t i = 0; i < nrows; i++) {
        size_t s_off = 0, d_off = 0;
        for (size_t d = 0; d + 1 < ndim; d++) {
            s_off += (src_off[d] + idx[d]) * src_strides[d];
            d_off += (dst_off[d] + idx[d]) * dst_strides[d];
        }
        s_off += src_off[ndim - 1] * elem_bytes;
        d_off += dst_off[ndim - 1] * elem_bytes;

        std::memcpy(dst + d_off, src + s_off, inner_bytes);

        // Increment odometer
        for (int d = static_cast<int>(ndim) - 2; d >= 0; d--) {
            if (++idx[d] < extent[d]) break;
            idx[d] = 0;
        }
    }
}

// ============================================================================
// Dataset::Impl
// ============================================================================

struct Dataset::Impl {
    std::filesystem::path path_;
    Shape shape_;
    Shape chunk_shape_;
    size_t chunk_size_ = 0;       // product of chunk_shape_ elements
    Dtype dtype_ = Dtype::uint8;
    Compressor compressor_;
    char dim_separator_ = '.';
    int zarr_format_ = 2;
    double fill_value_ = 0.0;

    // V3: chunk key prefix ("c" for default encoding, "" for v2 encoding)
    std::string chunk_key_prefix_;

    void compute_chunk_size() {
        chunk_size_ = 1;
        for (auto s : chunk_shape_) chunk_size_ *= s;
    }

    // Build chunk file path from chunk index
    std::filesystem::path build_chunk_path(const Shape& idx) const {
        std::string key;
        if (!chunk_key_prefix_.empty()) {
            key = chunk_key_prefix_;
            for (size_t d = 0; d < idx.size(); d++) {
                key += dim_separator_;
                key += std::to_string(idx[d]);
            }
        } else {
            for (size_t d = 0; d < idx.size(); d++) {
                if (d > 0) key += dim_separator_;
                key += std::to_string(idx[d]);
            }
        }
        return path_ / key;
    }

    // Parse zarr v2 .zarray
    static std::unique_ptr<Impl> from_v2(const std::filesystem::path& ds_path) {
        auto meta = file_read_json(ds_path / ".zarray");
        auto impl = std::make_unique<Impl>();
        impl->path_ = ds_path;
        impl->zarr_format_ = 2;

        // Shape
        for (auto& v : meta["shape"]) impl->shape_.push_back(v.get<size_t>());
        // Chunks
        for (auto& v : meta["chunks"]) impl->chunk_shape_.push_back(v.get<size_t>());
        impl->compute_chunk_size();

        // Dtype
        impl->dtype_ = dtype_from_v2(meta["dtype"].get<std::string>());

        // Compressor
        impl->compressor_ = Compressor::from_json(meta.value("compressor", nlohmann::json(nullptr)));

        // Fill value
        if (meta.contains("fill_value") && !meta["fill_value"].is_null()) {
            if (meta["fill_value"].is_number())
                impl->fill_value_ = meta["fill_value"].get<double>();
        }

        // Dimension separator (default "." for v2)
        if (meta.contains("dimension_separator") && meta["dimension_separator"].is_string()) {
            auto sep = meta["dimension_separator"].get<std::string>();
            impl->dim_separator_ = sep.empty() ? '.' : sep[0];
        }

        return impl;
    }

    // Parse zarr v2 .zarray with explicit dim separator override
    static std::unique_ptr<Impl> from_v2(const std::filesystem::path& ds_path, char dim_sep) {
        auto impl = from_v2(ds_path);
        impl->dim_separator_ = dim_sep;
        return impl;
    }

    // Parse zarr v3 zarr.json
    static std::unique_ptr<Impl> from_v3(const std::filesystem::path& ds_path) {
        auto meta = file_read_json(ds_path / "zarr.json");
        auto impl = std::make_unique<Impl>();
        impl->path_ = ds_path;
        impl->zarr_format_ = 3;

        // Shape
        for (auto& v : meta["shape"]) impl->shape_.push_back(v.get<size_t>());

        // Data type
        impl->dtype_ = dtype_from_v3(meta["data_type"].get<std::string>());

        // Chunk grid
        if (meta.contains("chunk_grid")) {
            auto& cg = meta["chunk_grid"];
            if (cg.value("name", "") == "regular") {
                for (auto& v : cg["configuration"]["chunk_shape"])
                    impl->chunk_shape_.push_back(v.get<size_t>());
            }
        }
        impl->compute_chunk_size();

        // Chunk key encoding
        impl->dim_separator_ = '/';
        impl->chunk_key_prefix_ = "c";
        if (meta.contains("chunk_key_encoding")) {
            auto& cke = meta["chunk_key_encoding"];
            auto enc_name = cke.value("name", "default");
            if (enc_name == "v2") {
                impl->chunk_key_prefix_.clear();
                if (cke.contains("configuration") && cke["configuration"].contains("separator"))
                    impl->dim_separator_ = cke["configuration"]["separator"].get<std::string>()[0];
                else
                    impl->dim_separator_ = '.';
            } else {
                // default encoding
                if (cke.contains("configuration") && cke["configuration"].contains("separator"))
                    impl->dim_separator_ = cke["configuration"]["separator"].get<std::string>()[0];
            }
        }

        // Codecs -> extract compressor
        impl->compressor_ = Compressor::none();
        if (meta.contains("codecs") && meta["codecs"].is_array()) {
            for (auto& codec : meta["codecs"]) {
                auto name = codec.value("name", "");
                if (name == "blosc") {
                    auto& cfg = codec["configuration"];
                    impl->compressor_.id = "blosc";
                    impl->compressor_.codec = cfg.value("cname", "zstd");
                    impl->compressor_.level = cfg.value("clevel", 5);
                    auto sh = cfg.value("shuffle", "noshuffle");
                    impl->compressor_.shuffle = (sh == "shuffle" || sh == "byteshuffle") ? 1 :
                                                (sh == "bitshuffle") ? 2 : 0;
                    impl->compressor_.blocksize = cfg.value("blocksize", 0);
                }
            }
        }

        // Fill value
        if (meta.contains("fill_value") && !meta["fill_value"].is_null()) {
            if (meta["fill_value"].is_number())
                impl->fill_value_ = meta["fill_value"].get<double>();
        }

        return impl;
    }

    // Auto-detect format and open
    static std::unique_ptr<Impl> open_auto(const std::filesystem::path& ds_path) {
        if (std::filesystem::exists(ds_path / ".zarray"))
            return from_v2(ds_path);
        if (std::filesystem::exists(ds_path / "zarr.json")) {
            auto meta = file_read_json(ds_path / "zarr.json");
            int zf = meta.value("zarr_format", 2);
            if (zf >= 3 && meta.value("node_type", "") == "array")
                return from_v3(ds_path);
            // Could be a v2-style zarr.json fallback
            return from_v2(ds_path);
        }
        throw std::runtime_error("no zarr array metadata found in: " + ds_path.string());
    }

    static std::unique_ptr<Impl> open_auto(const std::filesystem::path& ds_path, char dim_sep) {
        if (std::filesystem::exists(ds_path / ".zarray"))
            return from_v2(ds_path, dim_sep);
        if (std::filesystem::exists(ds_path / "zarr.json")) {
            auto impl = from_v3(ds_path);
            impl->dim_separator_ = dim_sep;
            return impl;
        }
        throw std::runtime_error("no zarr array metadata found in: " + ds_path.string());
    }

    // Write metadata for newly created dataset
    void write_metadata() const {
        std::filesystem::create_directories(path_);
        if (zarr_format_ <= 2) {
            nlohmann::json meta;
            meta["zarr_format"] = 2;
            meta["shape"] = shape_;
            meta["chunks"] = chunk_shape_;
            meta["dtype"] = dtype_to_v2(dtype_);
            meta["compressor"] = compressor_.to_json(dtype_size(dtype_));
            meta["fill_value"] = (fill_value_ == 0.0) ? nlohmann::json(0) : nlohmann::json(fill_value_);
            meta["order"] = "C";
            meta["filters"] = nullptr;
            if (dim_separator_ != '.')
                meta["dimension_separator"] = std::string(1, dim_separator_);
            file_write_json(path_ / ".zarray", meta);
        } else {
            nlohmann::json meta;
            meta["zarr_format"] = 3;
            meta["node_type"] = "array";
            meta["shape"] = shape_;
            meta["data_type"] = dtype_to_v3(dtype_);
            meta["chunk_grid"] = {
                {"name", "regular"},
                {"configuration", {{"chunk_shape", chunk_shape_}}}
            };
            meta["chunk_key_encoding"] = {
                {"name", chunk_key_prefix_.empty() ? "v2" : "default"},
                {"configuration", {{"separator", std::string(1, dim_separator_)}}}
            };
            // Codecs
            nlohmann::json codecs = nlohmann::json::array();
            codecs.push_back({{"name", "bytes"}, {"configuration", {{"endian", "little"}}}});
            if (!compressor_.is_none() && compressor_.id == "blosc") {
                std::string sh = compressor_.shuffle == 1 ? "shuffle" :
                                 compressor_.shuffle == 2 ? "bitshuffle" : "noshuffle";
                codecs.push_back({{"name", "blosc"}, {"configuration", {
                    {"cname", compressor_.codec},
                    {"clevel", compressor_.level},
                    {"shuffle", sh},
                    {"typesize", static_cast<int>(dtype_size(dtype_))},
                    {"blocksize", compressor_.blocksize}
                }}});
            }
            meta["codecs"] = codecs;
            meta["fill_value"] = (fill_value_ == 0.0) ? nlohmann::json(0) : nlohmann::json(fill_value_);
            file_write_json(path_ / "zarr.json", meta);
        }
    }
};

// ============================================================================
// Dataset methods
// ============================================================================

Dataset::Dataset(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Dataset::~Dataset() = default;
Dataset::Dataset(Dataset&&) noexcept = default;
Dataset& Dataset::operator=(Dataset&&) noexcept = default;

const Shape& Dataset::shape() const noexcept { return impl_->shape_; }
const Shape& Dataset::defaultChunkShape() const noexcept { return impl_->chunk_shape_; }
size_t Dataset::defaultChunkSize() const noexcept { return impl_->chunk_size_; }
Dtype Dataset::dtype() const noexcept { return impl_->dtype_; }
size_t Dataset::element_size() const noexcept { return dtype_size(impl_->dtype_); }
int Dataset::zarr_format() const noexcept { return impl_->zarr_format_; }
char Dataset::dimension_separator() const noexcept { return impl_->dim_separator_; }
const std::filesystem::path& Dataset::path() const noexcept { return impl_->path_; }
const Compressor& Dataset::compressor() const noexcept { return impl_->compressor_; }

std::filesystem::path Dataset::chunkPath(const Shape& chunk_idx) const {
    return impl_->build_chunk_path(chunk_idx);
}

bool Dataset::chunkExists(const Shape& chunk_idx) const {
    return std::filesystem::exists(impl_->build_chunk_path(chunk_idx));
}

void Dataset::readChunk(const Shape& chunk_idx, void* dest) const {
    size_t nbytes = impl_->chunk_size_ * dtype_size(impl_->dtype_);
    auto cpath = impl_->build_chunk_path(chunk_idx);

    if (!std::filesystem::exists(cpath)) {
        // Fill with fill_value
        if (impl_->fill_value_ == 0.0) {
            std::memset(dest, 0, nbytes);
        } else {
            // Element-by-element fill
            auto esz = dtype_size(impl_->dtype_);
            auto* p = static_cast<char*>(dest);
            for (size_t i = 0; i < impl_->chunk_size_; i++) {
                switch (impl_->dtype_) {
                    case Dtype::uint8:  { auto v = static_cast<uint8_t>(impl_->fill_value_);  std::memcpy(p, &v, esz); break; }
                    case Dtype::uint16: { auto v = static_cast<uint16_t>(impl_->fill_value_); std::memcpy(p, &v, esz); break; }
                    case Dtype::uint32: { auto v = static_cast<uint32_t>(impl_->fill_value_); std::memcpy(p, &v, esz); break; }
                    case Dtype::float32:{ auto v = static_cast<float>(impl_->fill_value_);    std::memcpy(p, &v, esz); break; }
                    case Dtype::float64:{ auto v = impl_->fill_value_;                        std::memcpy(p, &v, esz); break; }
                    default: std::memset(p, 0, esz); break;
                }
                p += esz;
            }
        }
        return;
    }

    auto compressed = file_read_bytes(cpath);
    if (impl_->compressor_.is_none()) {
        size_t copy_size = std::min(compressed.size(), nbytes);
        std::memcpy(dest, compressed.data(), copy_size);
        if (copy_size < nbytes)
            std::memset(static_cast<char*>(dest) + copy_size, 0, nbytes - copy_size);
    } else {
        decompress(compressed.data(), compressed.size(), dest, nbytes);
    }
}

void Dataset::writeChunk(const Shape& chunk_idx, const void* src) {
    auto cpath = impl_->build_chunk_path(chunk_idx);
    std::filesystem::create_directories(cpath.parent_path());

    size_t nbytes = impl_->chunk_size_ * dtype_size(impl_->dtype_);
    if (impl_->compressor_.is_none()) {
        file_write_bytes(cpath, src, nbytes);
    } else {
        auto buf = blosc_compress_buf(src, nbytes, impl_->compressor_, dtype_size(impl_->dtype_));
        file_write_bytes(cpath, buf.data(), buf.size());
    }
}

void Dataset::decompress(const char* data, size_t size, void* dest, size_t dest_bytes) const {
    if (impl_->compressor_.is_none()) {
        std::memcpy(dest, data, std::min(size, dest_bytes));
    } else if (impl_->compressor_.id == "blosc") {
        blosc_decompress_buf(data, size, dest, dest_bytes);
    } else {
        throw std::runtime_error("unsupported compressor: " + impl_->compressor_.id);
    }
}

void Dataset::readSubarray(void* dest, const Shape& offset, const Shape& sub_shape) const {
    const size_t ndim = impl_->shape_.size();
    const size_t esz = dtype_size(impl_->dtype_);
    const auto& cs = impl_->chunk_shape_;

    // Compute chunk index ranges that overlap [offset, offset+sub_shape)
    Shape first_chunk(ndim), last_chunk(ndim);
    for (size_t d = 0; d < ndim; d++) {
        first_chunk[d] = offset[d] / cs[d];
        last_chunk[d] = (offset[d] + sub_shape[d] - 1) / cs[d];
    }

    // Temp buffer for one chunk
    std::vector<char> chunk_buf(impl_->chunk_size_ * esz);

    // Iterate over all overlapping chunks (odometer)
    Shape chunk_idx = first_chunk;
    for (;;) {
        readChunk(chunk_idx, chunk_buf.data());

        // Compute overlap region
        Shape src_off(ndim), dst_off(ndim), extent(ndim);
        for (size_t d = 0; d < ndim; d++) {
            size_t chunk_start = chunk_idx[d] * cs[d];
            size_t overlap_begin = std::max(chunk_start, offset[d]);
            size_t overlap_end = std::min(chunk_start + cs[d], offset[d] + sub_shape[d]);
            src_off[d] = overlap_begin - chunk_start;
            dst_off[d] = overlap_begin - offset[d];
            extent[d] = overlap_end - overlap_begin;
        }

        copy_nd(chunk_buf.data(), cs, src_off,
                static_cast<char*>(dest), sub_shape, dst_off,
                extent, esz);

        // Advance odometer (innermost last)
        bool done = true;
        for (int d = static_cast<int>(ndim) - 1; d >= 0; d--) {
            if (++chunk_idx[d] <= last_chunk[d]) { done = false; break; }
            chunk_idx[d] = first_chunk[d];
        }
        if (done) break;
    }
}

void Dataset::writeSubarray(const void* src, const Shape& offset, const Shape& sub_shape) {
    const size_t ndim = impl_->shape_.size();
    const size_t esz = dtype_size(impl_->dtype_);
    const auto& cs = impl_->chunk_shape_;

    Shape first_chunk(ndim), last_chunk(ndim);
    for (size_t d = 0; d < ndim; d++) {
        first_chunk[d] = offset[d] / cs[d];
        last_chunk[d] = (offset[d] + sub_shape[d] - 1) / cs[d];
    }

    std::vector<char> chunk_buf(impl_->chunk_size_ * esz);

    Shape chunk_idx = first_chunk;
    for (;;) {
        // Check if the write covers the entire chunk
        bool full_coverage = true;
        for (size_t d = 0; d < ndim; d++) {
            size_t chunk_start = chunk_idx[d] * cs[d];
            if (chunk_start < offset[d] || chunk_start + cs[d] > offset[d] + sub_shape[d]) {
                full_coverage = false;
                break;
            }
        }

        if (!full_coverage) {
            // Partial chunk: read existing data first (or fill with zeros)
            readChunk(chunk_idx, chunk_buf.data());
        }

        // Compute overlap region
        Shape src_off(ndim), dst_off(ndim), extent(ndim);
        for (size_t d = 0; d < ndim; d++) {
            size_t chunk_start = chunk_idx[d] * cs[d];
            size_t overlap_begin = std::max(chunk_start, offset[d]);
            size_t overlap_end = std::min(chunk_start + cs[d], offset[d] + sub_shape[d]);
            dst_off[d] = overlap_begin - chunk_start;  // offset within chunk
            src_off[d] = overlap_begin - offset[d];    // offset within source
            extent[d] = overlap_end - overlap_begin;
        }

        copy_nd(static_cast<const char*>(src), sub_shape, src_off,
                chunk_buf.data(), cs, dst_off,
                extent, esz);

        writeChunk(chunk_idx, chunk_buf.data());

        bool done = true;
        for (int d = static_cast<int>(ndim) - 1; d >= 0; d--) {
            if (++chunk_idx[d] <= last_chunk[d]) { done = false; break; }
            chunk_idx[d] = first_chunk[d];
        }
        if (done) break;
    }
}

// ============================================================================
// Group::Impl
// ============================================================================

struct Group::Impl {
    std::filesystem::path path_;
    int zarr_format_ = 2;
};

// ============================================================================
// Group methods
// ============================================================================

Group::Group(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Group::~Group() = default;
Group::Group(Group&&) noexcept = default;
Group& Group::operator=(Group&&) noexcept = default;

Group Group::open(const std::filesystem::path& path) {
    auto impl = std::make_unique<Impl>();
    impl->path_ = path;

    // Auto-detect format
    if (std::filesystem::exists(path / ".zgroup")) {
        impl->zarr_format_ = 2;
    } else if (std::filesystem::exists(path / "zarr.json")) {
        auto meta = file_read_json(path / "zarr.json");
        impl->zarr_format_ = meta.value("zarr_format", 2);
    } else if (std::filesystem::exists(path / ".zattrs")) {
        // Some stores have .zattrs at root without .zgroup
        impl->zarr_format_ = 2;
    } else {
        // Assume v2 (directory might just contain dataset subdirectories)
        impl->zarr_format_ = 2;
    }
    return Group(std::move(impl));
}

Group Group::create(const std::filesystem::path& path, int zarr_format) {
    std::filesystem::create_directories(path);
    auto impl = std::make_unique<Impl>();
    impl->path_ = path;
    impl->zarr_format_ = zarr_format;

    if (zarr_format <= 2) {
        file_write_json(path / ".zgroup", {{"zarr_format", 2}});
    } else {
        file_write_json(path / "zarr.json", {
            {"zarr_format", 3},
            {"node_type", "group"}
        });
    }
    return Group(std::move(impl));
}

Group Group::openGroup(const std::string& name) const {
    return Group::open(impl_->path_ / name);
}

Group Group::createGroup(const std::string& name) {
    return Group::create(impl_->path_ / name, impl_->zarr_format_);
}

std::unique_ptr<Dataset> Group::openDataset(const std::string& name) const {
    auto ds_path = impl_->path_ / name;
    return std::make_unique<Dataset>(Dataset::Impl::open_auto(ds_path));
}

std::unique_ptr<Dataset> Group::openDataset(const std::string& name, char dim_separator) const {
    auto ds_path = impl_->path_ / name;
    return std::make_unique<Dataset>(Dataset::Impl::open_auto(ds_path, dim_separator));
}

std::unique_ptr<Dataset> Group::createDataset(
    const std::string& name,
    Dtype dtype, const Shape& shape, const Shape& chunks,
    const Compressor& compressor, double fill_value, char dim_separator) {

    auto impl = std::make_unique<Dataset::Impl>();
    impl->path_ = impl_->path_ / name;
    impl->shape_ = shape;
    impl->chunk_shape_ = chunks;
    impl->compute_chunk_size();
    impl->dtype_ = dtype;
    impl->compressor_ = compressor;
    impl->fill_value_ = fill_value;
    impl->dim_separator_ = dim_separator;
    impl->zarr_format_ = impl_->zarr_format_;
    impl->write_metadata();
    return std::make_unique<Dataset>(std::move(impl));
}

std::unique_ptr<Dataset> Group::createDataset(
    const std::string& name,
    const std::string& dtype_str,
    const Shape& shape,
    const Shape& chunks,
    const std::string& compressor_id,
    const nlohmann::json& compressor_opts,
    double fill_value,
    char dim_separator) {

    Dtype dt = dtype_from_v2(dtype_str);

    Compressor comp;
    if (compressor_id == "blosc") {
        comp.id = "blosc";
        comp.codec = compressor_opts.value("cname", "zstd");
        comp.level = compressor_opts.value("clevel", 1);
        comp.shuffle = compressor_opts.value("shuffle", 0);
        comp.blocksize = compressor_opts.value("blocksize", 0);
    } else if (!compressor_id.empty()) {
        comp.id = compressor_id;
        comp.level = compressor_opts.value("level", 1);
    }

    return createDataset(name, dt, shape, chunks, comp, fill_value, dim_separator);
}

nlohmann::json Group::readAttrs() const {
    if (impl_->zarr_format_ >= 3) {
        auto zj = impl_->path_ / "zarr.json";
        if (std::filesystem::exists(zj)) {
            auto meta = file_read_json(zj);
            return meta.value("attributes", nlohmann::json::object());
        }
        return {};
    }
    auto zattrs = impl_->path_ / ".zattrs";
    if (std::filesystem::exists(zattrs))
        return file_read_json(zattrs);
    return {};
}

void Group::writeAttrs(const nlohmann::json& attrs) {
    if (impl_->zarr_format_ >= 3) {
        auto zj = impl_->path_ / "zarr.json";
        nlohmann::json meta;
        if (std::filesystem::exists(zj))
            meta = file_read_json(zj);
        meta["zarr_format"] = 3;
        meta["node_type"] = "group";
        meta["attributes"] = attrs;
        file_write_json(zj, meta);
    } else {
        file_write_json(impl_->path_ / ".zattrs", attrs);
    }
}

std::vector<std::string> Group::keys() const {
    std::vector<std::string> result;
    if (!std::filesystem::exists(impl_->path_)) return result;
    for (auto& entry : std::filesystem::directory_iterator(impl_->path_)) {
        if (entry.is_directory()) {
            result.push_back(entry.path().filename().string());
        }
    }
    std::sort(result.begin(), result.end());
    return result;
}

const std::filesystem::path& Group::path() const noexcept { return impl_->path_; }
int Group::zarr_format() const noexcept { return impl_->zarr_format_; }

} // namespace zarr
