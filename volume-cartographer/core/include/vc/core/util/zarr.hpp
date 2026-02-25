#pragma once

// Standalone Zarr v2/v3 implementation — replaces z5 library.
// Depends only on nlohmann/json and blosc (for compression).
// C++23, thread-safe for concurrent chunk reads.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace zarr {

// ============================================================================
// Data types
// ============================================================================

enum class Dtype : uint8_t {
    int8, int16, int32, int64,
    uint8, uint16, uint32, uint64,
    float32, float64
};

[[nodiscard]] constexpr size_t dtype_size(Dtype dt) noexcept {
    switch (dt) {
        case Dtype::int8:    case Dtype::uint8:    return 1;
        case Dtype::int16:   case Dtype::uint16:   return 2;
        case Dtype::int32:   case Dtype::uint32:   return 4;
        case Dtype::int64:   case Dtype::uint64:   return 8;
        case Dtype::float32: return 4;
        case Dtype::float64: return 8;
    }
    return 0;
}

// V2 dtype strings: "|i1", "<i2", "<i4", "<i8", "|u1", "<u2", "<u4", "<u8", "<f4", "<f8"
[[nodiscard]] std::string dtype_to_v2(Dtype dt);
[[nodiscard]] Dtype dtype_from_v2(std::string_view s);

// V3 dtype strings: "int8", "int16", ..., "uint8", ..., "float32", "float64"
[[nodiscard]] std::string dtype_to_v3(Dtype dt);
[[nodiscard]] Dtype dtype_from_v3(std::string_view s);

using Shape = std::vector<size_t>;

// ============================================================================
// Compressor
// ============================================================================

struct Compressor {
    std::string id;         // "blosc", "zlib", "" for no compression
    std::string codec;      // For blosc: "zstd", "lz4", "lz4hc", "blosclz", "snappy"
    int level = 1;
    int shuffle = 0;        // 0=none, 1=byte shuffle, 2=bit shuffle
    int blocksize = 0;

    [[nodiscard]] bool is_none() const noexcept { return id.empty(); }

    static Compressor none() { return {}; }
    static Compressor blosc_zstd(int level = 1, int shuffle = 0) {
        return {"blosc", "zstd", level, shuffle, 0};
    }

    [[nodiscard]] nlohmann::json to_json(size_t typesize = 1) const;
    static Compressor from_json(const nlohmann::json& j);
};

// ============================================================================
// Dataset — a single zarr array (v2 or v3)
// ============================================================================

class Dataset {
public:
    ~Dataset();
    Dataset(Dataset&&) noexcept;
    Dataset& operator=(Dataset&&) noexcept;
    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;

    // --- Metadata ---
    [[nodiscard]] const Shape& shape() const noexcept;
    [[nodiscard]] const Shape& defaultChunkShape() const noexcept;
    [[nodiscard]] size_t defaultChunkSize() const noexcept;   // product of chunk shape
    [[nodiscard]] Dtype dtype() const noexcept;
    [[nodiscard]] size_t element_size() const noexcept;       // bytes per element
    [[nodiscard]] int zarr_format() const noexcept;           // 2 or 3
    [[nodiscard]] char dimension_separator() const noexcept;
    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] const Compressor& compressor() const noexcept;

    // --- Chunk operations ---
    [[nodiscard]] std::filesystem::path chunkPath(const Shape& chunk_idx) const;
    [[nodiscard]] bool chunkExists(const Shape& chunk_idx) const;

    /// Read chunk into dest (must hold defaultChunkSize() * element_size() bytes).
    /// Missing chunks are filled with fill_value (typically 0).
    void readChunk(const Shape& chunk_idx, void* dest) const;

    /// Write chunk from src (must hold defaultChunkSize() * element_size() bytes).
    void writeChunk(const Shape& chunk_idx, const void* src);

    /// Decompress raw bytes (for custom I/O paths like ChunkCache).
    void decompress(const char* data, size_t size, void* dest, size_t dest_bytes) const;
    void decompress(const std::vector<char>& data, void* dest, size_t dest_bytes) const {
        decompress(data.data(), data.size(), dest, dest_bytes);
    }

    /// Read rectangular subarray (C-order layout in dest).
    void readSubarray(void* dest, const Shape& offset, const Shape& sub_shape) const;

    /// Write rectangular subarray (C-order layout in src).
    void writeSubarray(const void* src, const Shape& offset, const Shape& sub_shape);

private:
    friend class Group;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Dataset(std::unique_ptr<Impl> impl);
};

// ============================================================================
// Group — a zarr group (also serves as root store)
// ============================================================================

class Group {
public:
    ~Group();
    Group(Group&&) noexcept;
    Group& operator=(Group&&) noexcept;
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;

    /// Open existing zarr group/store (auto-detects v2/v3).
    static Group open(const std::filesystem::path& path);

    /// Create new zarr group/store.
    static Group create(const std::filesystem::path& path, int zarr_format = 2);

    // --- Sub-groups ---
    [[nodiscard]] Group openGroup(const std::string& name) const;
    Group createGroup(const std::string& name);

    // --- Datasets ---
    [[nodiscard]] std::unique_ptr<Dataset> openDataset(const std::string& name) const;

    /// Open dataset with explicit dimension separator override.
    [[nodiscard]] std::unique_ptr<Dataset> openDataset(
        const std::string& name, char dim_separator) const;

    std::unique_ptr<Dataset> createDataset(
        const std::string& name,
        Dtype dtype,
        const Shape& shape,
        const Shape& chunks,
        const Compressor& compressor = Compressor::blosc_zstd(),
        double fill_value = 0.0,
        char dim_separator = '.');

    /// Overload accepting dtype/compressor as strings (for compat with z5 call sites).
    std::unique_ptr<Dataset> createDataset(
        const std::string& name,
        const std::string& dtype_str,
        const Shape& shape,
        const Shape& chunks,
        const std::string& compressor_id,
        const nlohmann::json& compressor_opts,
        double fill_value = 0.0,
        char dim_separator = '.');

    // --- Attributes ---
    [[nodiscard]] nlohmann::json readAttrs() const;
    void writeAttrs(const nlohmann::json& attrs);

    // --- Enumeration ---
    [[nodiscard]] std::vector<std::string> keys() const;

    [[nodiscard]] const std::filesystem::path& path() const noexcept;
    [[nodiscard]] int zarr_format() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Group(std::unique_ptr<Impl> impl);
};

} // namespace zarr
