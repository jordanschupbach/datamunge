/// @file zlib_codec.cpp
/// @brief image::detail zlib / DEFLATE wrappers over the C codec (zlib_codec.h).
#include <datamunge/image/detail/zlib_codec.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/zlib_codec.h>

#include <stdexcept>

namespace datamunge::image::detail {

namespace {

static_assert(kDefaultMaxInflateOutput == DATAMUNGE_IMAGE_DEFAULT_MAX_INFLATE_OUTPUT);

// Output vector of a sized decompressor, allocated before decoding as the original reserve()
// did (same failure for a size the vector cannot hold).
std::vector<unsigned char> sized_output(std::size_t expected_size) {
    std::vector<unsigned char> out;
    if (expected_size > out.max_size()) throw std::length_error("vector::reserve");
    out.resize(expected_size);
    return out;
}

// Copies a library-allocated C buffer into a vector and releases it.
std::vector<unsigned char> take_buffer(unsigned char* data, std::size_t size) {
    base::CBuffer<unsigned char> owned(data);
    return std::vector<unsigned char>(data, data + size);
}

} // namespace

std::vector<unsigned char> deflate_decompress(const unsigned char* data, std::size_t size, std::size_t expected_size) {
    std::vector<unsigned char> out = sized_output(expected_size);
    base::check(datamunge_image_deflate_decompress(data, size, out.data(), expected_size));
    return out;
}

std::vector<unsigned char> deflate_decompress(const unsigned char* data, std::size_t size, InflateLimit limit) {
    unsigned char* out = nullptr;
    std::size_t out_size = 0;
    base::check(datamunge_image_deflate_decompress_limited(data, size, limit.max_output, &out, &out_size));
    return take_buffer(out, out_size);
}

std::vector<unsigned char> zlib_decompress(const std::vector<unsigned char>& compressed, std::size_t expected_size) {
    std::vector<unsigned char> out = sized_output(expected_size);
    base::check(datamunge_image_zlib_decompress(compressed.data(), compressed.size(), out.data(), expected_size));
    return out;
}

std::vector<unsigned char> zlib_decompress(const std::vector<unsigned char>& compressed, InflateLimit limit) {
    unsigned char* out = nullptr;
    std::size_t out_size = 0;
    base::check(datamunge_image_zlib_decompress_limited(compressed.data(), compressed.size(), limit.max_output, &out, &out_size));
    return take_buffer(out, out_size);
}

std::vector<unsigned char> deflate_compress(const std::vector<unsigned char>& data, int level) {
    unsigned char* out = nullptr;
    std::size_t out_size = 0;
    base::check(datamunge_image_deflate_compress(data.data(), data.size(), level, &out, &out_size));
    return take_buffer(out, out_size);
}

std::vector<unsigned char> zlib_compress(const std::vector<unsigned char>& data, int level) {
    unsigned char* out = nullptr;
    std::size_t out_size = 0;
    base::check(datamunge_image_zlib_compress(data.data(), data.size(), level, &out, &out_size));
    return take_buffer(out, out_size);
}

} // namespace datamunge::image::detail
