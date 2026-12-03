#pragma once

#include <datamunge/image/detail/crc32.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace datamunge::image::detail {

/// @brief The standard reflected CRC-32 (IEEE 802.3) lookup table -- polynomial 0xEDB88320,
///        the same algorithm PNG's own spec (Annex D) and zlib's crc32() use. Built once, at
///        program startup, from the bit-reversed polynomial.
[[nodiscard]] inline const std::array<std::uint32_t, 256>& crc32_table() {
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        const std::uint32_t* c = datamunge_image_crc32_table();
        for (std::size_t n = 0; n < 256; ++n) t[n] = c[n];
        return t;
    }();
    return table;
}

/// @brief The CRC-32 of @p data, continuing from a previous partial checksum @p crc (pass 0 to
///        start a new checksum) -- the incremental-update form needed to checksum a PNG
///        chunk's type and data as two separate calls without concatenating them first.
[[nodiscard]] inline std::uint32_t crc32_update(std::uint32_t crc, const unsigned char* data, std::size_t length) {
    return datamunge_image_crc32_update(crc, data, length);
}

} // namespace datamunge::image::detail
