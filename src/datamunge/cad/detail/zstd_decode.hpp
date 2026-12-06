// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file zstd_decode.hpp
/// @brief C++ string adapter for the native CAD Zstandard decoder.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

/// @brief CAD Zstandard compatibility entry points.
namespace datamunge::cad::detail::zstd {

/// @brief Tests for a standard or skippable Zstandard frame prefix.
/// @param data Borrowed input bytes.
/// @param len Number of readable bytes.
/// @return True if the input starts with a recognized frame magic.
bool LooksLikeZstd(const unsigned char *data, size_t len);

/// @brief Appends every decoded frame and preserves the decoded prefix on failure.
///
/// The decoder supports raw, RLE, Huffman, and FSE payloads and verifies frame checksums.
/// @param data Borrowed compressed input, disjoint from output storage.
/// @param len Number of readable input bytes.
/// @param out String that receives decoded bytes after its existing prefix.
/// @param error Optional destination for the diagnostic. Success leaves it untouched.
/// @param max_output Total output limit including the prefix, or zero for unlimited output.
/// @return True on success or false for an unsupported stream, bad bytes, or a size limit.
/// @throws std::bad_alloc If output or literal storage cannot be allocated.
/// @throws std::length_error If required string storage cannot be represented.
/// @see https://www.rfc-editor.org/rfc/rfc8878.html
bool Decompress(const unsigned char *data, size_t len, std::string &out, std::string *error = nullptr,
                size_t max_output = 0);

/// @brief Computes the XXH64 content hash.
/// @param data Borrowed bytes, or null for an empty input.
/// @param len Number of readable bytes.
/// @param seed Initial hash seed.
/// @return The 64-bit hash.
uint64_t Xxh64(const unsigned char *data, size_t len, uint64_t seed);

} // namespace datamunge::cad::detail::zstd
