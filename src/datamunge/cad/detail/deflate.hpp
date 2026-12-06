/// @file deflate.hpp
/// @brief C++ string adapters for the native CAD DEFLATE codec.
// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

/// @brief Computer-aided design and its file formats.
namespace datamunge::cad {

/// @brief Private CAD implementation details.
namespace detail {

/// @brief Private CAD checksum and compression adapters.
namespace deflate {

/// @brief Updates a reflected CRC-32 checksum.
/// @param crc Previous checksum, or zero for new data.
/// @param data Input bytes.
/// @param len Byte count.
/// @return The updated checksum.
uint32_t Crc32(uint32_t crc, const unsigned char* data, size_t len);

/// @brief Updates an Adler-32 checksum.
/// @param adler Previous checksum, or one for new data.
/// @param data Input bytes.
/// @param len Byte count.
/// @return The updated checksum.
uint32_t Adler32(uint32_t adler, const unsigned char* data, size_t len);

/// @brief Decodes the first raw DEFLATE stream, replacing out with the result or recovered prefix.
/// @param data Compressed bytes.
/// @param len Number of available bytes.
/// @param out Receives the decoded bytes.
/// @param out_consumed Optional compressed byte count, rounded up to a whole byte, or zero on failure.
/// @return True when a final block was decoded.
bool InflateRaw(const unsigned char* data, size_t len, std::string& out, size_t* out_consumed = nullptr);

/// @brief Encodes one raw fixed-Huffman DEFLATE block.
/// @param data Input bytes.
/// @param len Their count.
/// @return The compressed block.
std::string DeflateRaw(const unsigned char* data, size_t len);

/// @brief Decodes a zlib-framed stream with CAD's legacy trailer handling.
/// @param data Compressed bytes.
/// @param len Available bytes, including any bytes beyond the stream.
/// @param out Receives the decoded data or recovered prefix. An invalid header leaves it untouched.
/// @return True when a final block was decoded and the checksum, if present, is correct.
bool InflateZlib(const unsigned char* data, size_t len, std::string& out);

/// @brief Encodes one fixed-Huffman block with a zlib header and Adler-32 trailer.
/// @param data Input bytes.
/// @param len Their count.
/// @return The compressed zlib stream.
std::string DeflateZlib(const unsigned char* data, size_t len);

} // namespace deflate
} // namespace detail
} // namespace datamunge::cad
