/** @file hex_encoding.h
 *  @brief Lowercase hexadecimal encoding of byte strings.
 *
 *  C++: datamunge/algorithms/hex_encoding.hpp wraps this API (datamunge::algorithms::to_hex).
 */
#ifndef DATAMUNGE_ALGORITHMS_HEX_ENCODING_H
#define DATAMUNGE_ALGORITHMS_HEX_ENCODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Largest byte count accepted by datamunge_algorithms_to_hex() (the encoded size must
 *         fit a std::string: (PTRDIFF_MAX - 1) / 2 / 2). */
DATAMUNGE_C_API size_t datamunge_algorithms_to_hex_max_bytes(void);

/** @brief Writes the lowercase hexadecimal encoding of @p bytes (high nibble first) into @p out.
 *  @param bytes The bytes (NUL bytes included).
 *  @param out Caller buffer of at least 2 * bytes.size characters; no terminator is written. */
DATAMUNGE_C_API void datamunge_algorithms_to_hex_into(datamunge_text bytes, char* out);

/** @brief Lowercase hexadecimal encoding of @p bytes in a library-allocated string.
 *  @param bytes The bytes (NUL bytes included).
 *  @param out Receives a NUL-terminated string of 2 * bytes.size characters; release with
 *         datamunge_free().
 *  @return DATAMUNGE_LENGTH_ERROR ("to_hex: encoded size exceeds string capacity") when
 *          bytes.size exceeds datamunge_algorithms_to_hex_max_bytes(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_to_hex(datamunge_text bytes, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HEX_ENCODING_H */
