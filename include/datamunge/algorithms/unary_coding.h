/** @file unary_coding.h
 *  @brief Unary coding (n ones then a zero) with a 1000000-bit stream budget.
 *
 *  Bits are stored one per byte, 0 or 1.
 *
 *  C++: datamunge/algorithms/unary_coding.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_UNARY_CODING_H
#define DATAMUNGE_ALGORITHMS_UNARY_CODING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Encodes one word after checking the stream budget.
 *  @param n Value.  @param existing Bits already in the stream (counts toward the budget).
 *  @param out Receives n + 1 bits, or NULL to only validate.
 *  @param width Receives n + 1.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("unary bit limit", existing + n + 1 > 1000000). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_unary_encode_value(uint64_t n, size_t existing, unsigned char* out,
                                                                         size_t* width);

/** @brief Encodes values into one stream.
 *  @param values Values (may be NULL when @p count is 0).  @param count Number of values.
 *  @param bits Receives the 0/1 bytes (NULL when empty); release with datamunge_free().
 *  @param bit_count Receives the number of bits.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("unary bit limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_unary_encode(const uint64_t* values, size_t count,
                                                                   unsigned char** bits, size_t* bit_count);

/** @brief Decodes exactly @p count words, requiring the whole stream to be consumed.
 *  @param bits 0/1 bytes (nonzero counts as 1; may be NULL when @p bit_count is 0).
 *  @param bit_count Number of bits.  @param count Words to decode.
 *  @param out Caller buffer of @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative unary count", "missing unary delimiter",
 *          "trailing unary bits"); DATAMUNGE_LENGTH_ERROR ("unary limit": count or bits over 1000000). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_unary_decode(const unsigned char* bits, size_t bit_count, int count,
                                                                   uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UNARY_CODING_H */
