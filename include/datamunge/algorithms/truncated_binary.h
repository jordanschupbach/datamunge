/** @file truncated_binary.h
 *  @brief Truncated binary codes for a known alphabet size n: encode and checked decode.
 *
 *  With k = floor(log2 n) and u = 2^(k+1) - n, the first u symbols take k bits and the rest
 *  k + 1 bits (offset by u). Bits are stored one per byte, 0 or 1.
 *
 *  C++: datamunge/algorithms/truncated_binary.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_H
#define DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Longest codeword in bits. */
#define DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_MAX_BITS 64

/** @brief Encodes one symbol.
 *  @param v Symbol, v < n.  @param n Alphabet size, positive.
 *  @param out Receives the codeword bits, most significant first (buffer of 64 bytes).
 *  @param width Receives the codeword length (0 when n is 1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("truncated binary: invalid symbol/alphabet"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_truncated_binary_encode_value(
    uint64_t v, uint64_t n, unsigned char out[DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_MAX_BITS], size_t* width);

/** @brief Encodes a symbol sequence into one bit stream.
 *  @param values Symbols (may be NULL when @p count is 0).  @param count Number of symbols.
 *  @param n Alphabet size.
 *  @param bits Receives the 0/1 bytes (NULL when empty); release with datamunge_free().
 *  @param bit_count Receives the number of bits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("zero alphabet",
 *          "truncated binary: invalid symbol/alphabet"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_truncated_binary_encode(const uint64_t* values, size_t count,
                                                                              uint64_t n, unsigned char** bits,
                                                                              size_t* bit_count);

/** @brief Decodes exactly @p count symbols, requiring the whole stream to be consumed.
 *  @param bits 0/1 bytes (nonzero counts as 1; may be NULL when @p bit_count is 0).
 *  @param bit_count Number of bits.  @param n Alphabet size.  @param count Symbols to decode.
 *  @param out Caller buffer of @p count symbols.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("invalid alphabet/count", "truncated stream",
 *          "trailing bits"); DATAMUNGE_LENGTH_ERROR ("decode count limit", count > 1000000). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_truncated_binary_decode(const unsigned char* bits,
                                                                              size_t bit_count, uint64_t n,
                                                                              int count, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRUNCATED_BINARY_H */
