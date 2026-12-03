/** @file lfsr.h
 *  @brief Linear-feedback shift registers: generation, period search, correlation scan,
 *         Berlekamp-Massey linear complexity profile, the Geffe combiner and bit helpers.
 *
 *  A connection polynomial is {c_0 = 1, c_1, ..., c_L}; the sequence obeys
 *  s_i = XOR_{j=1..L} c_j s_{i-j}. Bits are ints (only bit 0 is used).
 *
 *  C++: datamunge/algorithms/lfsr.hpp wraps this API (datamunge::algorithms::lfsr_sequence,
 *  lfsr_period, lfsr_seed, lfsr_correlation_scan, linear_complexity_profile,
 *  expected_linear_complexity, geffe_sequence, bytes_to_bits, bits_to_bytes, xor_bits).
 *
 *  Reference: R. A. Rueppel (1986), Analysis and Design of Stream Ciphers, Springer.
 */
#ifndef DATAMUNGE_ALGORITHMS_LFSR_H
#define DATAMUNGE_ALGORITHMS_LFSR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief First @p n output bits of the register (the seed bits come first).
 *  @param connection Connection polynomial (connection[0] must be 1).
 *  @param connection_size Its length L + 1.
 *  @param seed L initial bits.
 *  @param seed_size Must equal L.
 *  @param n Output length.
 *  @param out Caller buffer for n bits (may be NULL when n is 0).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lfsr_sequence(const int* connection, size_t connection_size,
                                                                    const int* seed, size_t seed_size, size_t n,
                                                                    int* out);

/** @brief Period of the state sequence, or 0 if not found within @p max_steps (C++ default 2^32).
 *  @param connection Connection polynomial {1, ..., 1} with at most 62 stages.
 *  @param connection_size Its length.
 *  @param seed Nonzero seed with one bit per stage.
 *  @param seed_size Its length.
 *  @param max_steps Step limit.
 *  @param out Receives the period.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lfsr_period(const int* connection, size_t connection_size,
                                                                  const int* seed, size_t seed_size,
                                                                  long long max_steps, long long* out);

/** @brief Bit i of @p code for i < length.
 *  @param code Packed seed.
 *  @param length Bits (negative yields none).
 *  @param out Caller buffer for max(length, 0) bits. */
DATAMUNGE_C_API void datamunge_algorithms_lfsr_seed(long long code, int length, int* out);

/** @brief Agreement count of every seed's output with @p observed (entries other than 0/1 are ignored).
 *  @param connection Connection polynomial with 1 to 30 stages.
 *  @param connection_size Its length L + 1.
 *  @param observed Observed bits.
 *  @param observed_size Their count.
 *  @param score Caller buffer for 2^L scores, indexed by packed seed.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_lfsr_correlation_scan(const int* connection,
                                                                            size_t connection_size,
                                                                            const int* observed,
                                                                            size_t observed_size, int* score);

/** @brief Linear complexity of every prefix (Berlekamp-Massey).
 *  @param s Bits.
 *  @param n Their count.
 *  @param profile Caller buffer for n values.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_linear_complexity_profile(const int* s, size_t n, int* profile);

/** @brief Rueppel's mean linear complexity of @p n fair bits.
 *  @param n Length.
 *  @return The expectation. */
DATAMUNGE_C_API double datamunge_algorithms_expected_linear_complexity(size_t n);

/** @brief Geffe combiner z = x2 ? x1 : x3 over the common length.
 *  @param x1 First input.
 *  @param n1 Its length.
 *  @param x2 Selector.
 *  @param n2 Its length.
 *  @param x3 Third input.
 *  @param n3 Its length.
 *  @param out Caller buffer for min(n1, n2, n3) bits. */
DATAMUNGE_C_API void datamunge_algorithms_geffe_sequence(const int* x1, size_t n1, const int* x2, size_t n2,
                                                         const int* x3, size_t n3, int* out);

/** @brief Most-significant-first bits of each byte.
 *  @param text Bytes.
 *  @param out Caller buffer for 8 text.size bits. */
DATAMUNGE_C_API void datamunge_algorithms_bytes_to_bits(datamunge_text text, int* out);

/** @brief Packs bits most-significant-first (a partial last byte is zero-padded).
 *  @param bits Bits.
 *  @param n Their count.
 *  @param out Caller buffer for (n + 7) / 8 bytes. */
DATAMUNGE_C_API void datamunge_algorithms_bits_to_bytes(const int* bits, size_t n, char* out);

/** @brief Bitwise XOR over the common length.
 *  @param a First bits.
 *  @param na Their count.
 *  @param b Second bits.
 *  @param nb Their count.
 *  @param out Caller buffer for min(na, nb) bits. */
DATAMUNGE_C_API void datamunge_algorithms_xor_bits(const int* a, size_t na, const int* b, size_t nb, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LFSR_H */
