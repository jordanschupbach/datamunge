/** @file checksums.h
 *  @brief Adler-32 (RFC 1950): incremental update, combination, rolling windows and a
 *         wrapped-normal collision model.
 *
 *  C++: datamunge/algorithms/checksums.hpp wraps this API (datamunge::algorithms::adler32_update,
 *  adler32, adler32_combine, adler32_roll, adler32_windows, adler32_collision_probability).
 */
#ifndef DATAMUNGE_ALGORITHMS_CHECKSUMS_H
#define DATAMUNGE_ALGORITHMS_CHECKSUMS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The Adler-32 modulus 65521, the largest prime below 2^16. */
#define DATAMUNGE_ALGORITHMS_ADLER32_MODULUS 65521U
/** @brief Longest byte run summed before reducing modulo 65521 (zlib's NMAX). */
#define DATAMUNGE_ALGORITHMS_ADLER32_NMAX 5552U

/** @brief Continues an Adler-32 checksum over @p n bytes.
 *  @param adler The checksum so far (1 for the empty message).
 *  @param data The bytes that follow (may be NULL when @p n is 0).
 *  @param n Number of bytes.
 *  @return The updated checksum. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_adler32_update(uint32_t adler, const unsigned char* data, size_t n);

/** @brief Adler-32 of @p n bytes (adler32_update starting from 1).
 *  @param data The bytes (may be NULL when @p n is 0).
 *  @param n Number of bytes.
 *  @return The checksum. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_adler32(const unsigned char* data, size_t n);

/** @brief Adler-32 of a concatenation from the two parts' checksums (zlib adler32_combine).
 *  @param adler1 Checksum of the first message.
 *  @param adler2 Checksum of the second message.
 *  @param length2 Length of the second message in bytes.
 *  @return The combined checksum. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_adler32_combine(uint32_t adler1, uint32_t adler2, uint64_t length2);

/** @brief Slides the Adler-32 of a @p window byte window one byte along.
 *  @param adler Checksum of the current window.
 *  @param window Window length in bytes.
 *  @param out_byte The byte leaving the window.
 *  @param in_byte The byte entering the window.
 *  @return The checksum of the shifted window. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_adler32_roll(uint32_t adler, size_t window, unsigned char out_byte,
                                                           unsigned char in_byte);

/** @brief Adler-32 of every @p window byte window of @p data, by start position.
 *  @param data The bytes.
 *  @param n Number of bytes.
 *  @param window Window length (at least 1).
 *  @param out Caller buffer of `n - window + 1` entries (nothing is written when n < window).
 *  @param count Receives the number of checksums written (0 when n < window).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("adler32_windows: window must be at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adler32_windows(const unsigned char* data, size_t n,
                                                                      size_t window, uint32_t* out, size_t* count);

/** @brief Approximate probability that two independent random @p length byte messages share
 *         their Adler-32 (bivariate wrapped-normal model).
 *  @param length Message length, at least 3.
 *  @param byte_variance Variance of one byte, positive (uniform byte: 65535/12).
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("adler32_collision_probability: length must be
 *          at least 3", "adler32_collision_probability: byte_variance must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_adler32_collision_probability(uint64_t length,
                                                                                    double byte_variance, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHECKSUMS_H */
