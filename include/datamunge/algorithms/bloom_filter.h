/** @file bloom_filter.h
 *  @brief Packed Bloom membership filter over uint64 keys with SplitMix64 double-hash probes,
 *         plus the FNV-1a string hash used to derive keys.
 *
 *  C++: datamunge/algorithms/bloom_filter.hpp wraps this API (datamunge::algorithms::BloomFilter,
 *  bloom_hash64).
 *
 *  Probes: h1 = splitmix(key), h2 = splitmix(key ^ 0x9E3779B97F4A7C15) | 1; probe i is
 *  (h1 + i*h2) mod 2^64, reduced modulo m.
 *
 *  References: Bloom (1970), doi:10.1145/362686.362692; Kirsch and Mitzenmacher (2008),
 *  doi:10.1002/rsa.20208; RFC 9923 (FNV-1a).
 */
#ifndef DATAMUNGE_ALGORITHMS_BLOOM_FILTER_H
#define DATAMUNGE_ALGORITHMS_BLOOM_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque Bloom filter (packed bits, logical size m, k probes). Release with
 *         datamunge_algorithms_BloomFilter_free(). Not internally synchronised. */
typedef struct datamunge_algorithms_BloomFilter datamunge_algorithms_BloomFilter;

/** @brief Creates an empty filter.
 *  @param num_bits Positive logical bit count m.
 *  @param num_hashes Positive probe count k.
 *  @param out Receives the filter.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bloom dimensions must be positive") if
 *          either count is nonpositive; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BloomFilter_create(int num_bits, int num_hashes,
                                                                         datamunge_algorithms_BloomFilter** out);

/** @brief Copies a filter (independent state).
 *  @param filter The source.
 *  @param out Receives the copy.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BloomFilter_clone(const datamunge_algorithms_BloomFilter* filter,
                                                                        datamunge_algorithms_BloomFilter** out);

/** @brief Releases a filter (NULL is ignored).
 *  @param filter The filter. */
DATAMUNGE_C_API void datamunge_algorithms_BloomFilter_free(datamunge_algorithms_BloomFilter* filter);

/** @brief Sets every probe bit of @p key.
 *  @param filter The filter.
 *  @param key Any uint64 key. */
DATAMUNGE_C_API void datamunge_algorithms_BloomFilter_add(datamunge_algorithms_BloomFilter* filter, uint64_t key);

/** @brief Whether every probe bit of @p key is set (false proves absence).
 *  @param filter The filter.
 *  @param key Any uint64 key.
 *  @return Possibly present when true, definitely absent when false. */
DATAMUNGE_C_API bool datamunge_algorithms_BloomFilter_maybe_contains(const datamunge_algorithms_BloomFilter* filter,
                                                                     uint64_t key);

/** @brief Writes the k probe positions of @p key in probe order (not deduplicated).
 *  @param filter The filter.
 *  @param key Any uint64 key.
 *  @param positions Receives num_hashes() values in [0, num_bits()). */
DATAMUNGE_C_API void datamunge_algorithms_BloomFilter_probe_positions(const datamunge_algorithms_BloomFilter* filter,
                                                                      uint64_t key, int* positions);

/** @brief Reads one logical bit.
 *  @param filter The filter.
 *  @param position Zero-based position.
 *  @param out Receives whether the bit is set.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE ("Bloom bit position out of range") if
 *          position is negative or >= num_bits(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BloomFilter_bit_is_set(const datamunge_algorithms_BloomFilter* filter,
                                                                             int position, bool* out);

/** @brief Fraction of logical bits set.
 *  @param filter The filter.
 *  @return Set bits divided by m. */
DATAMUNGE_C_API double datamunge_algorithms_BloomFilter_fill_ratio(const datamunge_algorithms_BloomFilter* filter);

/** @brief Approximate false-positive rate (1 - exp(-k n / m))^k of the independent-hash model.
 *  @param filter The filter.
 *  @param n Number of distinct inserted keys.
 *  @param out Receives the probability.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("Bloom insertion count must be
 *          nonnegative") if n < 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BloomFilter_expected_false_positive_rate(
    const datamunge_algorithms_BloomFilter* filter, int n, double* out);

/** @brief Logical bit count m.
 *  @param filter The filter.
 *  @return m. */
DATAMUNGE_C_API int datamunge_algorithms_BloomFilter_num_bits(const datamunge_algorithms_BloomFilter* filter);

/** @brief Probe count k.
 *  @param filter The filter.
 *  @return k. */
DATAMUNGE_C_API int datamunge_algorithms_BloomFilter_num_hashes(const datamunge_algorithms_BloomFilter* filter);

/** @brief Number of distinct set logical bits.
 *  @param filter The filter.
 *  @return The count. */
DATAMUNGE_C_API size_t datamunge_algorithms_BloomFilter_num_set_bits(const datamunge_algorithms_BloomFilter* filter);

/** @brief Payload size in bytes, 8 * ceil(m / 64).
 *  @param filter The filter.
 *  @return The byte count. */
DATAMUNGE_C_API size_t datamunge_algorithms_BloomFilter_storage_bytes(const datamunge_algorithms_BloomFilter* filter);

/** @brief Rounded continuous optimum (m/n) ln 2, at least one (one for n = 0).
 *  @param m Positive bit budget.
 *  @param n Nonnegative expected key count.
 *  @param out Receives the probe count.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("Bloom sizing requires m>0 and n>=0"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_BloomFilter_optimal_num_hashes(int m, int n, int* out);

/** @brief Standard 64-bit FNV-1a hash of all bytes of @p s.
 *  @param s Arbitrary bytes (embedded NUL allowed).
 *  @return The hash; the offset basis for empty input. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_bloom_hash64(datamunge_text s);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BLOOM_FILTER_H */
