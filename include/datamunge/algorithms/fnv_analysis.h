/** @file fnv_analysis.h
 *  @brief FNV-1a bucket censuses (bucket and full-hash collision pairs), summaries, a bucket
 *         plot written into a plot builder, fixed key sets and single-bit-flip sensitivity.
 *
 *  C++: datamunge/algorithms/fnv_analysis.hpp wraps this API (fnv_trace_table() stays C++:
 *  DataFrame assembly and hexadecimal formatting of an FNVTrace).
 */
#ifndef DATAMUNGE_ALGORITHMS_FNV_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_FNV_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Bucket occupancy and collision counts. Release with
 *         datamunge_algorithms_FNVBucketProfile_free(). */
typedef struct datamunge_algorithms_FNVBucketProfile {
  unsigned bits;          /**< Hash width, 32 or 64. */
  size_t keys;            /**< Records, duplicates included. */
  size_t distinct_keys;   /**< Distinct byte strings. */
  size_t bytes;           /**< Bytes hashed. */
  uint64_t bucket_pairs;  /**< Unordered record pairs sharing a bucket. */
  uint64_t hash_pairs;    /**< Unordered distinct-key pairs sharing the full hash. */
  size_t* counts;         /**< Records per bucket (library-allocated). */
  size_t buckets;         /**< Number of buckets. */
} datamunge_algorithms_FNVBucketProfile;

/** @brief Releases the counts of @p p (NULL is ignored) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_FNVBucketProfile_free(datamunge_algorithms_FNVBucketProfile* p);

/** @brief Census of @p keys over @p buckets buckets (full-width hash modulo buckets).
 *  @param keys Keys (raw bytes).  @param nkeys Their number.
 *  @param buckets Positive bucket count.  @param bits 32 or 64.
 *  @param out Receives the profile (zeroed first).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fnv_bucket_profile: width or bucket
 *          count"); DATAMUNGE_LENGTH_ERROR ("fnv_bucket_profile: bucket capacity", "...: byte
 *          count", "...: bucket pairs", "...: hash pairs"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fnv_bucket_profile(const datamunge_text* keys, size_t nkeys,
                                                                         size_t buckets, unsigned bits,
                                                                         datamunge_algorithms_FNVBucketProfile* out);

/** @brief Summary row of a profile: bits, keys, distinct_keys, bytes, buckets, occupied,
 *         max_load, mean_load, bucket_pairs, hash_pairs, iid_expected_bucket_pairs
 *         (n (n - 1) / (2 B); undefined quantities are 0).
 *  @param p The profile (counts may be NULL when buckets is 0).  @param out Receives 11 values. */
DATAMUNGE_C_API void datamunge_algorithms_fnv_bucket_summary(const datamunge_algorithms_FNVBucketProfile* p,
                                                             double out[11]);

/** @brief Bars of the bucket counts with their mean as a red horizontal line.
 *  @param p Builder (normally an empty plot).  @param profile The profile.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("FNVBucketProfile::plot: no buckets");
 *          DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fnv_bucket_plot(datamunge_plot_PlotBuilder* p,
                                                                      const datamunge_algorithms_FNVBucketProfile* profile);

/** @brief The report's 32 lowercase example words, in order.
 *  @param count Receives 32.  @return Static NUL-terminated strings. */
DATAMUNGE_C_API const char* const* datamunge_algorithms_fnv_example_words(size_t* count);

/** @brief The one-byte keys whose low @p low_bits bits equal @p residue, in byte order.
 *  @param low_bits 0..8.  @param residue Below 2^low_bits.
 *  @param out Receives the bytes (up to 256).  @param count Receives 256 / 2^low_bits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fnv_byte_keys: residue or bit count"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fnv_byte_keys(unsigned low_bits, unsigned residue,
                                                                    unsigned char* out, size_t* count);

/** @brief Flips each input bit (byte-major, least significant first) and counts the changed
 *         output bits against the unflipped hash.
 *  @param data Bytes.  @param n Their number.  @param bits 32 or 64.
 *  @param max_rows Row quota; 0 disables it.
 *  @param out Receives 4 * rows values, column-major: input_bit, byte, bit, changed_output_bits
 *         (library-allocated, NULL when empty; release with datamunge_free()).
 *  @param rows Receives 8 n.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fnv_bit_flips: width");
 *          DATAMUNGE_LENGTH_ERROR ("fnv_bit_flips: row count", "fnv_bit_flips: whole row
 *          quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_fnv_bit_flips(const unsigned char* data, size_t n, unsigned bits,
                                                                    size_t max_rows, double** out, size_t* rows);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FNV_ANALYSIS_H */
