/** @file hmac_analysis.h
 *  @brief RFC 4231 HMAC-SHA-256 reference vectors, tag Hamming distance and single-key-bit
 *         avalanche measurements.
 *
 *  C++: datamunge/algorithms/hmac_analysis.hpp wraps this API (hmac_rfc4231_cases,
 *  hmac_tag_distance, hmac_key_avalanche).
 *
 *  Reference: M. Nystrom (2005), RFC 4231, Identifiers and Test Vectors for HMAC-SHA-224,
 *  HMAC-SHA-256, HMAC-SHA-384, and HMAC-SHA-512.
 */
#ifndef DATAMUNGE_ALGORITHMS_HMAC_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HMAC_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of RFC 4231 HMAC-SHA-256 cases. */
#define DATAMUNGE_ALGORITHMS_HMAC_RFC4231_CASES 7

/** @brief One published RFC 4231 case (static storage, never freed). */
typedef struct datamunge_algorithms_HmacReferenceCase {
  size_t case_number;       /**< RFC case number 1..7. */
  const char* key;          /**< Key bytes. */
  size_t key_size;          /**< Their number. */
  const char* message;      /**< Message bytes. */
  size_t message_size;      /**< Their number. */
  const char* expected_hex; /**< Lowercase tag (case 5: its leading 128 bits). */
} datamunge_algorithms_HmacReferenceCase;

/** @brief Distances of every single-bit key mutation.
 *  Release with datamunge_algorithms_HmacKeyAvalanche_free(). */
typedef struct datamunge_algorithms_HmacKeyAvalanche {
  uint8_t baseline[32];   /**< Tag of the original key. */
  size_t* distances;      /**< Tag distance per key bit (byte-major, LSB first; NULL when empty). */
  size_t distance_count;  /**< 8 times the key length. */
  size_t histogram[257];  /**< Frequency of each distance 0..256. */
  bool has_flips;         /**< False for an empty key (summaries are then zero). */
  size_t minimum;         /**< Smallest distance. */
  size_t maximum;         /**< Largest distance. */
  double mean;            /**< Mean distance. */
} datamunge_algorithms_HmacKeyAvalanche;

/** @brief The seven RFC 4231 cases in order.
 *  @return A static array of DATAMUNGE_ALGORITHMS_HMAC_RFC4231_CASES entries. */
DATAMUNGE_C_API const datamunge_algorithms_HmacReferenceCase* datamunge_algorithms_hmac_rfc4231_cases(void);

/** @brief Number of differing bits between two 32-byte tags.
 *  @param a First tag.  @param b Second tag.  @return Hamming distance 0..256. */
DATAMUNGE_C_API size_t datamunge_algorithms_hmac_tag_distance(const uint8_t a[32], const uint8_t b[32]);

/** @brief Releases an avalanche's distances and zeroes it (NULL is ignored). @param a The result. */
DATAMUNGE_C_API void datamunge_algorithms_HmacKeyAvalanche_free(datamunge_algorithms_HmacKeyAvalanche* a);

/** @brief Flips every key bit once and measures the tag distance to the baseline.
 *  @param key Key bytes.  @param key_size Their number.  @param message Message bytes.
 *  @param message_size Their number.  @param max_flips Flip cap (zero disables; C++ default 4096).
 *  @param max_input_bytes HMAC input cap (zero disables; C++ default 1000000).
 *  @param out Receives the result (zeroed on failure).
 *  @return Statuses of datamunge_algorithms_hmac_validate(); DATAMUNGE_LENGTH_ERROR ("HMAC flip
 *          count", "HMAC complete flip cap", "HMAC distance sum"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hmac_key_avalanche(const char* key, size_t key_size,
                                                                         const char* message, size_t message_size,
                                                                         size_t max_flips, size_t max_input_bytes,
                                                                         datamunge_algorithms_HmacKeyAvalanche* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HMAC_ANALYSIS_H */
