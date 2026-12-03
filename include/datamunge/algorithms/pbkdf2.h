/** @file pbkdf2.h
 *  @brief PBKDF2-HMAC-SHA-256 (RFC 8018) with HMAC-call and history policies and an optional
 *         per-round chain trace.
 *
 *  C++: datamunge/algorithms/pbkdf2.hpp wraps this API (pbkdf2_hmac_sha256_run,
 *  pbkdf2_hmac_sha256_trace, pbkdf2_hmac_sha256, pbkdf2_hmac_sha256_hex).
 *
 *  Reference: K. Moriarty, B. Kaliski and A. Rusch (2017), RFC 8018, PKCS #5 v2.1, section 5.2.
 */
#ifndef DATAMUNGE_ALGORITHMS_PBKDF2_H
#define DATAMUNGE_ALGORITHMS_PBKDF2_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Limits; zero disables (C++ defaults 1000000 each). */
typedef struct datamunge_algorithms_Pbkdf2Options {
  size_t max_hmac_calls;    /**< Planned HMAC call cap. */
  size_t max_trace_entries; /**< Retained chain-record cap (trace only). */
} datamunge_algorithms_Pbkdf2Options;

/** @brief One HMAC iteration of one output block. */
typedef struct datamunge_algorithms_Pbkdf2Step {
  uint32_t block;          /**< One-based output block. */
  uint32_t round;          /**< One-based iteration within the block. */
  uint8_t u[32];           /**< HMAC output U_j. */
  uint8_t accumulator[32]; /**< Running XOR after U_j. */
} datamunge_algorithms_Pbkdf2Step;

/** @brief Derived key, call count and optional history.
 *  Release with datamunge_algorithms_Pbkdf2Run_free(). */
typedef struct datamunge_algorithms_Pbkdf2Run {
  uint8_t* key;                           /**< Derived key (NULL when empty). */
  size_t key_size;                        /**< Its length. */
  size_t hmac_calls;                      /**< HMAC calls performed. */
  datamunge_algorithms_Pbkdf2Step* steps; /**< Chain records (trace only, else NULL). */
  size_t step_count;                      /**< Number of records. */
} datamunge_algorithms_Pbkdf2Run;

/** @brief The C++ default options. @return {1000000, 1000000}. */
DATAMUNGE_C_API datamunge_algorithms_Pbkdf2Options datamunge_algorithms_Pbkdf2Options_default(void);

/** @brief Releases a run's arrays and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_Pbkdf2Run_free(datamunge_algorithms_Pbkdf2Run* run);

/** @brief Derives @p dk_len bytes.
 *  @param password Password bytes.  @param password_size Their number.
 *  @param salt Salt bytes.  @param salt_size Their number.
 *  @param iterations Positive iteration count.  @param dk_len Key length.
 *  @param options Limits (NULL = defaults).  @param trace Whether to record every iteration.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT "PBKDF2 iterations must be positive"; DATAMUNGE_LENGTH_ERROR
 *          ("PBKDF2 standard length/work range", "PBKDF2 work/history policy", "PBKDF2 salt suffix
 *          range"); statuses of datamunge_algorithms_hmac_sha256_run(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pbkdf2_hmac_sha256_run(
    const char* password, size_t password_size, const char* salt, size_t salt_size, uint32_t iterations,
    size_t dk_len, const datamunge_algorithms_Pbkdf2Options* options, bool trace,
    datamunge_algorithms_Pbkdf2Run* out);

/** @brief Lowercase hexadecimal key derived with default options.
 *  @param password Password bytes.  @param password_size Their number.
 *  @param salt Salt bytes.  @param salt_size Their number.
 *  @param iterations Positive iteration count.  @param dk_len Key length in bytes.
 *  @param out Receives a NUL-terminated string of 2 dk_len digits (release with datamunge_free).
 *  @return DATAMUNGE_LENGTH_ERROR "PBKDF2 hex capacity"; statuses of
 *          datamunge_algorithms_pbkdf2_hmac_sha256_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pbkdf2_hmac_sha256_hex(const char* password,
                                                                             size_t password_size, const char* salt,
                                                                             size_t salt_size, uint32_t iterations,
                                                                             size_t dk_len, char** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PBKDF2_H */
