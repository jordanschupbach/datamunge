/** @file extended_euclidean.h
 *  @brief Signed-input extended Euclid with unsigned gcd certificates, work counts and raw rows.
 *
 *  The recurrence (old_r, r) = (a, b), q = old_r / r (truncating), runs in signed 128-bit
 *  arithmetic; the final row is sign-normalized so the gcd is nonnegative. Requires a compiler
 *  with the __int128 extension (GCC, Clang), like the C++ API.
 *
 *  C++: datamunge/algorithms/extended_euclidean.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_EXTENDED_EUCLIDEAN_H
#define DATAMUNGE_ALGORITHMS_EXTENDED_EUCLIDEAN_H

#include <datamunge/algorithms/integer_arithmetic.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Legacy signed gcd and Bezout coefficients. */
typedef struct datamunge_algorithms_ExtendedGcd {
  int64_t gcd; /**< Nonnegative gcd. */
  int64_t x;   /**< Coefficient of the first input. */
  int64_t y;   /**< Coefficient of the second input. */
} datamunge_algorithms_ExtendedGcd;

/** @brief Unsigned gcd (may be 2^63) and signed Bezout coefficients. */
typedef struct datamunge_algorithms_ExtendedGcdCertificate {
  uint64_t gcd; /**< Nonnegative gcd. */
  int64_t x;    /**< Coefficient of a. */
  int64_t y;    /**< Coefficient of b. */
} datamunge_algorithms_ExtendedGcdCertificate;

/** @brief Divisions, coefficient updates and final sign normalization. */
typedef struct datamunge_algorithms_EuclidWork {
  size_t divisions;           /**< Quotient/remainder iterations. */
  size_t coefficient_updates; /**< Two per division. */
  bool sign_normalized;       /**< True if the final raw gcd was negative and was flipped. */
} datamunge_algorithms_EuclidWork;

/** @brief Certificate and work from one execution. */
typedef struct datamunge_algorithms_EuclidOutcome {
  datamunge_algorithms_ExtendedGcdCertificate certificate; /**< Normalized certificate. */
  datamunge_algorithms_EuclidWork work;                    /**< Work counts. */
} datamunge_algorithms_EuclidOutcome;

/** @brief One raw remainder row with its signed-wide coefficients. */
typedef struct datamunge_algorithms_EuclidRow {
  datamunge_algorithms_int128 remainder; /**< Raw signed remainder. */
  datamunge_algorithms_int128 s;         /**< Coefficient of a. */
  datamunge_algorithms_int128 t;         /**< Coefficient of b. */
  datamunge_algorithms_int128 quotient;  /**< Truncating quotient (zero for the two initial rows). */
  bool divided;                          /**< False for the initial rows. */
} datamunge_algorithms_EuclidRow;

/** @brief Raw rows and outcome of one execution. Release with datamunge_algorithms_EuclidTrace_free(). */
typedef struct datamunge_algorithms_EuclidTrace {
  int64_t a;                                /**< First input. */
  int64_t b;                                /**< Second input. */
  datamunge_algorithms_EuclidOutcome outcome; /**< Certificate and work. */
  datamunge_algorithms_EuclidRow* rows;     /**< Rows in execution order (library-allocated). */
  size_t row_count;                         /**< Number of rows. */
  size_t captured_entries;                  /**< Equals row_count. */
} datamunge_algorithms_EuclidTrace;

/** @brief Canonical modular inverse with its Euclid trace. Release with datamunge_algorithms_ModularInverseTrace_free(). */
typedef struct datamunge_algorithms_ModularInverseTrace {
  int64_t value;                          /**< Value being inverted. */
  int64_t modulus;                        /**< Positive modulus. */
  int64_t inverse;                        /**< Inverse in [0, modulus). */
  datamunge_algorithms_EuclidTrace euclid; /**< Trace of Euclid(value, modulus). */
} datamunge_algorithms_ModularInverseTrace;

/** @brief Releases the rows of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_EuclidTrace_free(datamunge_algorithms_EuclidTrace* trace);
/** @brief Releases the rows of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_ModularInverseTrace_free(datamunge_algorithms_ModularInverseTrace* trace);

/** @brief Legacy signed gcd and coefficients.
 *  @return DATAMUNGE_OVERFLOW if the gcd (2^63) or a final coefficient does not fit int64. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_extended_gcd(int64_t a, int64_t b,
                                                                   datamunge_algorithms_ExtendedGcd* out);
/** @brief Unsigned-gcd certificate.
 *  @return DATAMUNGE_OVERFLOW if a final coefficient does not fit int64. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_extended_gcd_certificate(
    int64_t a, int64_t b, datamunge_algorithms_ExtendedGcdCertificate* out);
/** @brief Certificate and work counts.
 *  @return DATAMUNGE_OVERFLOW if a final coefficient does not fit int64. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_extended_gcd_work(int64_t a, int64_t b,
                                                                        datamunge_algorithms_EuclidOutcome* out);
/** @brief Captures every row (max_rows 0 disables the quota).
 *  @return DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_extended_gcd_trace(int64_t a, int64_t b, size_t max_rows,
                                                                         datamunge_algorithms_EuclidTrace* out);
/** @brief Whether @p certificate is a valid gcd and Bezout identity for (a, b) (no overflow). */
DATAMUNGE_C_API bool datamunge_algorithms_bezout_certificate_valid(
    int64_t a, int64_t b, const datamunge_algorithms_ExtendedGcdCertificate* certificate);
/** @brief Canonical inverse of a modulo m in [0, m).
 *  @return DATAMUNGE_INVALID_ARGUMENT if m <= 0 or gcd(a, m) != 1; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_modular_inverse(int64_t a, int64_t m, int64_t* out);
/** @brief Modular inverse with its Euclid trace (max_rows 0 disables the quota).
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_modular_inverse_trace(
    int64_t a, int64_t m, size_t max_rows, datamunge_algorithms_ModularInverseTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EXTENDED_EUCLIDEAN_H */
