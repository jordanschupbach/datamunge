/** @file sqrt_digits.h
 *  @brief Exact digit-by-digit (paired-digit) decimal square roots of 64-bit integers, with the
 *         root prefix and remainder after every step.
 *
 *  C++: datamunge/algorithms/sqrt_digits.hpp wraps this API (datamunge::algorithms::
 *  sqrt_digits_run, sqrt_digits_trace, digit_by_digit_sqrt).
 */
#ifndef DATAMUNGE_ALGORITHMS_SQRT_DIGITS_H
#define DATAMUNGE_ALGORITHMS_SQRT_DIGITS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Digit and capture policies (zero disables a policy). */
typedef struct datamunge_algorithms_SqrtDigitsOptions {
  size_t max_fractional_digits;  /**< Requested fractional digits (default 4096). */
  size_t max_history_characters; /**< Captured root/remainder characters plus records (default 1000000). */
} datamunge_algorithms_SqrtDigitsOptions;

/** @brief The default policies (4096 digits, 1000000 history characters).
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SqrtDigitsOptions datamunge_algorithms_SqrtDigitsOptions_default(void) {
  datamunge_algorithms_SqrtDigitsOptions o = {4096, 1000000};
  return o;
}

/** @brief One extraction step of a trace. */
typedef struct datamunge_algorithms_SqrtDigit {
  size_t step;           /**< Zero-based integer/fractional digit step. */
  int pair;              /**< Brought-down pair (zero for fractional digits). */
  int digit;             /**< Largest fitting candidate 0..9. */
  char* prefix;          /**< NUL-terminated root prefix after this step (no point). */
  size_t prefix_size;    /**< Length of @c prefix. */
  char* remainder;       /**< NUL-terminated exact remainder after the subtraction. */
  size_t remainder_size; /**< Length of @c remainder. */
} datamunge_algorithms_SqrtDigit;

/** @brief Result of a run. Release the members with datamunge_algorithms_SqrtDigitsRun_free(). */
typedef struct datamunge_algorithms_SqrtDigitsRun {
  char* digits;           /**< NUL-terminated truncated expansion (keeps the point for zero fractional digits). */
  size_t digits_size;     /**< Length of @c digits. */
  size_t candidate_tests; /**< Descending digit product comparisons. */
  datamunge_algorithms_SqrtDigit* history; /**< Steps (trace only; else NULL). */
  size_t history_count;                    /**< Number of steps recorded. */
} datamunge_algorithms_SqrtDigitsRun;

/** @brief Releases a run's members and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SqrtDigitsRun_free(datamunge_algorithms_SqrtDigitsRun* run);

/** @brief Truncated decimal square root of @p n with @p fractional_digits digits after the point.
 *  @param n Radicand.
 *  @param fractional_digits Requested fractional digits (nonnegative).
 *  @param options Policies.
 *  @param capture Whether to record every step.
 *  @param[out] out The run (release with datamunge_algorithms_SqrtDigitsRun_free()); untouched on error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("sqrt digits: negative count");
 *          DATAMUNGE_LENGTH_ERROR ("sqrt digits: count", "sqrt digits: history capacity",
 *          "sqrt digits: history"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sqrt_digits_run(uint64_t n, int fractional_digits,
                                                                      const datamunge_algorithms_SqrtDigitsOptions* options,
                                                                      bool capture, datamunge_algorithms_SqrtDigitsRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SQRT_DIGITS_H */
