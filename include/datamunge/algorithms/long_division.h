/** @file long_division.h
 *  @brief Checked fixed-width (64-bit) binary long division with optional bit-step capture.
 *
 *  C++: datamunge/algorithms/long_division.hpp wraps this API (datamunge::algorithms::long_division,
 *  long_division_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_LONG_DIVISION_H
#define DATAMUNGE_ALGORITHMS_LONG_DIVISION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Quotient, remainder and processed bit count (C++: DivResult). */
typedef struct datamunge_algorithms_DivResult {
  uint64_t quotient;  /**< Floor of dividend / divisor. */
  uint64_t remainder; /**< Remainder, below the divisor. */
  int iterations;     /**< Processed bits (64 on success). */
} datamunge_algorithms_DivResult;

/** @brief One shift/compare/subtract bit step (C++: LongDivisionStep). */
typedef struct datamunge_algorithms_LongDivisionStep {
  int bit;            /**< Dividend bit position, 63 down to 0. */
  uint64_t before;    /**< Remainder before bringing down the bit. */
  uint64_t trial;     /**< Remainder after bringing down the bit. */
  bool subtracted;    /**< Whether trial >= divisor. */
  uint64_t quotient;  /**< Quotient bits accumulated so far. */
  uint64_t remainder; /**< Remainder after the optional subtraction. */
} datamunge_algorithms_LongDivisionStep;

/** @brief Divides in 64 shift/compare/subtract steps.
 *  @param dividend Dividend.
 *  @param divisor Divisor (nonzero).
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("long division: zero divisor"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_long_division(uint64_t dividend, uint64_t divisor,
                                                                    datamunge_algorithms_DivResult* out);

/** @brief The same division, recording all 64 steps into a caller buffer.
 *  @param dividend Dividend.
 *  @param divisor Divisor (nonzero).
 *  @param max_entries Logical capture quota (2 inputs + 64 steps), 0 for no limit.
 *  @param out Receives the result.
 *  @param steps Caller buffer of 64 steps.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("long division: zero divisor");
 *          DATAMUNGE_LENGTH_ERROR ("long division: trace quota") for a nonzero quota below 66. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_long_division_trace(uint64_t dividend, uint64_t divisor,
                                                                          size_t max_entries,
                                                                          datamunge_algorithms_DivResult* out,
                                                                          datamunge_algorithms_LongDivisionStep steps[64]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_LONG_DIVISION_H */
