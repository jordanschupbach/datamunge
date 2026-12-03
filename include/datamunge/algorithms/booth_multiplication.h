/** @file booth_multiplication.h
 *  @brief Radix-2 Booth recoding of signed 32-bit multiplication, with an optional per-bit trace.
 *
 *  C++: datamunge/algorithms/booth_multiplication.hpp wraps this API
 *  (datamunge::algorithms::booth_multiply, booth_multiply_trace).
 *
 *  Reference: A. D. Booth (1951), A signed binary multiplication technique,
 *  doi:10.1093/qjmam/4.2.236.
 */
#ifndef DATAMUNGE_ALGORITHMS_BOOTH_MULTIPLICATION_H
#define DATAMUNGE_ALGORITHMS_BOOTH_MULTIPLICATION_H

#include <datamunge/base/export.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Number of recoding steps (one per multiplier bit). */
#define DATAMUNGE_ALGORITHMS_BOOTH_STEPS 32

/** @brief Exact product and the counts of +1 and -1 recoding digits. */
typedef struct datamunge_algorithms_BoothResult {
  int64_t product;  /**< Exact int32 x int32 product. */
  int additions;    /**< Digits equal to +1. */
  int subtractions; /**< Digits equal to -1. */
} datamunge_algorithms_BoothResult;

/** @brief One recoding decision. */
typedef struct datamunge_algorithms_BoothStep {
  unsigned bit_index;          /**< Bit position 0..31. */
  unsigned current;            /**< Current multiplier bit. */
  unsigned previous;           /**< Previous (lower) bit, initially 0. */
  int digit;                   /**< Recoding digit previous - current: -1, 0 or +1. */
  int64_t scaled_multiplicand; /**< Multiplicand times 2^bit_index. */
  int64_t contribution;        /**< digit times scaled_multiplicand. */
  int64_t accumulator;         /**< Running sum after this step. */
} datamunge_algorithms_BoothStep;

/** @brief The inputs, the result and all 32 steps in bit order. */
typedef struct datamunge_algorithms_BoothTrace {
  int32_t multiplicand;                  /**< Original multiplicand. */
  int32_t multiplier;                    /**< Original multiplier. */
  datamunge_algorithms_BoothResult result; /**< Product and digit counts. */
  datamunge_algorithms_BoothStep steps[DATAMUNGE_ALGORITHMS_BOOTH_STEPS]; /**< Steps for bits 0..31. */
} datamunge_algorithms_BoothTrace;

/** @brief Multiplies by Booth recoding of the multiplier's 32 bits.
 *  @param multiplicand Signed multiplicand.
 *  @param multiplier Signed multiplier (its two's-complement bits are recoded).
 *  @return The exact product and digit counts. */
DATAMUNGE_C_API datamunge_algorithms_BoothResult datamunge_algorithms_booth_multiply(int32_t multiplicand, int32_t multiplier);

/** @brief Booth multiplication recording every step.
 *  @param multiplicand Signed multiplicand.
 *  @param multiplier Signed multiplier.
 *  @param out Receives the trace. */
DATAMUNGE_C_API void datamunge_algorithms_booth_multiply_trace(int32_t multiplicand, int32_t multiplier,
                                                               datamunge_algorithms_BoothTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BOOTH_MULTIPLICATION_H */
