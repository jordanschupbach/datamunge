/** @file modular_exponentiation.h
 *  @brief Exact unsigned 64-bit modular products and right-to-left square-and-multiply traces.
 *
 *  Products are exact 128-bit products reduced modulo m. Exponent-dependent branches make these
 *  routines unsuitable as constant-time secret-key primitives.
 *
 *  C++: datamunge/algorithms/modular_exponentiation.hpp wraps this API (mul_mod, mod_pow,
 *  mod_pow_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_MODULAR_EXPONENTIATION_H
#define DATAMUNGE_ALGORITHMS_MODULAR_EXPONENTIATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Operation counts of one powering run. */
typedef struct datamunge_algorithms_ModPowWork {
  size_t bits;                 /**< Loop iterations. */
  size_t squarings;            /**< Running-base squares. */
  size_t accumulator_products; /**< Accumulator products on set bits. */
  size_t products;             /**< Squares plus accumulator products. */
} datamunge_algorithms_ModPowWork;

/** @brief One low-bit fold, running-base square and exponent shift. */
typedef struct datamunge_algorithms_ModPowStep {
  size_t bit_index;            /**< Zero-based bit index, least significant first. */
  uint64_t remaining_before;   /**< Exponent suffix before shifting. */
  uint64_t running_before;     /**< base^(2^bit_index) mod m. */
  uint64_t accumulator_before; /**< Accumulator before the optional multiply. */
  bool multiply;               /**< Whether the current bit is one. */
  uint64_t accumulator_after;  /**< Accumulator after the optional multiply. */
  uint64_t squared_base;       /**< Running-base square mod m. */
} datamunge_algorithms_ModPowStep;

/** @brief Complete powering history (at most 64 steps, stored inline). */
typedef struct datamunge_algorithms_ModPowTrace {
  uint64_t base;         /**< Original base. */
  uint64_t exponent;     /**< Original exponent. */
  uint64_t modulus;      /**< Nonzero modulus. */
  uint64_t initial_base; /**< base mod modulus. */
  uint64_t result;       /**< Final residue. */
  datamunge_algorithms_ModPowWork work; /**< Operation counts. */
  datamunge_algorithms_ModPowStep steps[64]; /**< Transitions, least significant bit first. */
  size_t step_count;     /**< Number of steps (bit width of the exponent, 0 for modulus 1). */
} datamunge_algorithms_ModPowTrace;

/** @brief a * b mod m without intermediate wraparound.
 *  @param a First factor.  @param b Second factor.  @param m Modulus.
 *  @param out Receives the residue.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mul_mod: modulus must be nonzero"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mul_mod(uint64_t a, uint64_t b, uint64_t m, uint64_t* out);

/** @brief base^exponent mod modulus (modulus 1 gives 0).
 *  @param base Base.  @param exponent Exponent.  @param modulus Modulus.
 *  @param out Receives the residue.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mod_pow: modulus must be nonzero"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mod_pow(uint64_t base, uint64_t exponent, uint64_t modulus,
                                                              uint64_t* out);

/** @brief Powering with every transition.
 *  @param base Base.  @param exponent Exponent.  @param modulus Modulus.
 *  @param max_steps Step cap; zero disables it.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mod_pow_trace: modulus must be nonzero");
 *          DATAMUNGE_LENGTH_ERROR ("mod_pow_trace: complete bit count exceeds cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mod_pow_trace(uint64_t base, uint64_t exponent, uint64_t modulus,
                                                                    size_t max_steps,
                                                                    datamunge_algorithms_ModPowTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MODULAR_EXPONENTIATION_H */
