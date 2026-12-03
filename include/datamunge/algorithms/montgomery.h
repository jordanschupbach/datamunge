/** @file montgomery.h
 *  @brief Unsigned 64-bit Montgomery contexts (R = 2^64) with carry-safe REDC and powering traces.
 *
 *  C++: datamunge/algorithms/montgomery.hpp wraps this API (MontgomeryContext,
 *  montgomery_multiply).
 *
 *  Reference: Montgomery (1985), Modular multiplication without trial division, Math. Comp.
 *  44(170), 519-521.
 */
#ifndef DATAMUNGE_ALGORITHMS_MONTGOMERY_H
#define DATAMUNGE_ALGORITHMS_MONTGOMERY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Precomputed odd modulus (plain value). */
typedef struct datamunge_algorithms_MontgomeryContext {
  uint64_t n;          /**< Odd modulus. */
  uint64_t nprime;     /**< -n^-1 mod 2^64. */
  uint64_t r;          /**< 2^64 mod n. */
  uint64_t r2;         /**< 2^128 mod n. */
  uint64_t inverse[6]; /**< Newton inverse seed and five iterates. */
} datamunge_algorithms_MontgomeryContext;

/** @brief One REDC computation. */
typedef struct datamunge_algorithms_MontgomeryReduction {
  uint64_t left;         /**< First input. */
  uint64_t right;        /**< Second input. */
  uint64_t product_low;  /**< Low product word. */
  uint64_t product_high; /**< High product word. */
  uint64_t correction;   /**< q = product_low * nprime mod 2^64. */
  bool sum_carry;        /**< 129th bit of product + q n. */
  uint64_t quotient_low; /**< High word of the sum before subtraction. */
  bool subtracted;       /**< Whether n was subtracted. */
  uint64_t result;       /**< a b R^-1 mod n. */
} datamunge_algorithms_MontgomeryReduction;

/** @brief One powering step. */
typedef struct datamunge_algorithms_MontgomeryPowerStep {
  uint64_t remaining;          /**< Exponent suffix before the shift. */
  uint64_t running;            /**< Running residue before the square. */
  uint64_t accumulator_before; /**< Accumulator before the optional fold. */
  bool multiplied;             /**< Whether the low bit was one. */
  uint64_t accumulator_after;  /**< Accumulator after the optional fold. */
  uint64_t squared;            /**< Running residue after the square. */
} datamunge_algorithms_MontgomeryPowerStep;

/** @brief Powering history (at most 64 steps, inline). */
typedef struct datamunge_algorithms_MontgomeryPowerTrace {
  uint64_t base;                /**< Original base. */
  uint64_t exponent;            /**< Original exponent. */
  uint64_t modulus;             /**< Context modulus. */
  uint64_t initial_running;     /**< base R mod n. */
  uint64_t initial_accumulator; /**< R mod n. */
  uint64_t result;              /**< Ordinary residue. */
  size_t reductions;            /**< REDC calls including entry and exit. */
  datamunge_algorithms_MontgomeryPowerStep steps[64]; /**< Low-bit-first transitions. */
  size_t step_count;            /**< Number of steps. */
} datamunge_algorithms_MontgomeryPowerTrace;

/** @brief Validates and precomputes @p n.
 *  @param ctx Receives the context.  @param n Odd modulus.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MontgomeryContext: modulus must be odd and nonzero"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MontgomeryContext_init(datamunge_algorithms_MontgomeryContext* ctx,
                                                                             uint64_t n);

/** @brief Unchecked REDC of a*b (operands need not be reduced; the result is canonical only when they are).
 *  @param ctx Context.  @param a First operand.  @param b Second operand.
 *  @param out Receives the record (may be NULL).
 *  @return a b R^-1 mod n. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_MontgomeryContext_redc(const datamunge_algorithms_MontgomeryContext* ctx,
                                                                     uint64_t a, uint64_t b,
                                                                     datamunge_algorithms_MontgomeryReduction* out);

/** @brief Checked REDC of reduced operands.
 *  @param ctx Context.  @param a First operand.  @param b Second operand.
 *  @param out Receives a b R^-1 mod n.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MontgomeryContext::reduce: operands must be reduced"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MontgomeryContext_reduce(
    const datamunge_algorithms_MontgomeryContext* ctx, uint64_t a, uint64_t b, uint64_t* out);

/** @brief Checked REDC with its record.
 *  @param ctx Context.  @param a First operand.  @param b Second operand.
 *  @param out Receives the record.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MontgomeryContext::reduce_trace: operands must be reduced"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MontgomeryContext_reduce_trace(
    const datamunge_algorithms_MontgomeryContext* ctx, uint64_t a, uint64_t b,
    datamunge_algorithms_MontgomeryReduction* out);

/** @brief Ordinary product a b mod n with two REDC calls.
 *  @param ctx Context.  @param a First factor.  @param b Second factor.
 *  @return The residue. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_MontgomeryContext_multiply(
    const datamunge_algorithms_MontgomeryContext* ctx, uint64_t a, uint64_t b);

/** @brief base^exponent mod n (modulus 1 gives 0).
 *  @param ctx Context.  @param base Base.  @param exponent Exponent.
 *  @param out Receives the record (may be NULL).
 *  @return The residue. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_MontgomeryContext_run_power(
    const datamunge_algorithms_MontgomeryContext* ctx, uint64_t base, uint64_t exponent,
    datamunge_algorithms_MontgomeryPowerTrace* out);

/** @brief base^exponent mod n.
 *  @param ctx Context.  @param base Base.  @param exponent Exponent.
 *  @return The residue. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_MontgomeryContext_power(const datamunge_algorithms_MontgomeryContext* ctx,
                                                                      uint64_t base, uint64_t exponent);

/** @brief Powering with every transition.
 *  @param ctx Context.  @param base Base.  @param exponent Exponent.
 *  @param max_steps Bit cap; zero disables it.
 *  @param out Receives the trace.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("MontgomeryContext::power_trace: bit cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_MontgomeryContext_power_trace(
    const datamunge_algorithms_MontgomeryContext* ctx, uint64_t base, uint64_t exponent, size_t max_steps,
    datamunge_algorithms_MontgomeryPowerTrace* out);

/** @brief a b mod n with a fresh context.
 *  @param a First factor.  @param b Second factor.  @param n Odd modulus.  @param out Receives the residue.
 *  @return As datamunge_algorithms_MontgomeryContext_init(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_montgomery_multiply(uint64_t a, uint64_t b, uint64_t n,
                                                                          uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MONTGOMERY_H */
