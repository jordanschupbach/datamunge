/** @file number_theory.h
 *  @brief Shanks's baby-step giant-step discrete logarithm (plain and instrumented), element
 *         order and smallest primitive root modulo a prime.
 *
 *  C++: datamunge/algorithms/number_theory.hpp wraps this API (baby_step_giant_step,
 *  baby_step_giant_step_trace, element_order, primitive_root).
 *
 *  Reference: D. Shanks (1971), Class number, a theory of factorization, and genera, Proc.
 *  Symp. Pure Math. 20, 415-440.
 */
#ifndef DATAMUNGE_ALGORITHMS_NUMBER_THEORY_H
#define DATAMUNGE_ALGORITHMS_NUMBER_THEORY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Result of a discrete-logarithm search. */
typedef struct datamunge_algorithms_DiscreteLog {
  bool exists;       /**< Whether a logarithm was found. */
  uint64_t exponent; /**< An x with base^x = target (mod p). */
} datamunge_algorithms_DiscreteLog;

/** @brief Instrumented baby-step giant-step run. Release with datamunge_algorithms_BsgsTrace_free(). */
typedef struct datamunge_algorithms_BsgsTrace {
  bool exists;          /**< Whether a logarithm was found. */
  uint64_t exponent;    /**< Smallest x in [0, order) when found. */
  uint64_t order;       /**< Group order n used to size the search. */
  uint64_t table_size;  /**< m, the baby steps tabulated. */
  uint64_t baby_steps;  /**< Multiplications building the table. */
  uint64_t giant_steps; /**< Table lookups made. */
  uint64_t giant_index; /**< i of the match x = i m + j. */
  uint64_t baby_index;  /**< j of the match. */
  uint64_t* baby;       /**< base^j for j < m (record only, else NULL). */
  size_t baby_count;    /**< Number of baby values. */
  uint64_t* giant;      /**< target base^(-m i) per giant step (record only, else NULL). */
  size_t giant_count;   /**< Number of giant values. */
} datamunge_algorithms_BsgsTrace;

/** @brief Releases a trace's arrays and zeroes it (NULL is ignored). @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BsgsTrace_free(datamunge_algorithms_BsgsTrace* trace);

/** @brief Solves base^x = target (mod p) for a prime p with m = ceil(sqrt(p - 1)).
 *
 *  For p < 2 (undefined behaviour in the original C++) the result is "no logarithm".
 *  @param base Base.  @param target Target.  @param p Prime modulus.  @param out Receives the result.
 *  @return DATAMUNGE_NO_MEMORY when the table cannot be allocated. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_baby_step_giant_step(uint64_t base, uint64_t target, uint64_t p,
                                                                           datamunge_algorithms_DiscreteLog* out);

/** @brief Baby-step giant-step over x in [0, order) with a chosen table size, counting its work.
 *  @param base Unit modulo p.  @param target Target.  @param p Prime modulus.
 *  @param order Multiple of the order of base (0 means p - 1).
 *  @param table_size Baby steps m (0 means ceil(sqrt(order))).
 *  @param record Whether to keep the baby and giant values.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("baby_step_giant_step_trace: p must be at least 2",
 *          "baby_step_giant_step_trace: base must be a unit mod p"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_baby_step_giant_step_trace(uint64_t base, uint64_t target,
                                                                                 uint64_t p, uint64_t order,
                                                                                 uint64_t table_size, bool record,
                                                                                 datamunge_algorithms_BsgsTrace* out);

/** @brief Multiplicative order of g modulo the prime p.
 *  @param g Element.  @param p Prime.  @param out Receives the order.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("element_order: p must be at least 2",
 *          "element_order: g must be a unit mod p"); statuses of datamunge_algorithms_factorize_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_element_order(uint64_t g, uint64_t p, uint64_t* out);

/** @brief Smallest primitive root modulo the prime p (1 for p = 2; 0 if none is found).
 *  @param p Prime.  @param out Receives the root.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("primitive_root: p must be at least 2"); statuses of
 *          datamunge_algorithms_element_order(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_primitive_root(uint64_t p, uint64_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NUMBER_THEORY_H */
