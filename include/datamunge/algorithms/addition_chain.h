/** @file addition_chain.h
 *  @brief Addition chains: binary and sliding-window chains, a validator, chain steps, powering
 *         along a chain and a proven lower bound on the shortest chain length.
 *
 *  An addition chain for e is 1 = c_0 < c_1 < ... < c_L = e where every term is the sum of two
 *  earlier terms. The shortest chain is datamunge_algorithms_addition_chain() (arithmetic_extra.h).
 *
 *  C++: datamunge/algorithms/addition_chain.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_ADDITION_CHAIN_H
#define DATAMUNGE_ALGORITHMS_ADDITION_CHAIN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One chain step: term k is term @c i plus term @c j (i >= j). */
typedef struct datamunge_algorithms_ChainStep {
  size_t i; /**< Index of the larger summand. */
  size_t j; /**< Index of the smaller summand. */
} datamunge_algorithms_ChainStep;

/** @brief The left-to-right binary chain for @p e (window_chain with k = 1).
 *  @param e The exponent, at least 1.
 *  @param out Receives the chain (datamunge_alloc; release with datamunge_free).
 *  @param size Receives its length.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("window_chain: e must be at least 1"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_binary_chain(uint64_t e, uint64_t** out, size_t* size);

/** @brief The left-to-right sliding-window chain for @p e with windows of up to @p k bits,
 *         sorted and without repeats.
 *  @param e The exponent, at least 1.
 *  @param k Window width, 1..16.
 *  @param out Receives the chain (datamunge_alloc; release with datamunge_free).
 *  @param size Receives its length.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("window_chain: e must be at least 1", "window_chain: k must
 *          be in [1, 16]"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_window_chain(uint64_t e, int k, uint64_t** out, size_t* size);

/** @brief 1 if @p chain (@p n terms) starts at 1, increases strictly and every later term is the
 *         sum of two earlier terms; 0 otherwise. */
DATAMUNGE_C_API int datamunge_algorithms_is_addition_chain(const uint64_t* chain, size_t n);

/** @brief For each term after the first, the largest earlier term i whose complement j is also an
 *         earlier term (j <= i).
 *  @param chain The chain.
 *  @param n Its length.
 *  @param out Receives n - 1 steps (datamunge_alloc; release with datamunge_free).
 *  @param size Receives n - 1.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("chain_steps: not an addition chain"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chain_steps(const uint64_t* chain, size_t n,
                                                                  datamunge_algorithms_ChainStep** out, size_t* size);

/** @brief base^e mod modulus for the last term e of @p chain, one 128-bit modular product per step.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("mod_pow_chain: modulus must be positive", "chain_steps: not
 *          an addition chain"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mod_pow_chain(uint64_t base, const uint64_t* chain, size_t n,
                                                                    uint64_t modulus, uint64_t* out);

/** @brief Lower bound lambda(e) + [nu(e) >= 2] + [nu(e) >= 3] on the shortest chain length.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("chain_lower_bound: e must be at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chain_lower_bound(uint64_t e, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ADDITION_CHAIN_H */
