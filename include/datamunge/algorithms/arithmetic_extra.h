/** @file arithmetic_extra.h
 *  @brief Addition-chain exponentiation: a shortest addition chain for small exponents, the
 *         binary-method chain otherwise.
 *
 *  C++: datamunge/algorithms/arithmetic_extra.hpp wraps this API (addition_chain).
 */
#ifndef DATAMUNGE_ALGORITHMS_ARITHMETIC_EXTRA_H
#define DATAMUNGE_ALGORITHMS_ARITHMETIC_EXTRA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief An addition chain 1 = c_0 < c_1 < ... < c_L = e.
 *
 *  For e <= 1 the chain is {1}. For 2 <= e <= 4096 an iterative-deepening search returns a
 *  shortest chain; larger exponents get the binary (square-and-multiply) chain.
 *  @param e The exponent.
 *  @param out Receives the chain, allocated with datamunge_alloc (release with datamunge_free).
 *  @param size Receives the chain length.
 *  @return DATAMUNGE_NO_MEMORY when allocation fails. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_addition_chain(uint64_t e, uint64_t** out, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ARITHMETIC_EXTRA_H */
