/** @file root_result.h
 *  @brief Shared result record for one-dimensional root-search algorithms.
 *
 *  C++: datamunge/algorithms/root_result.hpp (RootResult) holds the same fields; the C ports
 *  of the root finders (bisection, newton_raphson, secant, ...) return it.
 */
#ifndef DATAMUNGE_ALGORITHMS_ROOT_RESULT_H
#define DATAMUNGE_ALGORITHMS_ROOT_RESULT_H

#include <datamunge/base/export.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Root estimate, stopping flag, iteration count and absolute callback residual.
 *  The meaning of converged is method-specific. No input or callback pointer is retained. */
typedef struct datamunge_algorithms_RootResult {
  bool converged;  /**< Whether the selected method's stopping criterion passed. */
  double root;     /**< Last estimate; some failed methods retain their default zero. */
  int iterations;  /**< Number of method iterations, excluding initial endpoint checks. */
  double residual; /**< Absolute callback value at the estimate when an estimate was evaluated. */
} datamunge_algorithms_RootResult;

/** @brief The default record (not converged, every number zero), like C++ `RootResult{}`.
 *  @return The zeroed record. */
DATAMUNGE_C_INLINE datamunge_algorithms_RootResult datamunge_algorithms_RootResult_default(void) {
  datamunge_algorithms_RootResult r;
  r.converged = false;
  r.root = 0.0;
  r.iterations = 0;
  r.residual = 0.0;
  return r;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ROOT_RESULT_H */
