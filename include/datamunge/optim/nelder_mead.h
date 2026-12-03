/** @file nelder_mead.h
 *  @brief Nelder-Mead downhill simplex over a C objective callback.
 *
 *  C++: datamunge/optim/nelder_mead.hpp (class NelderMead) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NELDER_MEAD_H
#define DATAMUNGE_OPTIM_NELDER_MEAD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief NelderMead controls (the C++ NelderMeadOptions, same defaults). */
typedef struct datamunge_optim_NelderMeadOptions {
  double initial_simplex_scale; /**< Positive relative vertex offset (C++ default 0.05). */
  double reflection;            /**< Positive reflection coefficient (default 1.0). */
  double expansion;             /**< Expansion coefficient above 1 (default 2.0). */
  double contraction;           /**< Contraction coefficient in (0, 1) (default 0.5). */
  double shrink;                /**< Shrink fraction in (0, 1) (default 0.5). */
  size_t max_iterations;        /**< Maximum simplex iterations (default 2000). */
  double tolerance;             /**< Non-negative simplex size and value-spread stop (default 1e-8). */
} datamunge_optim_NelderMeadOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_NelderMeadOptions datamunge_optim_NelderMeadOptions_default(void);

/** @brief Minimizes @p function from @p coordinates with the downhill simplex method.
 *
 *  Vertex j + 1 offsets coordinate j by initial_simplex_scale * max(1, |x_j|). Vertices are
 *  ranked by a stable sort of their values each iteration. Stops when every vertex is within
 *  the tolerance of the best and the value spread is at most the tolerance. A zero dimension
 *  evaluates the start once.
 *  @param options Controls.  @param function The objective (non-NULL callback).
 *  @param coordinates Start point; on success overwritten with the best vertex.
 *  @param n Dimension.  @param value Receives the best vertex's value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NelderMead: initial_simplex_scale must be
 *          positive", "NelderMead: reflection must be positive", "NelderMead: expansion must be
 *          greater than 1", "NelderMead: contraction must be in (0, 1)", "NelderMead: shrink
 *          must be in (0, 1)", "NelderMead: tolerance must be non-negative");
 *          DATAMUNGE_NO_MEMORY; or the callback's failure (coordinates are then unchanged). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NelderMead_optimize(const datamunge_optim_NelderMeadOptions* options,
                                                                      const datamunge_optim_ArbitraryFunction* function,
                                                                      double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NELDER_MEAD_H */
