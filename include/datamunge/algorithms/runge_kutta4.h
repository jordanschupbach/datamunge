/** @file runge_kutta4.h
 *  @brief Checked classical fourth-order Runge-Kutta integration with optional stage capture.
 *
 *  The uniform grid t0 + i h (exact final endpoint) is validated before the first callback;
 *  each step evaluates k1 at (t, y), k2 and k3 at the midpoint and k4 at the endpoint, and
 *  commits y + (h/6)(k1 + 2 k2 + 2 k3 + k4). Nonfinite derivatives, stage states or committed
 *  states are rejected.
 *
 *  C++: datamunge/algorithms/runge_kutta4.hpp wraps this API.
 *
 *  Reference: E. Hairer, S. P. Norsett and G. Wanner (1993), Solving Ordinary Differential
 *  Equations I, 2nd ed., Springer, Section II.1.
 */
#ifndef DATAMUNGE_ALGORITHMS_RUNGE_KUTTA4_H
#define DATAMUNGE_ALGORITHMS_RUNGE_KUTTA4_H

#include <datamunge/algorithms/ode_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Geometry and capture caps (zero disables each); the C++ defaults are 1e6, 1024,
 *         1e6, 1e6. */
typedef struct datamunge_algorithms_RK4Options {
  size_t max_steps;            /**< Cap on the step count. */
  size_t max_dimension;        /**< Cap on the state dimension. */
  size_t max_solution_entries; /**< Cap on (N+1)(d+1). */
  size_t max_trace_entries;    /**< Cap on retained 9d+1 slots per captured step. */
} datamunge_algorithms_RK4Options;

/** @brief One captured step. Its vectors live in the run's step_values pool at
 *         index * 9 * dim, in the order before, second, third, fourth, k1, k2, k3, k4, after. */
typedef struct datamunge_algorithms_RK4Step {
  size_t index;         /**< Zero-based step. */
  double time;          /**< Initial grid time. */
  double midpoint_time; /**< Time of the two midpoint callbacks. */
  double endpoint_time; /**< Time of the fourth callback. */
} datamunge_algorithms_RK4Step;

/** @brief Library-owned trajectory, counters and optional stage records. Release with
 *         datamunge_algorithms_RK4Run_free(). */
typedef struct datamunge_algorithms_RK4Run {
  datamunge_algorithms_OdeSolution solution; /**< N + 1 samples. */
  double step_size;                          /**< Nominal signed step. */
  size_t rhs_calls;                          /**< Derivative callbacks (4N on success). */
  size_t scalar_updates;                     /**< Committed components (N d on success). */
  datamunge_algorithms_RK4Step* steps;       /**< Captured steps (NULL unless traced). */
  size_t step_count;                         /**< Number of captured steps. */
  double* step_values;                       /**< 9 * dim values per captured step. */
} datamunge_algorithms_RK4Run;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_RK4Run_free(datamunge_algorithms_RK4Run* r);

/** @brief Integrates from t0 to t1 in @p steps RK4 steps.
 *  @param f Right-hand side (NULL is rejected).
 *  @param user Passed to @p f.
 *  @param y0 Initial state of @p dim values.
 *  @param dim State dimension.
 *  @param t0 Initial time.
 *  @param t1 Final time (either direction, or equal).
 *  @param steps Positive step count.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RK4: callback/state/time/steps", "RK4:
 *          nonfinite initial state", "RK4: nonfinite derivative"); DATAMUNGE_LENGTH_ERROR
 *          ("RK4: intrinsic geometry policy"); DATAMUNGE_UNDERFLOW_ERROR ("RK4: vanished step",
 *          "RK4: nonadvancing grid"); DATAMUNGE_OVERFLOW ("RK4: time range", "RK4: stage
 *          range", "RK4: committed range"); a callback's own failure status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_runge_kutta4_run(datamunge_algorithms_OdeSystem f, void* user,
                                                                       const double* y0, size_t dim, double t0,
                                                                       double t1, int steps,
                                                                       datamunge_algorithms_RK4Options options,
                                                                       datamunge_algorithms_RK4Run* out);

/** @brief The same integration, capturing every stage.
 *  @param f Right-hand side.
 *  @param user Passed to @p f.
 *  @param y0 Initial state.
 *  @param dim State dimension.
 *  @param t0 Initial time.
 *  @param t1 Final time.
 *  @param steps Positive step count.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_runge_kutta4_run(), plus DATAMUNGE_LENGTH_ERROR ("RK4:
 *          history policy") before a step that would exceed the capture cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_runge_kutta4_trace(datamunge_algorithms_OdeSystem f, void* user,
                                                                         const double* y0, size_t dim, double t0,
                                                                         double t1, int steps,
                                                                         datamunge_algorithms_RK4Options options,
                                                                         datamunge_algorithms_RK4Run* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RUNGE_KUTTA4_H */
