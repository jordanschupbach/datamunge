/** @file euler_method.h
 *  @brief Validated fixed-step forward Euler integration with work counters and optional
 *         derivative capture.
 *
 *  The whole time grid is prepared (in long double, checked when narrowed to double, with the
 *  exact final endpoint and strict advance) before the first callback. Each step calls the
 *  right-hand side once at (t_n, y_n), rejects nonfinite derivatives, and commits
 *  y_{n+1} = y_n + h f(t_n, y_n) with overflow checks on the increment and the update.
 *
 *  C++: datamunge/algorithms/euler_method.hpp wraps this API.
 *
 *  Reference: E. Hairer, S. P. Norsett and G. Wanner (1993), Solving Ordinary Differential
 *  Equations I, 2nd ed., Springer, Section I.7.
 */
#ifndef DATAMUNGE_ALGORITHMS_EULER_METHOD_H
#define DATAMUNGE_ALGORITHMS_EULER_METHOD_H

#include <datamunge/algorithms/ode_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Actual work counts of one run. */
typedef struct datamunge_algorithms_EulerWork {
  size_t rhs_calls;      /**< Derivative callback calls. */
  size_t steps;          /**< Committed steps. */
  size_t scalar_updates; /**< Committed state-coordinate updates. */
} datamunge_algorithms_EulerWork;

/** @brief Library-owned trajectory, nominal step and work. Release with
 *         datamunge_algorithms_EulerOutcome_free(). */
typedef struct datamunge_algorithms_EulerOutcome {
  datamunge_algorithms_OdeSolution solution; /**< steps + 1 samples of the state. */
  double step_size;                          /**< Rounded nominal (t1 - t0) / steps. */
  datamunge_algorithms_EulerWork work;       /**< Work counts. */
} datamunge_algorithms_EulerOutcome;

/** @brief Outcome plus the derivative evaluated at each step. Release with
 *         datamunge_algorithms_EulerTrace_free(). */
typedef struct datamunge_algorithms_EulerTrace {
  datamunge_algorithms_EulerOutcome outcome; /**< Trajectory and counters. */
  double* derivatives;     /**< steps rows of dim derivatives (row-major). */
  size_t derivative_count; /**< Number of derivative rows. */
  size_t captured_entries; /**< Checked logical capture count (samples + steps) * (dim + 1). */
} datamunge_algorithms_EulerTrace;

/** @brief Releases an outcome's arrays and zeroes it (NULL is accepted).
 *  @param o The outcome. */
DATAMUNGE_C_API void datamunge_algorithms_EulerOutcome_free(datamunge_algorithms_EulerOutcome* o);

/** @brief Releases a trace's arrays and zeroes it (NULL is accepted).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EulerTrace_free(datamunge_algorithms_EulerTrace* t);

/** @brief Logical capture count of a traced run: (2 steps + 1) * (dimension + 1).
 *  @param dimension State dimension.
 *  @param steps Step count.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Euler needs nonempty state and positive
 *          steps"); DATAMUNGE_LENGTH_ERROR ("Euler count overflow", "Euler history geometry
 *          overflow", "Euler intrinsic history exceeds container geometry", "Euler derivative
 *          container exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euler_trace_size(size_t dimension, int steps, size_t* out);

/** @brief Integrates from t0 to t1 in @p steps forward-Euler steps.
 *  @param f Right-hand side (NULL is rejected).
 *  @param user Passed to @p f.
 *  @param y0 Initial state of @p dim values.
 *  @param dim State dimension.
 *  @param t0 Initial time.
 *  @param t1 Final time (either direction, or equal).
 *  @param steps Positive step count.
 *  @param out Receives the outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Euler requires a callback and finite
 *          endpoints", "Euler initial state must be finite", "Euler derivative must be
 *          finite", geometry messages); DATAMUNGE_LENGTH_ERROR (geometry messages);
 *          DATAMUNGE_OVERFLOW ("Euler time arithmetic overflow", "Euler derivative increment
 *          overflow", "Euler state update overflow"); DATAMUNGE_UNDERFLOW_ERROR ("Euler nonzero
 *          time step underflowed"); DATAMUNGE_RUNTIME_ERROR ("Euler rounded time grid cannot
 *          advance"); a callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euler_method_work(datamunge_algorithms_OdeSystem f, void* user,
                                                                        const double* y0, size_t dim, double t0,
                                                                        double t1, int steps,
                                                                        datamunge_algorithms_EulerOutcome* out);

/** @brief The same run, also keeping every derivative.
 *  @param f Right-hand side.
 *  @param user Passed to @p f.
 *  @param y0 Initial state.
 *  @param dim State dimension.
 *  @param t0 Initial time.
 *  @param t1 Final time.
 *  @param steps Positive step count.
 *  @param max_entries Cap on the logical capture count (zero disables).
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_euler_method_work(), plus DATAMUNGE_LENGTH_ERROR ("Euler
 *          capture limit exceeded") before any callback. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_euler_method_trace(datamunge_algorithms_OdeSystem f, void* user,
                                                                         const double* y0, size_t dim, double t0,
                                                                         double t1, int steps, size_t max_entries,
                                                                         datamunge_algorithms_EulerTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_EULER_METHOD_H */
