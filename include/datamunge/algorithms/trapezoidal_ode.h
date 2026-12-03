/** @file trapezoidal_ode.h
 *  @brief Implicit trapezoidal ODE steps with finite-difference Newton solves and
 *         residual-based acceptance.
 *
 *  C++: datamunge/algorithms/trapezoidal_ode.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_TRAPEZOIDAL_ODE_H
#define DATAMUNGE_ALGORITHMS_TRAPEZOIDAL_ODE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Right-hand side y' = f(t, y).
 *  @param user Caller data.  @param t Time.  @param y State.  @param out Receives f(t, y).
 *  @return DATAMUNGE_OK, or a failure status that stops the integration and is returned. */
typedef datamunge_status (*datamunge_algorithms_trapezoid_rhs)(void* user, double t, double y, double* out);

/** @brief Newton and work policies; zero disables a size_t cap. */
typedef struct datamunge_algorithms_TrapezoidOptions {
  int max_newton_iterations;  /**< Correction cap per step, nonnegative (default 60). */
  double absolute_tolerance;  /**< Finite nonnegative residual tolerance (default 1e-14). */
  double relative_tolerance;  /**< Finite nonnegative multiplier of max(|previous|, |candidate|) (default 1e-12). */
  size_t max_steps;           /**< Requested grid steps (default 1000000). */
  size_t max_evaluations;     /**< RHS invocations (default 20000000). */
  size_t max_records;         /**< Newton attempt records (default 1000000). */
} datamunge_algorithms_TrapezoidOptions;

/** @brief One Newton derivative/correction attempt. */
typedef struct datamunge_algorithms_TrapezoidNewton {
  size_t step;           /**< Zero-based attempted time step. */
  int iteration;         /**< One-based correction attempt. */
  double guess;          /**< Candidate before the attempt. */
  double residual;       /**< Residual at guess. */
  double perturbation;   /**< Derivative-sample argument. */
  double perturbed_rhs;  /**< RHS at the perturbation. */
  double derivative;     /**< Numerical derivative of the implicit equation. */
  int corrected;         /**< Nonzero when a correction was assigned. */
  double next;           /**< Candidate after the attempt. */
  double residual_after; /**< Residual at next. */
} datamunge_algorithms_TrapezoidNewton;

/** @brief One attempted time step. */
typedef struct datamunge_algorithms_TrapezoidStep {
  double time_before; /**< Accepted previous time. */
  double time_after;  /**< Next grid time (t1 exactly for the last step). */
  double previous;    /**< Accepted previous y. */
  double rhs_before;  /**< f(time_before, previous). */
  double predictor;   /**< Forward-Euler predictor. */
  double candidate;   /**< Final implicit candidate. */
  double residual;    /**< Final residual at candidate. */
  int iterations;     /**< Completed Newton corrections. */
  int converged;      /**< Nonzero when the residual met the threshold. */
} datamunge_algorithms_TrapezoidStep;

/** @brief Accepted (time, y) state. */
typedef struct datamunge_algorithms_TrapezoidPoint {
  double t; /**< Time. */
  double y; /**< State. */
} datamunge_algorithms_TrapezoidPoint;

/** @brief Trajectory, status, work and histories. Release with datamunge_algorithms_TrapezoidRun_free(). */
typedef struct datamunge_algorithms_TrapezoidRun {
  datamunge_algorithms_TrapezoidPoint* trajectory; /**< Initial plus accepted states. */
  size_t trajectory_size;                          /**< Number of states. */
  int converged;                                   /**< Nonzero when every step was accepted. */
  const char* stop; /**< Static "complete", "Newton iteration limit", "zero Newton derivative" or "precision exhausted". */
  size_t completed_steps;                          /**< Accepted steps. */
  size_t evaluations;                              /**< RHS invocations. */
  size_t newton_updates;                           /**< Completed corrections. */
  datamunge_algorithms_TrapezoidStep* steps;       /**< Attempted steps, including a failed one. */
  size_t steps_size;                               /**< Number of steps. */
  datamunge_algorithms_TrapezoidNewton* newton;    /**< Newton attempts (trace only), else NULL. */
  size_t newton_size;                              /**< Number of Newton records. */
} datamunge_algorithms_TrapezoidRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_TrapezoidOptions datamunge_algorithms_TrapezoidOptions_default(void) {
  datamunge_algorithms_TrapezoidOptions o;
  o.max_newton_iterations = 60;
  o.absolute_tolerance = 1e-14;
  o.relative_tolerance = 1e-12;
  o.max_steps = 1000000;
  o.max_evaluations = 20000000;
  o.max_records = 1000000;
  return o;
}

/** @brief Integrates y' = f(t, y) from t0 to t1 on an equal grid of implicit trapezoidal steps.
 *
 *  An unresolved Newton solve is not an error: the run stops with converged = 0 and its
 *  reason in stop.
 *  @param f Right-hand side (non-NULL).  @param user Passed to @p f.
 *  @param y0 Finite initial state.  @param t0 Finite start time.  @param t1 Finite end time.
 *  @param steps Positive step count.  @param options Policies.
 *  @param capture Nonzero to record Newton attempts.
 *  @param out Receives the run; release with datamunge_algorithms_TrapezoidRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("trapezoidal complete controls");
 *          DATAMUNGE_LENGTH_ERROR ("trapezoidal grid", "trapezoidal evaluations",
 *          "trapezoidal Newton history"); DATAMUNGE_DOMAIN_ERROR ("trapezoidal finite RHS");
 *          DATAMUNGE_OVERFLOW ("trapezoidal arithmetic"); DATAMUNGE_NO_MEMORY; or the status a
 *          callback returned. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_trapezoidal_ode_run(
    datamunge_algorithms_trapezoid_rhs f, void* user, double y0, double t0, double t1, int steps,
    datamunge_algorithms_TrapezoidOptions options, int capture, datamunge_algorithms_TrapezoidRun* out);

/** @brief Releases a run's arrays (NULL is accepted) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_TrapezoidRun_free(datamunge_algorithms_TrapezoidRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TRAPEZOIDAL_ODE_H */
