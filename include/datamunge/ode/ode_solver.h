/** @file ode_solver.h
 *  @brief Checked forward ODE integration (Euler, midpoint, RK4, Dormand-Prince RK45, Adams
 *         Bashforth / one-PECE Adams-Moulton) with execution limits and optional full traces.
 *
 *  Every stage time and state is checked finite before the derivative callback runs, and every
 *  returned derivative must be finite with the state's dimension. Callback, attempt, solution
 *  and trace quotas are admitted before the work they count.
 *  C++: datamunge/ode/ode_solver.hpp (ODESolver, ODESolution, ODETrace) wraps this API.
 */
#ifndef DATAMUNGE_ODE_ODE_SOLVER_H
#define DATAMUNGE_ODE_ODE_SOLVER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Integration methods (C++ StepMethod, same values). */
typedef enum datamunge_ode_StepMethod {
  DATAMUNGE_ODE_EULER = 0,           /**< One-stage forward Euler. */
  DATAMUNGE_ODE_MIDPOINT = 1,        /**< Two-stage explicit midpoint. */
  DATAMUNGE_ODE_RK4 = 2,             /**< Four-stage classical Runge-Kutta. */
  DATAMUNGE_ODE_RK45 = 3,            /**< Seven-evaluation Dormand-Prince 4(5), no FSAL reuse. */
  DATAMUNGE_ODE_ADAMS_BASHFORTH = 4, /**< Explicit constant-step Adams, order 2..4, RK4 startup/tail. */
  DATAMUNGE_ODE_ADAMS_MOULTON = 5    /**< One PECE correction after the Adams prediction. */
} datamunge_ode_StepMethod;

/** @brief Kernel used by one recorded attempt (C++ ODEAttemptKind, same values). */
typedef enum datamunge_ode_ODEAttemptKind {
  DATAMUNGE_ODE_ATTEMPT_FIXED_STEP = 0,      /**< Euler / midpoint / RK4 update. */
  DATAMUNGE_ODE_ATTEMPT_RK45_TRIAL = 1,      /**< Adaptive Dormand-Prince trial. */
  DATAMUNGE_ODE_ATTEMPT_RK4_STARTUP = 2,     /**< Adams self-starting RK4 update. */
  DATAMUNGE_ODE_ATTEMPT_ADAMS_BASHFORTH = 3, /**< Full constant-step explicit Adams update. */
  DATAMUNGE_ODE_ATTEMPT_ADAMS_PECE = 4,      /**< Full constant-step predictor plus one corrector. */
  DATAMUNGE_ODE_ATTEMPT_RK4_TAIL = 5         /**< Shortened final Adams step handled by RK4. */
} datamunge_ode_ODEAttemptKind;

/** @brief Numerical controls (C++ ODEOptions). */
typedef struct datamunge_ode_ODEOptions {
  int method;             /**< A datamunge_ode_StepMethod value. Default RK4. */
  size_t multistep_order; /**< Adams order, clamped to 2..4. Default 4. */
  double step_size;       /**< Finite positive fixed step or initial RK45 trial step. Default 0.01. */
  double abs_tol;         /**< Finite positive RK45 absolute tolerance. Default 1e-6. */
  double rel_tol;         /**< Finite nonnegative RK45 relative tolerance. Default 1e-6. */
  double max_step;        /**< Finite nonnegative RK45 maximum step; 0 means unbounded. Default 0. */
} datamunge_ode_ODEOptions;

/** @brief Execution quotas; 0 disables a quota (C++ ODEExecutionLimits). */
typedef struct datamunge_ode_ODEExecutionLimits {
  size_t max_attempts;         /**< Trial count, including rejected trials. Default 1000000. */
  size_t max_evaluations;      /**< Derivative callback count. Default 7000000. */
  size_t max_solution_entries; /**< Retained (1 + D) * samples scalars. Default 1000000. */
  size_t max_trace_entries;    /**< Trace logical scalar/record quota. Default 1000000. */
} datamunge_ode_ODEExecutionLimits;

/** @brief Derivative dy/dt = f(t, y): sets @p out to callee-owned storage of @p size values, valid
 *         until the next call. Returns DATAMUNGE_OK or a failure status, returned unchanged. */
typedef datamunge_status (*datamunge_ode_RHSFn)(void* self, double t, const double* y, size_t n, const double** out,
                                                size_t* size);

/** @brief Derivative callback table (C++ RHS). */
typedef struct datamunge_ode_RHS {
  void* self;                   /**< Passed to evaluate. */
  datamunge_ode_RHSFn evaluate; /**< The derivative. */
} datamunge_ode_RHS;

/** @brief Accepted trajectory (C++ ODESolution); arrays are library-allocated. */
typedef struct datamunge_ode_ODESolution {
  size_t size;                 /**< Number of samples, including both endpoints. */
  size_t dimension;            /**< State dimension D. */
  double* t;                   /**< Strictly increasing accepted times (size values). */
  double* y;                   /**< Accepted states, row-major size x D. */
  size_t steps_taken;          /**< Accepted complete updates. */
  size_t function_evaluations; /**< Successful derivative callbacks. */
} datamunge_ode_ODESolution;

/** @brief One recorded attempt (C++ ODEAttempt without its state vectors, which live in the trace). */
typedef struct datamunge_ode_ODEAttempt {
  datamunge_ode_ODEAttemptKind kind; /**< Kernel used. */
  double time_before;                /**< Accepted time before the attempt. */
  double step;                       /**< Selected step. */
  double time_after;                 /**< Committed time, or the old time when rejected. */
  double error_norm;                 /**< RK45 scaled RMS error; 0 for other kernels. */
  int error_widened;                 /**< Whether the long double error fallback was used. */
  int accepted;                      /**< Commit decision. */
  size_t evaluation_begin;           /**< Callback index before the attempt. */
  size_t evaluation_end;             /**< Callback index after the attempt. */
} datamunge_ode_ODEAttempt;

/** @brief Full execution trace (C++ ODETrace); arrays are library-allocated. */
typedef struct datamunge_ode_ODETrace {
  datamunge_ode_ODEOptions options;        /**< Numerical controls. */
  datamunge_ode_ODEExecutionLimits limits; /**< Quotas. */
  size_t dimension;                        /**< State dimension D. */
  double* initial_state;                   /**< Initial state (D values). */
  double start;                            /**< Start time. */
  double end;                              /**< End time. */
  datamunge_ode_ODESolution solution;      /**< Accepted trajectory. */
  size_t evaluation_count;                 /**< Successful callbacks recorded. */
  double* evaluation_time;                 /**< Callback times (evaluation_count values). */
  double* evaluation_state;                /**< Callback input states, row-major evaluation_count x D. */
  double* evaluation_derivative;           /**< Returned derivatives, row-major evaluation_count x D. */
  size_t attempt_count;                    /**< Attempts recorded. */
  datamunge_ode_ODEAttempt* attempts;      /**< Attempt records (attempt_count). */
  double* attempt_before;                  /**< Old states, row-major attempt_count x D. */
  double* attempt_proposed;                /**< Proposed states, row-major attempt_count x D. */
  size_t captured_entries;                 /**< Logical trace scalars/records admitted. */
} datamunge_ode_ODETrace;

/** @brief The documented defaults of datamunge_ode_ODEOptions. */
DATAMUNGE_C_API datamunge_ode_ODEOptions datamunge_ode_ODEOptions_default(void);
/** @brief The documented defaults of datamunge_ode_ODEExecutionLimits. */
DATAMUNGE_C_API datamunge_ode_ODEExecutionLimits datamunge_ode_ODEExecutionLimits_default(void);

/** @brief Validates the method and the numerical controls.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("ODE: unknown method", "ODE: complete
 *          finite numerical controls required"). */
DATAMUNGE_C_API datamunge_status datamunge_ode_ODEOptions_validate(const datamunge_ode_ODEOptions* options);

/** @brief Integrates @p rhs from @p start to @p end.
 *  @param options Controls.  @param rhs Derivative.  @param y0 Initial state (@p n values, n > 0).
 *  @param n Dimension.  @param start Finite start.  @param end Finite later end.
 *  @param limits Quotas.  @param out Receives the trajectory (untouched on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (options; "ODE: finite forward span
 *          required", "ODE: nonempty initial state required", "ODE: complete finite initial
 *          state required", "ODE: callback/state dimension mismatch"); DATAMUNGE_OVERFLOW ("ODE:
 *          nonfinite stage or derivative", "ODE: nonfinite stage time", "ODE: step cannot advance
 *          representable time"); DATAMUNGE_LENGTH_ERROR ("ODE: actual callback quota", "ODE:
 *          actual attempt quota", "ODE: actual solution-entry quota", "ODE: count geometry");
 *          DATAMUNGE_NO_MEMORY; or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_ode_ODESolver_solve(const datamunge_ode_ODEOptions* options,
                                                               const datamunge_ode_RHS* rhs, const double* y0, size_t n,
                                                               double start, double end,
                                                               const datamunge_ode_ODEExecutionLimits* limits,
                                                               datamunge_ode_ODESolution* out);

/** @brief datamunge_ode_ODESolver_solve() that also records every callback and attempt.
 *  @return As datamunge_ode_ODESolver_solve(), plus DATAMUNGE_LENGTH_ERROR ("ODE: complete root
 *          trace quota", "ODE: actual trace quota"). @p out is untouched on failure. */
DATAMUNGE_C_API datamunge_status datamunge_ode_ODESolver_trace(const datamunge_ode_ODEOptions* options,
                                                               const datamunge_ode_RHS* rhs, const double* y0, size_t n,
                                                               double start, double end,
                                                               const datamunge_ode_ODEExecutionLimits* limits,
                                                               datamunge_ode_ODETrace* out);

/** @brief Integrates a named builtin system: "exponential_decay" (k = 1), "logistic_growth"
 *         (r = 1, capacity = 1 > 0), "harmonic_oscillator" (omega = 1), "van_der_pol" (mu = 1) or
 *         "lorenz" (sigma = 10, rho = 28, beta = 8/3); missing parameters take these defaults and
 *         extra finite ones are ignored.
 *  @param system Name bytes.  @param system_size Their count.
 *  @param params Parameters (@p param_count values, all finite).
 *  @return As datamunge_ode_ODESolver_solve(), plus DATAMUNGE_INVALID_ARGUMENT ("ODE builtin:
 *          complete finite parameters required", "ODE builtin: unknown system", "ODE builtin:
 *          exact initial-state dimension required", "ODE builtin: positive logistic capacity
 *          required", "ODE builtin: finite squared frequency required"), checked first. */
DATAMUNGE_C_API datamunge_status datamunge_ode_ODESolver_solve_builtin(
    const datamunge_ode_ODEOptions* options, const char* system, size_t system_size, const double* params,
    size_t param_count, const double* y0, size_t n, double start, double end,
    const datamunge_ode_ODEExecutionLimits* limits, datamunge_ode_ODESolution* out);

/** @brief datamunge_ode_ODESolver_trace() over a named builtin system (see solve_builtin). */
DATAMUNGE_C_API datamunge_status datamunge_ode_ODESolver_trace_builtin(
    const datamunge_ode_ODEOptions* options, const char* system, size_t system_size, const double* params,
    size_t param_count, const double* y0, size_t n, double start, double end,
    const datamunge_ode_ODEExecutionLimits* limits, datamunge_ode_ODETrace* out);

/** @brief Releases a solution's arrays and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_ode_ODESolution_free(datamunge_ode_ODESolution* solution);
/** @brief Releases a trace's arrays and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_ode_ODETrace_free(datamunge_ode_ODETrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ODE_ODE_SOLVER_H */
