/** @file ode.h
 *  @brief Backward (implicit) Euler with Newton iterations, its step-doubling adaptive variant,
 *         and the stability functions R(z) of the one-step methods.
 *
 *  Each implicit step starts from the forward Euler predictor and runs Newton's method with a
 *  central-difference Jacobian and dense Gaussian elimination with partial pivoting.
 *
 *  C++: datamunge/algorithms/ode.hpp wraps this API (backward_euler, backward_euler_adaptive,
 *  stability_function); the explicit integrators have their own C headers.
 */
#ifndef DATAMUNGE_ALGORITHMS_ODE_H
#define DATAMUNGE_ALGORITHMS_ODE_H

#include <datamunge/algorithms/ode_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A complex number (re + i im), layout-compatible with std::complex<double>. */
typedef struct datamunge_algorithms_OdeComplex {
  double re; /**< Real part. */
  double im; /**< Imaginary part. */
} datamunge_algorithms_OdeComplex;

/** @brief One-step methods (values match C++ OdeMethod). */
typedef enum datamunge_algorithms_OdeMethod {
  DATAMUNGE_ALGORITHMS_ODE_FORWARD_EULER = 0,  /**< R(z) = 1 + z. */
  DATAMUNGE_ALGORITHMS_ODE_BACKWARD_EULER = 1, /**< R(z) = 1 / (1 - z). */
  DATAMUNGE_ALGORITHMS_ODE_TRAPEZOIDAL = 2,    /**< R(z) = (1 + z/2) / (1 - z/2). */
  DATAMUNGE_ALGORITHMS_ODE_RUNGE_KUTTA4 = 3    /**< R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24. */
} datamunge_algorithms_OdeMethod;

/** @brief Adaptive integration result. Release with datamunge_algorithms_AdaptiveOdeResult_free(). */
typedef struct datamunge_algorithms_AdaptiveOdeResult {
  datamunge_algorithms_OdeSolution solution; /**< Accepted times and states. */
  double* step_sizes;                        /**< Accepted step sizes (solution.count - 1). */
  size_t step_count;                         /**< Number of step sizes. */
  int accepted;                              /**< Accepted steps. */
  int rejected;                              /**< Steps rejected by the error test. */
  long f_evaluations;                        /**< Calls of f, including Jacobian columns. */
  long newton_iterations;                    /**< Newton iterations over all implicit solves. */
} datamunge_algorithms_AdaptiveOdeResult;

/** @brief Fixed-step backward Euler from t0 to t1 in @p steps steps (no validation: steps <= 0
 *         yields only the initial sample).
 *  @param f Right-hand side.  @param user Passed to @p f.  @param y0 Initial state.  @param dim Its size.
 *  @param newton_tol Newton stopping tolerance.  @param newton_max_iter Newton iteration cap.
 *  @param out Receives the solution (release t and y with datamunge_free()).
 *  @return DATAMUNGE_OK; the callback's failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_backward_euler(datamunge_algorithms_OdeSystem f, void* user,
                                                                     const double* y0, size_t dim, double t0, double t1,
                                                                     int steps, double newton_tol, int newton_max_iter,
                                                                     datamunge_algorithms_OdeSolution* out);

/** @brief Backward Euler with step-size control by step doubling.
 *  @param rtol Relative tolerance.  @param atol Absolute tolerance.  @param h0 First step.
 *  @param h_max Step cap (INFINITY for none).  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("backward_euler_adaptive: t1 must exceed t0",
 *          "backward_euler_adaptive: tolerances and h0 must be positive"); the callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_backward_euler_adaptive(
    datamunge_algorithms_OdeSystem f, void* user, const double* y0, size_t dim, double t0, double t1, double rtol,
    double atol, double h0, double h_max, datamunge_algorithms_AdaptiveOdeResult* out);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_AdaptiveOdeResult_free(datamunge_algorithms_AdaptiveOdeResult* result);

/** @brief The stability function R(z) of @p method (0 for an unknown method). Complex products and
 *         quotients follow C99 Annex G (the same arithmetic as std::complex<double> under GCC). */
DATAMUNGE_C_API datamunge_algorithms_OdeComplex datamunge_algorithms_stability_function(
    datamunge_algorithms_OdeMethod method, datamunge_algorithms_OdeComplex z);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ODE_H */
