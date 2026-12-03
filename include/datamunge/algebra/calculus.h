/** @file calculus.h
 *  @brief Numeric integration and Taylor expansion of symbolic expressions (expression.h):
 *         adaptive Simpson quadrature and Taylor coefficients by repeated symbolic
 *         differentiation.
 *
 *  Every function binds only @p var when evaluating @p f; any other variable of @p f is
 *  reported as unbound (DATAMUNGE_INVALID_ARGUMENT, "no binding provided for variable
 *  '<name>'"), with the offending VAR node returned through the optional @p unbound (a node of
 *  @p f's tree, since differentiation and simplification share variable leaves; valid while
 *  @p f lives).
 *
 *  C++: datamunge/algebra/calculus.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGEBRA_CALCULUS_H
#define DATAMUNGE_ALGEBRA_CALCULUS_H

#include <datamunge/algebra/expression.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Simpson's rule on [a, b]: (b - a) / 6 * (f(a) + 4 f((a + b) / 2) + f(b)).
 *  @param f Integrand.  @param var Integration variable.  @param a Lower end.  @param b Upper end.
 *  @param out Receives the estimate.
 *  @param unbound Optional; receives the unbound VAR node on that error, else NULL.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an unbound variable. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_simpson_estimate(const datamunge_algebra_ExprNode* f,
                                                                    datamunge_text var, double a, double b,
                                                                    double* out,
                                                                    const datamunge_algebra_ExprNode** unbound);

/** @brief One adaptive Simpson step (McKeeman 1962): bisects [a, b] while the two halves
 *         disagree with @p whole by more than 15 * @p tol, up to @p depth more levels.
 *  @param f Integrand.  @param var Integration variable.  @param a Lower end.  @param b Upper end.
 *  @param whole Simpson estimate on [a, b].  @param tol Absolute tolerance for this interval.
 *  @param depth Remaining bisection levels.
 *  @param out Receives the extrapolated estimate.
 *  @param unbound Optional; receives the unbound VAR node on that error, else NULL.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an unbound variable. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_adaptive_simpson_recurse(
    const datamunge_algebra_ExprNode* f, datamunge_text var, double a, double b, double whole, double tol,
    int depth, double* out, const datamunge_algebra_ExprNode** unbound);

/** @brief Definite integral of @p f over [a, b] by adaptive Simpson's rule (0 when a == b,
 *         the negated integral over [b, a] when a > b).
 *  @param f Integrand.  @param var Integration variable.  @param a Lower end.  @param b Upper end.
 *  @param tolerance Target absolute error.  @param max_depth Maximum bisection depth.
 *  @param out Receives the integral.
 *  @param unbound Optional; receives the unbound VAR node on that error, else NULL.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for an unbound variable. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_definite_integral(const datamunge_algebra_ExprNode* f,
                                                                     datamunge_text var, double a, double b,
                                                                     double tolerance, int max_depth, double* out,
                                                                     const datamunge_algebra_ExprNode** unbound);

/** @brief Taylor coefficients of @p f around var = @p center: coefficient k is the k-th
 *         derivative (differentiated, then simplified, k times) at @p center divided by k!.
 *  @param f The expression.  @param var Expansion variable.  @param center Expansion point.
 *  @param order Highest power (>= 0).
 *  @param coefficients Receives order + 1 coefficients in ascending powers of (var - center).
 *  @param unbound Optional; receives the unbound VAR node on that error, else NULL.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("taylor_series: order must be nonnegative",
 *          an unbound variable, or a non-constant exponent from differentiation), or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algebra_taylor_series(const datamunge_algebra_ExprNode* f,
                                                                 datamunge_text var, double center, int order,
                                                                 double* coefficients,
                                                                 const datamunge_algebra_ExprNode** unbound);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_CALCULUS_H */
