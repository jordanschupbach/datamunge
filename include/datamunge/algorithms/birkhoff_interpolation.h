/** @file birkhoff_interpolation.h
 *  @brief Birkhoff (derivative-condition) polynomial interpolation and checked polynomial
 *         evaluation.
 *
 *  Each condition prescribes p^(order)(node) = value. N conditions determine a polynomial of
 *  degree at most N - 1 when the equilibrated derivative-monomial system is numerically
 *  nonsingular. Coefficients are ascending (c0 + c1 x + ...).
 *
 *  C++: datamunge/algorithms/birkhoff_interpolation.hpp wraps this API.
 *
 *  Reference: Birkhoff (1906), General mean value and remainder theorems with applications to
 *  mechanical differentiation and quadrature, Trans. AMS 7(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_BIRKHOFF_INTERPOLATION_H
#define DATAMUNGE_ALGORITHMS_BIRKHOFF_INTERPOLATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One condition p^(order)(node) = value. */
typedef struct datamunge_algorithms_BirkhoffConstraint {
  double node;  /**< Finite coordinate. */
  int order;    /**< Nonnegative derivative order (0 = value). */
  double value; /**< Finite prescribed derivative value. */
} datamunge_algorithms_BirkhoffConstraint;

/** @brief The order-th derivative of x^k at node: k!/(k-order)! node^(k-order), or 0 when k < order.
 *  @param k Monomial degree.
 *  @param order Derivative order.
 *  @param node Coordinate.
 *  @param out Receives the entry.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW ("birkhoff: nonfinite arithmetic result"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_birkhoff_entry(int k, int order, double node, double* out);

/** @brief The N x N derivative-monomial matrix (row-major), columns 1, x, ..., x^(N-1).
 *  @param constraints The conditions.
 *  @param n Their number.
 *  @param matrix Receives n * n entries (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("birkhoff: too many constraints");
 *          DATAMUNGE_INVALID_ARGUMENT ("birkhoff: finite conditions with nonnegative orders
 *          required"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_birkhoff_matrix(
    const datamunge_algorithms_BirkhoffConstraint* constraints, size_t n, double* matrix);

/** @brief Ascending coefficients of the interpolating polynomial, by row and column
 *         equilibration and pivoted Gauss-Jordan elimination (pivots <= 64 N eps are singular).
 *  @param constraints The conditions.
 *  @param n Their number.
 *  @param coeffs Receives n coefficients when *count is n (caller buffer).
 *  @param count Receives n, or 0 for empty input or a numerically singular system.
 *  @return As datamunge_algorithms_birkhoff_matrix(), plus DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_birkhoff_polynomial(
    const datamunge_algorithms_BirkhoffConstraint* constraints, size_t n, double* coeffs, size_t* count);

/** @brief Horner evaluation of ascending coefficients (0 for none).
 *  @param coeffs Coefficients.
 *  @param n Their number.
 *  @param x Coordinate.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("birkhoff: query must be finite",
 *          "birkhoff: coefficients must be finite"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_birkhoff_eval(const double* coeffs, size_t n, double x,
                                                                    double* out);

/** @brief The order-th derivative of the polynomial at x.
 *  @param coeffs Coefficients.
 *  @param n Their number.
 *  @param x Coordinate.
 *  @param order Nonnegative derivative order.
 *  @param out Receives the value.
 *  @return As datamunge_algorithms_birkhoff_eval(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("birkhoff: derivative order must be nonnegative"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_birkhoff_eval_derivative(const double* coeffs, size_t n,
                                                                               double x, int order, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BIRKHOFF_INTERPOLATION_H */
