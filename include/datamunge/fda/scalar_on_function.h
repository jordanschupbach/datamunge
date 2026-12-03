/** @file scalar_on_function.h
 *  @brief Scalar-on-function regression y_i = a + integral x_i(t) beta(t) dt with a penalized
 *         B-spline coefficient function, fitted by an equilibrated SVD of the augmented design.
 *
 *  Curves are sampled on a common grid (rows = curves, columns = grid points) and integrated with
 *  trapezoidal weights. The basis is a read-only datamunge_fda_BSplineBasisView.
 *
 *  C++: datamunge/fda/scalar_on_function.hpp wraps this API (fit_scalar_on_function,
 *  ScalarOnFunctionFit::coefficient_function and predict).
 */
#ifndef DATAMUNGE_FDA_SCALAR_ON_FUNCTION_H
#define DATAMUNGE_FDA_SCALAR_ON_FUNCTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/fda/bspline.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fitted parameters and diagnostics (the numeric part of C++ ScalarOnFunctionFit); release
 *  with datamunge_fda_ScalarOnFunctionFit_clear(). Arrays are library-allocated. */
typedef struct datamunge_fda_ScalarOnFunctionFit {
  double intercept;     /**< Unpenalized scalar intercept. */
  double* coefficients; /**< Spline coefficients in basis order. */
  size_t basis_size;    /**< Number of coefficients. */
  double* fitted;       /**< Fitted responses in training order. */
  double* residuals;    /**< Observed minus fitted responses. */
  size_t n;             /**< Number of curves. */
  double roughness;     /**< Sum of squared coefficient differences before weighting by lambda. */
} datamunge_fda_ScalarOnFunctionFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is allowed).
 *  @param fit The fit. */
DATAMUNGE_C_API void datamunge_fda_ScalarOnFunctionFit_clear(datamunge_fda_ScalarOnFunctionFit* fit);

/** @brief Fits the penalized scalar-on-function regression.
 *  @param grid Integration grid (at least two finite increasing points inside the basis domain).
 *  @param grid_size Its length (must equal curves.cols).
 *  @param curves Finite curve values, one row per curve (at least two rows).
 *  @param response One finite response per curve.  @param n_response Their number.
 *  @param basis Basis of the coefficient function.
 *  @param lambda Finite nonnegative penalty multiplier (C++ default 1).
 *  @param penalty_order Difference order in [1, basis_size) (C++ default 2).
 *  @param out Receives the fit (overwritten without freeing).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_DOMAIN_ERROR (too
 *          few rows, zero column, rank deficient); DATAMUNGE_OVERFLOW; DATAMUNGE_RUNTIME_ERROR (SVD did not
 *          converge); or DATAMUNGE_NO_MEMORY. Messages as the C++ API. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_scalar_on_function(const double* grid, size_t grid_size,
                                                                      datamunge_cmat_f64 curves, const double* response,
                                                                      size_t n_response,
                                                                      const datamunge_fda_BSplineBasisView* basis,
                                                                      double lambda, size_t penalty_order,
                                                                      datamunge_fda_ScalarOnFunctionFit* out);

/** @brief Evaluates the coefficient function beta(t) at @p points.
 *  @param basis The basis.  @param intercept Fitted intercept (validated only).
 *  @param coefficients Coefficients.  @param n_coefficients Their number (must equal basis_size).
 *  @param points Finite points.  @param n_points Their number.
 *  @param out Receives @p n_points values (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("scalar-on-function regression: invalid fitted
 *          parameters", "...: evaluation points must be finite"), DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_scalar_on_function_coefficient_function(
    const datamunge_fda_BSplineBasisView* basis, double intercept, const double* coefficients, size_t n_coefficients,
    const double* points, size_t n_points, double* out);

/** @brief Predicts responses for new curves on the training grid.
 *  @param basis The basis.  @param grid Training grid.  @param grid_size Its length.
 *  @param intercept Fitted intercept.  @param coefficients Coefficients.  @param n_coefficients Their number.
 *  @param curves New curves (columns = grid points).
 *  @param out Receives curves.rows predictions (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_scalar_on_function_predict(const datamunge_fda_BSplineBasisView* basis,
                                                                          const double* grid, size_t grid_size,
                                                                          double intercept, const double* coefficients,
                                                                          size_t n_coefficients,
                                                                          datamunge_cmat_f64 curves, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_SCALAR_ON_FUNCTION_H */
