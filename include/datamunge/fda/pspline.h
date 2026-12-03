/** @file pspline.h
 *  @brief Penalized B-splines (Eilers and Marx P-splines) with a fixed smoothing multiplier:
 *         difference penalties, the penalized least-squares fit, prediction and cross-validation.
 *
 *  C++: datamunge/fda/pspline.hpp wraps this API (datamunge::fda::fit_pspline, PSplineFitResult).
 *
 *  Reference: P. H. C. Eilers and B. D. Marx (1996), Flexible smoothing with B-splines and
 *  penalties, Statistical Science 11(2), 89-121.
 */
#ifndef DATAMUNGE_FDA_PSPLINE_H
#define DATAMUNGE_FDA_PSPLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/fda/bspline.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Difference matrix D, (count - order) x count row-major into @p out.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pspline_difference_matrix: require 0 < order <
 *          coefficient count"); DATAMUNGE_OVERFLOW ("pspline: difference weights overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_difference_matrix(size_t coefficient_count, size_t penalty_order,
                                                                       double* out);

/** @brief Penalty D'D, count x count row-major into @p out.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("pspline_penalty_matrix: penalty order must be
 *          positive", "pspline_penalty_matrix: coefficient count must exceed penalty order");
 *          DATAMUNGE_OVERFLOW ("pspline: difference weights overflow", "pspline: penalty entries
 *          overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_penalty_matrix(size_t coefficient_count, size_t penalty_order,
                                                                    double* out);

/** @brief P-spline fit (arrays library-allocated; release with datamunge_fda_PSplineFit_clear()). */
typedef struct datamunge_fda_PSplineFit {
  size_t basis_size;                   /**< K coefficients. */
  size_t observations;                 /**< n training points. */
  double* coefficients;                /**< K fitted coefficients. */
  double* fitted;                      /**< n fitted values. */
  double* residuals;                   /**< n residuals y - fitted. */
  double* penalty_matrix;              /**< K x K row-major D'D. */
  double* leverage;                    /**< n smoother-matrix diagonal entries. */
  double lambda;                       /**< Smoothing multiplier. */
  size_t penalty_order;                /**< Difference order. */
  double residual_sum_of_squares;      /**< Sum of squared residuals. */
  double total_sum_of_squares;         /**< Sum of squared centred responses. */
  double penalty;                      /**< |D beta|^2. */
  double objective;                    /**< RSS + lambda * penalty. */
  double r_squared;                    /**< 1 - RSS/TSS (1 or 0 for a constant response). */
  double adjusted_r_squared;           /**< With n - edf residual df; R squared when undefined. */
  double effective_degrees_of_freedom; /**< Trace of the smoother matrix. */
  double residual_degrees_of_freedom;  /**< n - edf. */
} datamunge_fda_PSplineFit;

/** @brief Releases @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_fda_PSplineFit_clear(datamunge_fda_PSplineFit* fit);

/** @brief Fits a P-spline to (@p x, @p y) on @p basis with multiplier @p lambda and difference order
 *         @p penalty_order.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_pspline: x.size() must equal y.size()",
 *          "fit_pspline: inputs must not be empty", "fit_pspline: lambda must be finite and nonnegative",
 *          "fit_pspline: penalty order must be positive", "fit_pspline: basis size must exceed penalty
 *          order", "fit_pspline: knots must be finite", "fit_pspline: finite data within the basis domain
 *          required", or a knot-vector error); DATAMUNGE_OVERFLOW (penalty overflow);
 *          DATAMUNGE_RUNTIME_ERROR ("fit_pspline: non-finite normal equations", "fit_pspline: penalized
 *          normal equations are not positive definite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_pspline(const double* x, size_t x_size, const double* y,
                                                         size_t y_size, const datamunge_fda_BSplineBasisView* basis,
                                                         double lambda, size_t penalty_order,
                                                         datamunge_fda_PSplineFit* out);

/** @brief Open uniform knots spanning [min x, max x] for datamunge_fda_fit_pspline() (library-allocated;
 *         release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_pspline: inputs must not be empty",
 *          "fit_pspline: x must be finite", or a knot error); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_uniform_knots(const double* x, size_t x_size, size_t degree,
                                                                   size_t basis_size, double** knots,
                                                                   size_t* knot_count);

/** @brief Spline values at @p points (@p count values) into @p out.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PSplineFitResult::predict: coefficient size
 *          mismatch", "PSplineFitResult::predict: points must be finite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_predict(const datamunge_fda_BSplineBasisView* basis,
                                                             const double* coefficients, size_t coefficient_count,
                                                             const double* points, size_t count, double* out);

/** @brief Generalized cross-validation n RSS / (n - edf)^2 (infinity when n - edf is not positive). */
DATAMUNGE_C_API double datamunge_fda_pspline_gcv(size_t observations, double effective_degrees_of_freedom,
                                                double residual_sum_of_squares);

/** @brief Leave-one-out residuals r_i / (1 - h_i) (NaN when 1 - h_i is negligible) into @p out.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("PSplineFitResult::loo_residuals: leverage size
 *          mismatch"). */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_loo_residuals(const double* residuals, size_t n,
                                                                   const double* leverage, size_t leverage_size,
                                                                   double* out);

/** @brief Mean squared leave-one-out residual (infinity when there are none or one is not finite).
 *  @return As datamunge_fda_pspline_loo_residuals(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_pspline_loo_cv(const double* residuals, size_t n, const double* leverage,
                                                            size_t leverage_size, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_PSPLINE_H */
