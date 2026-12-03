/** @file inla_diagnostics.h
 *  @brief INLA moment accounting, retained Gaussian-mixture latent densities and quantiles, and the
 *         direct scalar quadrature reference.
 *
 *  The diagnostics read an INLA result through datamunge_bayes_INLAResultView, a borrowed view whose
 *  arrays carry their own lengths (so that results assembled by hand can be checked for
 *  compatible shapes); datamunge_bayes_INLAResult_view() builds one over a result of
 *  datamunge_bayes_INLA_fit(). Tables come back as numeric columns; the C++ wrapper adds the column
 *  names and builds the DataFrame.
 *
 *  C++: datamunge/bayes/inla_diagnostics.hpp (inla_conditional_table, inla_latent_summary,
 *  inla_grid_table, inla_latent_density, inla_latent_quantile, inla_scalar_reference) wraps this API.
 */
#ifndef DATAMUNGE_BAYES_INLA_DIAGNOSTICS_H
#define DATAMUNGE_BAYES_INLA_DIAGNOSTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/bayes/grid_posterior.h>
#include <datamunge/bayes/inla.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed view of a conditional INLA fit (C++ INLAConditional). */
typedef struct datamunge_bayes_INLAConditionalView {
  datamunge_cvec_f64 mode;       /**< Conditional latent mode (p values). */
  datamunge_cmat_f64 covariance; /**< Inverse negative Hessian (p x p). */
} datamunge_bayes_INLAConditionalView;

/** @brief Borrowed view of an INLA result (C++ INLAResult); every array carries its own length. */
typedef struct datamunge_bayes_INLAResultView {
  datamunge_cvec_f64 latent_mean;              /**< Weighted conditional modes (p = its length). */
  datamunge_cvec_f64 latent_sd;                /**< Total mixture SDs. */
  datamunge_cvec_f64 latent_within_variance;   /**< E_theta[Var(x_j | theta, y)]. */
  datamunge_cvec_f64 latent_between_variance;  /**< Var_theta[mode_j(theta)]. */
  size_t theta_dim;                            /**< Number of hyperparameters. */
  datamunge_cvec_f64 theta_grid;               /**< Row-major K x theta_dim coordinates. */
  datamunge_cvec_f64 theta_grid_weights;       /**< K normalized mixture weights (K = its length). */
  datamunge_cvec_f64 theta_grid_cell_volumes;  /**< Cell measures. */
  datamunge_cvec_f64 theta_log_posterior;      /**< Log integrand per retained point. */
  const size_t* conditional_iterations;        /**< Newton updates per point. */
  size_t conditional_iterations_size;          /**< Length of conditional_iterations. */
  datamunge_cvec_f64 conditional_gradient_inf; /**< Final score norm per point. */
  const datamunge_cvec_f64* conditional_means; /**< Conditional modes, one view per point. */
  size_t conditional_means_size;               /**< Number of conditional_means views. */
  const datamunge_cmat_f64* conditional_covariances; /**< Inverse negative Hessians, one view per point. */
  size_t conditional_covariances_size;               /**< Number of conditional_covariances views. */
} datamunge_bayes_INLAResultView;

/** @brief A view over @p result; @p means and @p covariances are caller buffers of result->grid_size
 *         views that the returned view borrows (as it borrows @p result). */
DATAMUNGE_C_API datamunge_bayes_INLAResultView datamunge_bayes_INLAResult_view(const datamunge_bayes_INLAResult* result,
                                                                             datamunge_cvec_f64* means,
                                                                             datamunge_cmat_f64* covariances);

/** @brief Conditional standard deviations sqrt(covariance(j, j)) of a conditional fit (the sd column of
 *         C++ inla_conditional_table()).
 *  @param fit The fit.  @param sd Caller buffer of p = fit->mode.size values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA diagnostics: invalid conditional shape",
 *          "INLA diagnostics: invalid conditional variance/mode"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_conditional_table(const datamunge_bayes_INLAConditionalView* fit,
                                                                        double* sd);

/** @brief Validates the mixture moments and writes total variances latent_sd^2 (the total_variance
 *         column of C++ inla_latent_summary()).
 *  @param fit The result.  @param total_variance Caller buffer of p = fit->latent_mean.size values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA diagnostics: moment shape mismatch",
 *          "INLA diagnostics: invalid mixture moments"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_latent_summary(const datamunge_bayes_INLAResultView* fit,
                                                                     double* total_variance);

/** @brief The retained grid as a column-major K x (theta_dim + 5 + p) table with the columns
 *         theta_0..theta_{d-1}, weight, cell_volume, log_posterior, iterations, gradient_inf,
 *         mode_0..mode_{p-1}.
 *  @param fit The result.  @param table Receives the datamunge_alloc() table (release with datamunge_free();
 *         NULL when it is empty).  @param rows Receives K.  @param cols Receives the column count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA diagnostics: incompatible mixture shapes",
 *          "INLA diagnostics: invalid mixture component", "INLA diagnostics: invalid Gaussian moments",
 *          "INLA diagnostics: weights not normalized", "INLA diagnostics: grid diagnostic shape
 *          mismatch"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_grid_table(const datamunge_bayes_INLAResultView* fit,
                                                                 double** table, size_t* rows, size_t* cols);

/** @brief Density of the retained Gaussian mixture of latent @p component at @p values.
 *  @param fit The result.  @param component Latent coordinate.  @param values Evaluation points.
 *  @param count Number of points.  @param density Caller buffer of @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the mixture errors of datamunge_bayes_inla_grid_table(),
 *          "INLA diagnostics: invalid component", "INLA diagnostics: nonfinite evaluation point"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_latent_density(const datamunge_bayes_INLAResultView* fit,
                                                                     size_t component, const double* values,
                                                                     size_t count, double* density);

/** @brief Quantile of the retained latent Gaussian mixture by bracketing and at most 120 bisection steps.
 *  @param fit The result.  @param component Latent coordinate.  @param probability In (0, 1).
 *  @param out Receives the quantile.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the mixture errors, "INLA quantile: invalid coordinate
 *          or probability"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_latent_quantile(const datamunge_bayes_INLAResultView* fit,
                                                                      size_t component, double probability,
                                                                      double* out);

/** @brief Direct midpoint quadrature (datamunge_bayes_grid_posterior()) of the scalar-intercept
 *         posterior: sum of the observation log densities at eta = x plus the N(0, 1/precision) log prior.
 *  @param y Responses.  @param n Their count.  @param likelihood Observation density (only log_density is used).
 *  @param precision Prior precision.  @param theta Fixed hyperparameters.  @param theta_dim Their count.
 *  @param lower Left endpoint.  @param upper Right endpoint.  @param points Number of cells.
 *  @param out Receives the posterior (release with datamunge_bayes_GridPosterior_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA reference: nonempty model and positive precision
 *          required", "INLA reference: nonfinite response", "INLA reference: nonfinite theta", and the
 *          errors of datamunge_bayes_grid_posterior()); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_scalar_reference(
    const double* y, size_t n, const datamunge_bayes_INLALikelihood* likelihood, double precision,
    const double* theta, size_t theta_dim, double lower, double upper, size_t points,
    datamunge_bayes_GridPosterior* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_INLA_DIAGNOSTICS_H */
