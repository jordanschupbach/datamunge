/** @file inla_mixed_model.h
 *  @brief Numerical core of the single-grouping-factor INLA mixed model: option and response
 *         validation, the latent design [X | group-placed Z], the bounded factor-scale priors, the
 *         latent precision and likelihood handed to datamunge_bayes_INLA_fit(), and the plug-in and
 *         grid-averaged variance components.
 *
 *  Latent coordinates are the p fixed effects followed by one q-wide random-effect block per group.
 *  The hyperparameters theta are the q(q+1)/2 entries of the lower-triangular covariance factor
 *  Lambda packed row-major ((0,0), (1,0), (1,1), ...; see stats/detail/mixed_model_formula.h),
 *  followed for the Gaussian family by the residual log SD. The group-block precision is
 *  (Lambda Lambda')^-1; fixed effects have independent N(0, fixed_effect_prior_sd^2) priors. Each
 *  theta coordinate has a proper uniform prior on its box: diagonal Lambda entries in
 *  [lambda_diag_epsilon, lambda_bound], off-diagonal ones in [-lambda_bound, lambda_bound], and the
 *  log SD within log_sigma_search_radius of the log response SD.
 *
 *  C++: datamunge/stats/inla_mixed_model.hpp (INLAMixedModel) wraps this API; formula parsing,
 *  data-frame access, group keys, prediction rows and the printed summary stay in the wrapper.
 *
 *  References: Rue, Martino and Chopin (2009), JRSS B 71, 319-392.
 */
#ifndef DATAMUNGE_STATS_INLA_MIXED_MODEL_H
#define DATAMUNGE_STATS_INLA_MIXED_MODEL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/bayes/inla.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Conditional observation families (C++ INLAMixedModelFamily). */
typedef enum datamunge_stats_INLAMixedModelFamily {
  DATAMUNGE_STATS_INLA_MIXED_MODEL_GAUSSIAN = 0, /**< Normal, identity link, integrated residual log SD. */
  DATAMUNGE_STATS_INLA_MIXED_MODEL_BINOMIAL = 1, /**< Bernoulli zero/one outcomes, logit link. */
  DATAMUNGE_STATS_INLA_MIXED_MODEL_POISSON = 2   /**< Nonnegative integer counts, log link. */
} datamunge_stats_INLAMixedModelFamily;

/** @brief Prior and numerical controls (C++ INLAMixedModelOptions). */
typedef struct datamunge_stats_INLAMixedModelOptions {
  int family;                     /**< A datamunge_stats_INLAMixedModelFamily value. Default Gaussian. */
  int strategy;                   /**< A datamunge_bayes_INLAIntegrationStrategy value. Default Grid. */
  double fixed_effect_prior_sd;   /**< Positive finite fixed-effect prior SD. Default 1000. */
  double lambda_diag_epsilon;     /**< Positive factor diagonal lower bound. Default 1e-3. */
  double lambda_bound;            /**< Finite factor bound above epsilon. Default 5. */
  double log_sigma_search_radius; /**< Positive Gaussian log-sigma half-width. Default 3. */
  size_t grid_points_per_dim;     /**< Odd, at least 3, for Grid. Default 7. */
  double grid_span;               /**< Positive whitened-grid half-span. Default 4. */
  size_t mode_population_size;    /**< DE population, at least four. Default 40. */
  size_t mode_max_generations;    /**< Positive DE generation budget. Default 200. */
  uint64_t seed;                  /**< DE seed. Default 42. */
} datamunge_stats_INLAMixedModelOptions;

/** @brief The documented defaults (see the field comments). */
DATAMUNGE_C_API datamunge_stats_INLAMixedModelOptions datamunge_stats_INLAMixedModelOptions_default(void);

/** @brief The INLAMixedModel constructor's option checks (the INLA numerical controls are checked by
 *         datamunge_stats_inla_mixed_model_fit()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLAMixedModel: invalid family", checked first;
 *          "INLAMixedModel: invalid prior/bound controls"). */
DATAMUNGE_C_API datamunge_status
datamunge_stats_INLAMixedModelOptions_validate(const datamunge_stats_INLAMixedModelOptions* options);

/** @brief Checks complete responses for @p family: finite; zero or one (binomial); nonnegative
 *         integers (Poisson). The first invalid value decides the error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLAMixedModel: nonfinite response",
 *          "INLAMixedModel: Bernoulli outcome must be zero or one", "INLAMixedModel: Poisson outcome
 *          must be a nonnegative integer"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_inla_mixed_model_validate_response(int family, const double* y,
                                                                                  size_t n);

/** @brief Number of packed covariance-factor hyperparameters, q(q+1)/2. */
DATAMUNGE_C_API size_t datamunge_stats_inla_mixed_model_lambda_count(size_t q);

/** @brief Builds the latent design and priors and runs datamunge_bayes_INLA_fit().
 *  @param options Controls (validated with datamunge_stats_INLAMixedModelOptions_validate()).
 *  @param x Fixed-effect design, n x p.  @param y Validated responses (n values).
 *  @param z Random-effect covariates, n x q (q >= 1; the intercept column holds ones).
 *  @param group_index Group of each row, below @p num_groups.  @param num_groups Number of groups.
 *  @param latent_design Receives D = [X | group-placed Z], n x (p + q * num_groups); every entry is written.
 *  @param out Receives the INLA result (release with datamunge_bayes_INLAResult_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("INLAMixedModel: inconsistent design dimensions");
 *          DATAMUNGE_OUT_OF_RANGE ("INLAMixedModel: group index out of range"); the errors of
 *          datamunge_bayes_INLA_fit() (options, likelihood and convergence); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_inla_mixed_model_fit(
    const datamunge_stats_INLAMixedModelOptions* options, datamunge_cmat_f64 x, const double* y,
    datamunge_cmat_f64 z, const size_t* group_index, size_t num_groups, datamunge_mat_f64 latent_design,
    datamunge_bayes_INLAResult* out);

/** @brief Random-effect SDs at a theta point: sd_i = sqrt(sum_k Lambda(i, k)^2) (row norms of Lambda).
 *  @param theta Hyperparameters (at least q(q+1)/2 values).  @param theta_size Their count.
 *  @param q Random-effect terms.  @param sd Receives q values.
 *  @return DATAMUNGE_OK; the errors of datamunge_stats_detail_build_lambda(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_inla_mixed_model_std_devs(const double* theta, size_t theta_size,
                                                                          size_t q, double* sd);

/** @brief Gaussian residual SD exp(theta[q(q+1)/2]) at a theta point.
 *  @return DATAMUNGE_OK; DATAMUNGE_LOGIC_ERROR ("INLAMixedModel::residual_std_dev: only defined for the
 *          Gaussian family"); DATAMUNGE_OUT_OF_RANGE ("INLAMixedModel: theta has no residual log SD"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_inla_mixed_model_residual_std_dev(int family, const double* theta,
                                                                                  size_t theta_size, size_t q,
                                                                                  double* sd);

/** @brief Grid-averaged physical SDs: at every grid point the random-effect SDs (and, when
 *         @p has_residual, the residual SD) are computed, then their weighted means and SDs.
 *  @param theta_grid Row-major k x theta_dim points.  @param weights k mixture weights.
 *  @param k Grid size.  @param theta_dim Hyperparameter count.  @param q Random-effect terms.
 *  @param has_residual Nonzero for the Gaussian family (theta_dim > q(q+1)/2).
 *  @param mean Receives q + (has_residual != 0) weighted means.  @param sd Receives as many weighted SDs.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLAMixedModel: theta grid too narrow");
 *          the errors of datamunge_stats_detail_build_lambda(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_inla_mixed_model_variance_components(
    const double* theta_grid, const double* weights, size_t k, size_t theta_dim, size_t q, int has_residual,
    double* mean, double* sd);

/** @brief Inverse link: identity (Gaussian), logistic 1 / (1 + exp(-eta)) (binomial), exp (Poisson);
 *         0 for an unknown family. */
DATAMUNGE_C_API double datamunge_stats_inla_mixed_model_inverse_link(int family, double eta);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_INLA_MIXED_MODEL_H */
