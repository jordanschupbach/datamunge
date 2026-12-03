/** @file inla.h
 *  @brief Dense Gaussian-strategy integrated nested Laplace approximation (INLA): conditional
 *         Newton fits of a latent Gaussian field and finite-grid hyperparameter mixtures.
 *
 *  Model: eta = D x, x | theta ~ N(0, Q(theta)^-1), conditionally independent observations.
 *  At each theta a safeguarded Newton loop finds the latent mode and the inverse negative
 *  Hessian; the Laplace log integrand is log prior(theta) + .5 log|Q| + log likelihood
 *  - .5 x'Qx - .5 log|H|. The hyperparameter mode is searched by differential evolution
 *  (optim/differential_evolution.h) inside a box; Grid integration then mixes the conditional
 *  Gaussians on a rotated tensor grid, EmpiricalBayes keeps the mode only.
 *
 *  Callbacks run synchronously on the calling thread. Likelihood and log-prior callbacks that
 *  return a status other than DATAMUNGE_OK abort the call with that status; a precision
 *  callback that fails only marks its hyperparameter point unusable.
 *
 *  C++: datamunge/bayes/inla.hpp (INLA, INLAOptions, INLAResult, INLAConditional and the
 *  inla_*_likelihood factories) wraps this API.
 *
 *  References: Rue, Martino and Chopin (2009), JRSS B 71, 319-392; Tierney and Kadane (1986),
 *  JASA 81, 82-86.
 */
#ifndef DATAMUNGE_BAYES_INLA_H
#define DATAMUNGE_BAYES_INLA_H

#include <datamunge/bayes/inla_integration_strategy.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Log likelihood of one observation with its first derivative and negative second
 *         derivative in eta (C++ INLALikelihoodPoint). */
typedef struct datamunge_bayes_INLALikelihoodPoint {
  double log_density; /**< Normalized observation log density, including constants. */
  double score;       /**< Derivative of the log density with respect to eta. */
  double curvature;   /**< Negative second derivative in eta, nonnegative. */
} datamunge_bayes_INLALikelihoodPoint;

/** @brief Likelihood callback (y, eta, theta) -> @p out; theta is borrowed for the call. */
typedef datamunge_status (*datamunge_bayes_INLALikelihoodFn)(void* self, double y, double eta,
                                                             const double* theta, size_t theta_dim,
                                                             datamunge_bayes_INLALikelihoodPoint* out);
/** @brief Precision callback: writes the p-by-p row-major latent precision Q(theta) to @p q.
 *  Any status other than DATAMUNGE_OK marks the point unusable (it is skipped, not raised). */
typedef datamunge_status (*datamunge_bayes_INLAPrecisionFn)(void* self, const double* theta, size_t theta_dim,
                                                            double* q, size_t p);
/** @brief Scalar callback of theta (log hyperprior, Gaussian noise SD): writes @p value. */
typedef datamunge_status (*datamunge_bayes_INLAScalarFn)(void* self, const double* theta, size_t theta_dim,
                                                         double* value);

/** @brief Observation likelihood (C++ INLALikelihoodFn): @p self is passed to @p evaluate. */
typedef struct datamunge_bayes_INLALikelihood {
  void*                            self;     /**< Callback context. */
  datamunge_bayes_INLALikelihoodFn evaluate; /**< Evaluation (NULL means no callback). */
} datamunge_bayes_INLALikelihood;
/** @brief Latent precision builder (C++ INLAPrecisionFn). */
typedef struct datamunge_bayes_INLAPrecision {
  void*                           self;     /**< Callback context. */
  datamunge_bayes_INLAPrecisionFn evaluate; /**< Builder (NULL means no callback). */
} datamunge_bayes_INLAPrecision;
/** @brief Function of theta returning one number (C++ INLALogPriorFn, Gaussian sigma callback).
 *  A log prior returns negative infinity for excluded points. */
typedef struct datamunge_bayes_INLAScalar {
  void*                        self;     /**< Callback context. */
  datamunge_bayes_INLAScalarFn evaluate; /**< Evaluation (NULL means no callback). */
} datamunge_bayes_INLAScalar;

/** @brief Numerical controls (C++ INLAOptions). */
typedef struct datamunge_bayes_INLAOptions {
  int      strategy;              /**< A datamunge_bayes_INLAIntegrationStrategy value (default GRID). */
  size_t   newton_max_iterations; /**< Positive conditional Newton update budget (default 100). */
  double   newton_tolerance;      /**< Positive step tolerance times (1 + mode inf-norm) (default 1e-8). */
  size_t   grid_points_per_dim;   /**< Odd, at least 3 for Grid (default 7). */
  double   grid_span;             /**< Positive whitened half-span in curvature-SD units (default 4). */
  size_t   mode_population_size;  /**< Differential-evolution population, at least 4 (default 40). */
  size_t   mode_max_generations;  /**< Positive maximum DE generations (default 200). */
  uint64_t seed;                  /**< DE seed (default 42). */
} datamunge_bayes_INLAOptions;

/** @brief One converged Gaussian approximation at fixed hyperparameters (C++ INLAConditional).
 *  Arrays are library-allocated; release them with datamunge_bayes_INLAConditional_free(). */
typedef struct datamunge_bayes_INLAConditional {
  size_t  latent_dim;              /**< Latent dimension p. */
  double* mode;                    /**< Conditional latent mode (p values). */
  double* covariance;              /**< Inverse negative Hessian, row-major p x p. */
  double  log_marginal_likelihood; /**< Conditional Laplace log integral over the latent field. */
  size_t  iterations;              /**< Accepted Newton updates. */
  double  gradient_inf;            /**< Conditional log-posterior score infinity norm at the mode. */
} datamunge_bayes_INLAConditional;

/** @brief Gaussian-mixture summaries and the retained hyperparameter grid (C++ INLAResult).
 *  K is the number of retained grid points. Arrays are library-allocated; release them with
 *  datamunge_bayes_INLAResult_free(). */
typedef struct datamunge_bayes_INLAResult {
  size_t  latent_dim;               /**< Latent dimension p. */
  size_t  theta_dim;                /**< Number of hyperparameters. */
  size_t  grid_size;                /**< Retained grid points K. */
  double* latent_mean;              /**< Weighted conditional modes (p values). */
  double* latent_sd;                /**< Square roots of total mixture marginal variances (p values). */
  double* theta_mean;               /**< Weighted theta means (theta_dim values). */
  double* theta_sd;                 /**< Theta SDs (theta_dim values), zero in EB. */
  double  log_marginal_likelihood;  /**< Grid Laplace log integral; NaN for EB. */
  double* theta_grid;               /**< Row-major K x theta_dim coordinates. */
  double* theta_grid_weights;       /**< K normalized mixture weights. */
  double* theta_mode;               /**< DE-selected hyperposterior mode (theta_dim values). */
  double  log_posterior_at_mode;    /**< Conditional Laplace log evidence plus log prior at the mode. */
  double* theta_log_posterior;      /**< Same log integrand at each retained point (K values). */
  double* conditional_means;        /**< Row-major K x p conditional modes. */
  double* conditional_covariances;  /**< K row-major p x p inverse negative Hessians, one after another. */
  size_t* conditional_iterations;   /**< Accepted Newton updates per point (K values). */
  double* conditional_gradient_inf; /**< Final score norm per point (K values). */
  double* latent_covariance;        /**< Mixture covariance, row-major p x p. */
  double* latent_within_variance;   /**< E_theta[Var(x_j | theta, y)] (p values). */
  double* latent_between_variance;  /**< Var_theta[mode_j(theta)] (p values). */
  double  grid_cell_volume;         /**< Constant rotated-grid cell volume; 1 for EB. */
  double* theta_grid_cell_volumes;  /**< Actual cell measures (K values). */
  int     grid_covariance_fallback; /**< Nonzero when the hyper-Hessian failed and (box width/4)^2 was used. */
  double  grid_edge_mass;           /**< Retained weight at the outer whitened-grid index layer. */
  size_t  grid_requested_points;    /**< Tensor-grid candidates (1 for EB). */
  size_t  grid_skipped_points;      /**< Candidates outside the box or with unusable fits. */
} datamunge_bayes_INLAResult;

/** @brief The documented default controls of datamunge_bayes_INLAOptions. */
DATAMUNGE_C_API datamunge_bayes_INLAOptions datamunge_bayes_INLAOptions_default(void);

/** @brief Validates @p options (the C++ INLA constructor's checks).
 *  @param options Controls.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA: invalid strategy", "INLA: invalid
 *          numerical controls", "INLA: grid points must be odd and at least three"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_INLAOptions_validate(const datamunge_bayes_INLAOptions* options);

/** @brief Fits bounded hyperparameters and combines conditional Gaussian moments (C++ INLA::fit).
 *
 *  The mode is searched by differential evolution started at @p theta_init; Grid integration
 *  then builds a finite-difference hyper-Hessian with inward probes at the box boundary (or the
 *  (box width / 4)^2 fallback), rotates a tensor grid along its eigenvectors, skips points
 *  outside the box or with unusable fits, and clips/recenters boundary cells when theta_dim is 1.
 *  @param options Validated controls.
 *  @param design Finite nonempty n x p design D.
 *  @param y Responses.  @param y_size Must equal n.
 *  @param likelihood Observation likelihood.  @param precision Latent precision builder.
 *  @param log_prior Log hyperprior on the theta scale.
 *  @param theta_lower Finite lower bounds.  @param lower_size Must equal theta_dim.
 *  @param theta_upper Finite upper bounds, above the lower ones.  @param upper_size Must equal theta_dim.
 *  @param theta_init Finite in-box start.  @param theta_dim Number of hyperparameters (nonzero).
 *  @param out Receives the result (left untouched on failure).
 *  @return DATAMUNGE_OK; an options error (see datamunge_bayes_INLAOptions_validate());
 *          DATAMUNGE_INVALID_ARGUMENT ("INLA::fit: nonempty model and callbacks required",
 *          "INLA::fit: nonfinite design", "INLA::fit: nonfinite response", "INLA::fit: design row
 *          count must match y size", "INLA::fit: theta_init must be non-empty", "INLA::fit:
 *          theta_lower/theta_upper must match theta_init's size", "INLA::fit: theta_dim (<d>)
 *          exceeds the practical grid-integration limit (4); use
 *          INLAIntegrationStrategy::EmpiricalBayes for higher-dimensional theta", "INLA::fit:
 *          invalid hyperparameter box/initial value", "INLA::fit: grid exceeds one million
 *          points"); DATAMUNGE_RUNTIME_ERROR ("INLA::fit: failed to evaluate the Laplace
 *          approximation at the mode of theta", "INLA::fit: every grid point around the theta
 *          mode was unusable"); DATAMUNGE_NO_MEMORY; or a likelihood/log-prior callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_INLA_fit(const datamunge_bayes_INLAOptions*    options,
                                                         datamunge_cmat_f64                    design,
                                                         const double*                         y,
                                                         size_t                                y_size,
                                                         const datamunge_bayes_INLALikelihood* likelihood,
                                                         const datamunge_bayes_INLAPrecision*  precision,
                                                         const datamunge_bayes_INLAScalar*     log_prior,
                                                         const double*                         theta_lower,
                                                         size_t                                lower_size,
                                                         const double*                         theta_upper,
                                                         size_t                                upper_size,
                                                         const double*                         theta_init,
                                                         size_t                                theta_dim,
                                                         datamunge_bayes_INLAResult*           out);

/** @brief Approximates the latent posterior at a fixed precision and hyperparameters
 *         (C++ INLA::conditional), with the same safeguarded Newton loop as the fit.
 *  @param options Validated controls (only the Newton controls are used).
 *  @param design Finite nonempty n x p design.
 *  @param y Responses.  @param y_size Must equal n.
 *  @param likelihood Observation likelihood.
 *  @param precision Finite symmetric SPD p x p prior precision.
 *  @param theta Finite hyperparameters passed to the likelihood (may be NULL when @p theta_dim is 0).
 *  @param theta_dim Their count.
 *  @param out Receives the fit (left untouched on failure).
 *  @return DATAMUNGE_OK; an options error; DATAMUNGE_INVALID_ARGUMENT ("INLA::conditional:
 *          nonempty aligned design and likelihood required", "INLA::conditional: nonfinite
 *          design", "INLA::conditional: nonfinite response", "INLA::conditional: nonfinite
 *          theta"); DATAMUNGE_RUNTIME_ERROR ("INLA::conditional: invalid precision or failed
 *          Newton convergence"); DATAMUNGE_NO_MEMORY; or the likelihood's status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_INLA_conditional(const datamunge_bayes_INLAOptions*    options,
                                                                 datamunge_cmat_f64                    design,
                                                                 const double*                         y,
                                                                 size_t                                y_size,
                                                                 const datamunge_bayes_INLALikelihood* likelihood,
                                                                 datamunge_cmat_f64                    precision,
                                                                 const double*                         theta,
                                                                 size_t                                theta_dim,
                                                                 datamunge_bayes_INLAConditional*      out);

/** @brief Releases the arrays of @p result and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_bayes_INLAResult_free(datamunge_bayes_INLAResult* result);

/** @brief Releases the arrays of @p conditional and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_bayes_INLAConditional_free(datamunge_bayes_INLAConditional* conditional);

/** @brief Normal likelihood with identity link and noise SD sigma(theta), including the density
 *         constant: log N(y; eta, sigma), score (y - eta)/sigma^2, curvature 1/sigma^2.
 *
 *  A datamunge_bayes_INLALikelihoodFn: @p self points to the datamunge_bayes_INLAScalar giving
 *  sigma (see datamunge_bayes_inla_gaussian_likelihood()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA Gaussian: finite y/eta required",
 *          "INLA Gaussian: finite positive representable variance required"); or sigma's status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_gaussian_likelihood_evaluate(
    void* self, double y, double eta, const double* theta, size_t theta_dim, datamunge_bayes_INLALikelihoodPoint* out);

/** @brief Builds the Gaussian likelihood table over a borrowed sigma callback.
 *  @param sigma_of_theta Noise SD callback; must outlive every use of @p out.
 *  @param out Receives {sigma_of_theta, datamunge_bayes_inla_gaussian_likelihood_evaluate}.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("inla_gaussian_likelihood: sigma callback
 *          required") when @p sigma_of_theta or its evaluate is NULL. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_gaussian_likelihood(const datamunge_bayes_INLAScalar* sigma_of_theta,
                                                                         datamunge_bayes_INLALikelihood*   out);

/** @brief Stable Bernoulli logit likelihood: score y - p, curvature p(1 - p); ignores theta and
 *         @p self.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA Bernoulli: y must be zero or one and eta
 *          finite"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_binomial_logit_likelihood_evaluate(
    void* self, double y, double eta, const double* theta, size_t theta_dim, datamunge_bayes_INLALikelihoodPoint* out);

/** @brief Poisson log-link likelihood including the log factorial: score y - exp(eta), curvature
 *         exp(eta); ignores theta and @p self.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("INLA Poisson: finite nonnegative integer count
 *          and finite eta required"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_inla_poisson_log_likelihood_evaluate(
    void* self, double y, double eta, const double* theta, size_t theta_dim, datamunge_bayes_INLALikelihoodPoint* out);

/** @brief The Bernoulli logit likelihood table {NULL, datamunge_bayes_inla_binomial_logit_likelihood_evaluate}. */
DATAMUNGE_C_API datamunge_bayes_INLALikelihood datamunge_bayes_inla_binomial_logit_likelihood(void);

/** @brief The Poisson log likelihood table {NULL, datamunge_bayes_inla_poisson_log_likelihood_evaluate}. */
DATAMUNGE_C_API datamunge_bayes_INLALikelihood datamunge_bayes_inla_poisson_log_likelihood(void);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_INLA_H */
