/** @file normal_models.h
 *  @brief Exact posteriors for Normal models with known observation variances: a common mean,
 *         and the hierarchical (random-effects, "eight schools") model with a half-Cauchy prior
 *         on the between-group standard deviation (Gelman et al., BDA3 section 5.4).
 *
 *  C++: datamunge/bayes/normal_models.hpp wraps this API.
 */
#ifndef DATAMUNGE_BAYES_NORMAL_MODELS_H
#define DATAMUNGE_BAYES_NORMAL_MODELS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Closed-form Normal posterior. */
typedef struct datamunge_bayes_NormalPosterior {
  double mean; /**< Posterior mean. */
  double sd;   /**< Posterior standard deviation. */
} datamunge_bayes_NormalPosterior;

/** @brief Posterior of a common mean given y_i ~ N(mu, sigma_i^2) and mu ~ N(mu0, tau0^2).
 *  @param y Observations.  @param y_size Their number.
 *  @param sigma Known positive standard deviations.  @param sigma_size Their number.
 *  @param mu0 Prior mean.  @param tau0 Positive prior sd (infinite: flat prior).
 *  @param out Receives the posterior.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("normal_mean_posterior: y and sigma must be
 *          non-empty and the same length", "normal_mean_posterior: sigma must be positive",
 *          "normal_mean_posterior: tau0 must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_normal_mean_posterior(const double* y, size_t y_size,
                                                                       const double* sigma, size_t sigma_size,
                                                                       double mu0, double tau0,
                                                                       datamunge_bayes_NormalPosterior* out);

/** @brief log p(y | tau) of the hierarchical Normal model with theta and mu integrated out.
 *  @param mu_sd Positive finite prior sd of mu.  @param tau Nonnegative between-group sd.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (data errors prefixed
 *          "hierarchical_normal_log_marginal: ", or "hierarchical_normal_log_marginal: need finite
 *          mu_sd > 0 and tau >= 0"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_hierarchical_normal_log_marginal(const double* y, size_t y_size,
                                                                                  const double* sigma,
                                                                                  size_t sigma_size, double mu0,
                                                                                  double mu_sd, double tau,
                                                                                  double* out);

/** @brief Posterior summaries of the hierarchical Normal model. Release the arrays with
 *         datamunge_bayes_HierarchicalNormalPosterior_free(). */
typedef struct datamunge_bayes_HierarchicalNormalPosterior {
  double* tau;         /**< Quadrature nodes for tau (grid_points, increasing). */
  double* tau_density; /**< p(tau | y) at each node. */
  size_t grid_points;  /**< Number of nodes. */
  double mu_mean;      /**< Posterior mean of mu. */
  double mu_sd;        /**< Posterior sd of mu. */
  double tau_mean;     /**< Posterior mean of tau. */
  double tau_sd;       /**< Posterior sd of tau. */
  double tau_q05;      /**< 5% quantile of tau. */
  double tau_q50;      /**< Median of tau. */
  double tau_q95;      /**< 95% quantile of tau. */
  double* theta_mean;  /**< Posterior mean of each theta_j (groups entries). */
  double* theta_sd;    /**< Posterior sd of each theta_j. */
  double* shrinkage;   /**< Posterior mean shrinkage sigma_j^2 / (sigma_j^2 + tau^2). */
  size_t groups;       /**< Number of groups J. */
  double log_evidence; /**< log p(y) under the half-Cauchy prior. */
} datamunge_bayes_HierarchicalNormalPosterior;

/** @brief Exact posterior with mu ~ N(mu0, mu_sd^2) and tau ~ half-Cauchy(0, tau_scale), by
 *         midpoint quadrature in u where tau = tau_scale tan(pi u / 2).
 *  @param grid_points Quadrature nodes, at least 10.
 *  @param out Receives the summaries (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (data errors prefixed
 *          "hierarchical_normal_posterior: ", or "hierarchical_normal_posterior: need finite
 *          mu_sd > 0, tau_scale > 0, grid_points >= 10") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_hierarchical_normal_posterior(
    const double* y, size_t y_size, const double* sigma, size_t sigma_size, double mu0, double mu_sd, double tau_scale,
    size_t grid_points, datamunge_bayes_HierarchicalNormalPosterior* out);

/** @brief Releases the arrays of @p posterior (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_bayes_HierarchicalNormalPosterior_free(
    datamunge_bayes_HierarchicalNormalPosterior* posterior);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_NORMAL_MODELS_H */
