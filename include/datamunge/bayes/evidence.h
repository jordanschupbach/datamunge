/** @file evidence.h
 *  @brief Marginal likelihood (evidence) estimators: the Meng-Wong iterative optimal bridge and
 *         variance-corrected thermodynamic integration over power posteriors.
 *
 *  C++: datamunge/bayes/evidence.hpp wraps this API.
 *
 *  References: Meng and Wong (1996), Statistica Sinica 6, eq. 4.1; Friel, Hurn and Wyse (2014),
 *  section 2.1, https://arxiv.org/abs/1209.3198.
 */
#ifndef DATAMUNGE_BAYES_EVIDENCE_H
#define DATAMUNGE_BAYES_EVIDENCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Both log densities at one posterior or proposal draw. */
typedef struct datamunge_bayes_BridgeLogDensities {
  double log_joint;    /**< Log unnormalized target. */
  double log_proposal; /**< Log normalized proposal density. */
} datamunge_bayes_BridgeLogDensities;

/** @brief Bridge estimate and overlap diagnostics. */
typedef struct datamunge_bayes_BridgeSamplingResult {
  double log_evidence;         /**< Estimated log normalizing constant. */
  double overlap;              /**< Mean of the two fitted overlap estimates. */
  double posterior_weight_ess; /**< Kish effective count of posterior contributions. */
  double proposal_weight_ess;  /**< Kish effective count of proposal contributions. */
  double final_log_change;     /**< Absolute log-evidence change in the final iteration. */
  size_t iterations;           /**< Fixed-point updates performed. */
  int converged;               /**< 1 when the final change was at most the tolerance. */
} datamunge_bayes_BridgeSamplingResult;

/** @brief Log evidence by the iterative optimal bridge (log-domain, long double arithmetic).
 *  @param posterior Densities at draws from the target.  @param posterior_size Their number.
 *  @param proposal Densities at draws from the proposal.  @param proposal_size Their number.
 *  @param tolerance Positive finite tolerance on successive log estimates.
 *  @param max_iterations Positive update limit.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("bridge_sampling: samples and iteration
 *          controls must be valid", "bridge_sampling: invalid log density on a draw"),
 *          DATAMUNGE_DOMAIN_ERROR ("bridge_sampling: each sample needs observed support overlap"),
 *          DATAMUNGE_OVERFLOW ("bridge_sampling: log ratio exceeds working range",
 *          "bridge_sampling: iterative estimate exceeds working range", "marginal likelihood:
 *          result exceeds double range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_bridge_sampling(const datamunge_bayes_BridgeLogDensities* posterior,
                                                                 size_t posterior_size,
                                                                 const datamunge_bayes_BridgeLogDensities* proposal,
                                                                 size_t proposal_size, double tolerance,
                                                                 size_t max_iterations,
                                                                 datamunge_bayes_BridgeSamplingResult* out);

/** @brief Log-likelihood moments under one power posterior. */
typedef struct datamunge_bayes_PowerPosteriorRung {
  double inverse_temperature;     /**< Likelihood exponent. */
  double mean_log_likelihood;     /**< Mean untempered log likelihood. */
  double variance_log_likelihood; /**< Its variance. */
} datamunge_bayes_PowerPosteriorRung;

/** @brief Plain and variance-corrected evidence integrals. */
typedef struct datamunge_bayes_ThermodynamicIntegrationResult {
  double log_evidence;         /**< Corrected trapezoidal integral. */
  double trapezoidal;          /**< Ordinary trapezoidal integral. */
  double discretization_error; /**< Magnitude of the correction. */
} datamunge_bayes_ThermodynamicIntegrationResult;

/** @brief Corrected trapezoidal integral of the expected log likelihood from prior to posterior.
 *  @param ladder At least two rungs, temperatures strictly increasing from exactly 0 to 1, finite
 *         means and finite nonnegative variances.  @param size Number of rungs.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("thermodynamic_integration: ladder must span
 *          zero to one", "...: invalid log-likelihood moments", "...: temperatures must strictly
 *          increase") or DATAMUNGE_OVERFLOW ("marginal likelihood: result exceeds double range"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_thermodynamic_integration(
    const datamunge_bayes_PowerPosteriorRung* ladder, size_t size, datamunge_bayes_ThermodynamicIntegrationResult* out);

/** @brief thermodynamic_integration() from raw log-likelihood draws per rung (Welford moments,
 *         variance divisor n - 1).
 *  @param inverse_temperatures Ladder temperatures.  @param temperature_count Their number.
 *  @param draws Row pointers of draws, one row per rung.  @param draw_sizes Row lengths (at least two).
 *  @param draw_rows Number of rows (must equal @p temperature_count).
 *  @param out Receives the result.
 *  @return As datamunge_bayes_thermodynamic_integration(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("thermodynamic_integration: provide draws for every temperature",
 *          "thermodynamic_integration: each rung needs at least two finite draws") and
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_thermodynamic_integration_draws(
    const double* inverse_temperatures, size_t temperature_count, const double* const* draws, const size_t* draw_sizes,
    size_t draw_rows, datamunge_bayes_ThermodynamicIntegrationResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_EVIDENCE_H */
