/** @file group_sequential.h
 *  @brief Lan–DeMets alpha spending, one-sided group-sequential efficacy boundaries by the
 *         Armitage–McPherson–Rowe recursion, crossing probabilities, drift for a given power and
 *         beta-spending futility designs.
 *
 *  C++: datamunge/stats/group_sequential.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GROUP_SEQUENTIAL_H
#define DATAMUNGE_STATS_GROUP_SEQUENTIAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Spending function families. */
typedef enum datamunge_stats_SpendingFunction {
  DATAMUNGE_STATS_SPENDING_OBRIEN_FLEMING = 0,   /**< 2 - 2 Phi(z_{1-alpha/2} / sqrt t). */
  DATAMUNGE_STATS_SPENDING_POCOCK = 1,           /**< alpha log(1 + (e - 1) t). */
  DATAMUNGE_STATS_SPENDING_POWER = 2,            /**< alpha t^rho, rho > 0. */
  DATAMUNGE_STATS_SPENDING_HWANG_SHIH_DECANI = 3 /**< alpha (1 - e^{-gamma t}) / (1 - e^{-gamma}). */
} datamunge_stats_SpendingFunction;

/** @brief A spending function with its total error (C++ defaults: O'Brien–Fleming, 0.025, 1). */
typedef struct datamunge_stats_AlphaSpending {
  datamunge_stats_SpendingFunction function; /**< Spending family. */
  double alpha;                              /**< Total one-sided error in (0, 0.5). */
  double parameter;                          /**< rho (power) or gamma (Hwang–Shih–DeCani). */
} datamunge_stats_AlphaSpending;

/** @brief Error spent by information fraction @p t (fractions above one count as one).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("alpha_spent: t must be finite and
 *          nonnegative", "alpha_spent: alpha must be in (0, 0.5)", "alpha_spent: power family needs
 *          rho > 0", "alpha_spent: gamma must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_alpha_spent(double t, const datamunge_stats_AlphaSpending* spending,
                                                            double* out);

/** @brief Upper efficacy boundaries for @p n looks.
 *  @param z Receives @p n boundaries on the Z scale (infinite where nothing is spent).
 *  @param nominal_alpha Receives @p n one-look thresholds 1 - Phi(z).
 *  @param cumulative_alpha Receives @p n spent errors.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("group sequential: need at least one look",
 *          "group sequential: fractions must increase strictly within (0, 1]", or a spending error)
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_group_sequential_boundaries(
    const double* fractions, size_t n, const datamunge_stats_AlphaSpending* spending, double* z, double* nominal_alpha,
    double* cumulative_alpha);

/** @brief Boundary-crossing probabilities for a drift.
 *  @param stage Receives @p n first-crossing probabilities per look.
 *  @param cumulative Receives their running sums.
 *  @param total Receives the probability of crossing at any look.
 *  @param expected_fraction Receives the expected information fraction at stopping.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (fraction errors,
 *          "boundary_crossing_probabilities: need one boundary per look",
 *          "boundary_crossing_probabilities: NaN boundary or nonfinite drift") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_boundary_crossing_probabilities(
    const double* fractions, size_t n, const double* z, size_t nz, double drift, double* stage, double* cumulative,
    double* total, double* expected_fraction);

/** @brief Drift at which the boundaries are crossed with probability @p power.
 *  @return DATAMUNGE_OK, the errors of datamunge_stats_boundary_crossing_probabilities(), or
 *          DATAMUNGE_INVALID_ARGUMENT ("drift_for_power: power must lie between the size and 1",
 *          "drift_for_power: power not reachable"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_drift_for_power(const double* fractions, size_t n, const double* z,
                                                                size_t nz, double power, double* out);

/** @brief Scalars of a beta-spending futility design; the arrays are passed separately. */
typedef struct datamunge_stats_FutilityDesign {
  double drift;       /**< Drift at which power is 1 - beta with futility stopping. */
  double fixed_drift; /**< z_{1-alpha} + z_{1-beta} of the fixed-sample design. */
  double inflation;   /**< (drift / fixed_drift)^2. */
} datamunge_stats_FutilityDesign;

/** @brief Efficacy boundaries from @p alpha_spending and nonbinding futility boundaries from
 *         @p beta_spending (its alpha is the total beta), at the drift that gives power 1 - beta.
 *  @param efficacy, futility, cumulative_alpha, cumulative_beta Receive @p n values each.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (fraction and spending errors,
 *          "group_sequential_futility: the last fraction must be 1", "group_sequential_futility:
 *          total beta must lie in (0, 0.5)") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_group_sequential_futility(
    const double* fractions, size_t n, const datamunge_stats_AlphaSpending* alpha_spending,
    const datamunge_stats_AlphaSpending* beta_spending, double* efficacy, double* futility, double* cumulative_alpha,
    double* cumulative_beta, datamunge_stats_FutilityDesign* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GROUP_SEQUENTIAL_H */
