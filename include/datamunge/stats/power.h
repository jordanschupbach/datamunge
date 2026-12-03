/** @file power.h
 *  @brief Power and integer sample-size inversion for t, ANOVA, two-proportion, survival
 *         (Schoenfeld) and cluster-randomized designs.
 *
 *  C++: datamunge/stats/power.hpp wraps this API. Pairs of the C++ API (risks, allocations, group
 *  sizes) are passed as two scalars.
 */
#ifndef DATAMUNGE_STATS_POWER_H
#define DATAMUNGE_STATS_POWER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Variance inflation of a clustered sample (C++ ClusterDesignEffect). */
typedef struct datamunge_stats_ClusterDesignEffect {
  double design_effect;         /**< Variance divided by the variance under independent individuals. */
  double effective_sample_size; /**< Independent individuals giving the same mean variance. */
} datamunge_stats_ClusterDesignEffect;

/** @brief Cluster-randomized power with per-arm design effects (C++ ClusterRandomizedPower). */
typedef struct datamunge_stats_ClusterRandomizedPower {
  double power;                               /**< Normal-reference rejection probability. */
  datamunge_stats_ClusterDesignEffect first;  /**< First arm. */
  datamunge_stats_ClusterDesignEffect second; /**< Second arm. */
} datamunge_stats_ClusterRandomizedPower;

/** @brief Noncentral-t power of a one-sample (or paired) t test with n observations.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_sample_t_test_power(size_t n, double standardized_effect,
                                                                         double alpha,
                                                                         datamunge_stats_Alternative alternative,
                                                                         double* out);
/** @brief Power of the pooled two-sample t test.  @return As above. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pooled_t_test_power(size_t first, size_t second,
                                                                     double standardized_effect, double alpha,
                                                                     datamunge_stats_Alternative alternative,
                                                                     double* out);
/** @brief Smallest n reaching @p target_power for the one-sample t test.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, DOMAIN_ERROR (unattainable), OVERFLOW or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_sample_t_test_sample_size(
    double standardized_effect, double target_power, double alpha, datamunge_stats_Alternative alternative,
    size_t* out);
/** @brief Smallest allocation multiple reaching @p target_power for the pooled t test.
 *  @return As datamunge_stats_one_sample_t_test_sample_size(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_pooled_t_test_sample_size(
    double standardized_effect, double target_power, size_t allocation_first, size_t allocation_second,
    double alpha, datamunge_stats_Alternative alternative, size_t* first, size_t* second);
/** @brief Noncentral-F power of the one-way ANOVA F test.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_way_anova_power(const double* means, size_t means_size,
                                                                     const size_t* group_sizes,
                                                                     size_t group_sizes_size, double common_variance,
                                                                     double alpha, double* out);
/** @brief Normal-approximation power of the two-proportion test.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_two_proportion_power(size_t first, size_t second, double null_first,
                                                                      double null_second, double alternative_first,
                                                                      double alternative_second, double alpha,
                                                                      datamunge_stats_Alternative alternative,
                                                                      double* out);
/** @brief Smallest allocation multiple reaching @p target_power for the two-proportion test.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, DOMAIN_ERROR or OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_two_proportion_sample_size(
    double null_first, double null_second, double alternative_first, double alternative_second, double target_power,
    size_t allocation_first, size_t allocation_second, double alpha, datamunge_stats_Alternative alternative,
    size_t* first, size_t* second);
/** @brief Schoenfeld's required event count for a log-rank / Cox comparison.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, DOMAIN_ERROR or OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_stats_schoenfeld_event_count(double hazard_ratio,
                                                                        double allocation_fraction,
                                                                        double target_power, double alpha,
                                                                        datamunge_stats_Alternative alternative,
                                                                        size_t* out);
/** @brief Design effect 1 + rho * sum m(m - 1) / sum m of cluster sizes.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_design_effect(const size_t* cluster_sizes, size_t count,
                                                                       double rho,
                                                                       datamunge_stats_ClusterDesignEffect* out);
/** @brief Normal-reference power for a standardized mean difference between cluster-randomized arms.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_randomized_mean_power(
    const size_t* first, size_t first_count, const size_t* second, size_t second_count, double rho,
    double standardized_effect, double alpha, datamunge_stats_Alternative alternative,
    datamunge_stats_ClusterRandomizedPower* out);
/** @brief Two-proportion power between cluster-randomized arms at their effective sizes.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_randomized_proportion_power(
    const size_t* first, size_t first_count, const size_t* second, size_t second_count, double rho,
    double null_first, double null_second, double alternative_first, double alternative_second, double alpha,
    datamunge_stats_Alternative alternative, datamunge_stats_ClusterRandomizedPower* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POWER_H */
