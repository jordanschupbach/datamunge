/** @file cluster_covariance.h
 *  @brief Multiway cluster-robust (sandwich) covariance by inclusion-exclusion over coefficient-space
 *         scores (Cameron, Gelbach & Miller 2011).
 *
 *  Backs the private C++ helper src/datamunge/stats/cluster_covariance.hpp
 *  (detail::cluster_covariance_from_scores, used by LM::cluster_robust_covariance and the panel
 *  fixed-effects models); the result mirrors stats::ClusterCovarianceResult of lm.hpp.
 *
 *  Reference: A. C. Cameron, J. B. Gelbach, D. L. Miller (2011), Robust inference with multiway
 *  clustering, Journal of Business & Economic Statistics 29(2), 238-249.
 */
#ifndef DATAMUNGE_STATS_CLUSTER_COVARIANCE_H
#define DATAMUNGE_STATS_CLUSTER_COVARIANCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One observed joint cluster of a component (C++ `ClusterCovarianceGroup`). */
typedef struct datamunge_stats_ClusterCovarianceGroup {
  int64_t* labels;     /**< Owned labels, one per component dimension, in dimension order. */
  size_t observations; /**< Fitted rows in this group. */
} datamunge_stats_ClusterCovarianceGroup;

/** @brief One subset of clustering dimensions (C++ `ClusterCovarianceComponent`). */
typedef struct datamunge_stats_ClusterCovarianceComponent {
  size_t* dimensions;                             /**< Owned zero-based dimension indices, ascending. */
  size_t ndimensions;                             /**< Number of dimensions (also each group's label count). */
  datamunge_stats_ClusterCovarianceGroup* groups; /**< Owned groups in lexicographic label order. */
  size_t ngroups;                                 /**< Number of groups. */
  double multiplier;                              /**< Inclusion-exclusion sign times the finite-sample factor. */
} datamunge_stats_ClusterCovarianceComponent;

/** @brief Covariance and its components (C++ `ClusterCovarianceResult`). */
typedef struct datamunge_stats_ClusterCovarianceResult {
  double* covariance;                                     /**< Owned rank x rank row-major covariance. */
  size_t rank;                                            /**< Number of coefficients. */
  datamunge_stats_ClusterCovarianceComponent* components; /**< Owned subsets in ascending bit-mask order. */
  size_t ncomponents;                                     /**< 2^d - 1 for d dimensions. */
} datamunge_stats_ClusterCovarianceResult;

/** @brief Releases everything a result owns and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_ClusterCovarianceResult_free(datamunge_stats_ClusterCovarianceResult* r);

/** @brief Accumulates the clustered sandwich covariance from scores with the bread already applied:
 *         for every nonempty subset of dimensions, the signed sum over joint clusters of the outer
 *         products of the cluster score totals (long double, symmetrized by midpoint).
 *  @param scores n x rank row-major scores.  @param n Fitted rows.  @param rank Coefficients.
 *  @param labels @p ndims arrays of n labels.  @param ndims Clustering dimensions.
 *  @param residual_df Residual degrees of freedom of the model.
 *  @param finite_sample_adjustment Nonzero multiplies each component by G/(G-1) (n-1)/residual_df.
 *  @param out Receives the result (release with datamunge_stats_ClusterCovarianceResult_free()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM cluster covariance: specify at least one
 *          clustering dimension"), DATAMUNGE_LENGTH_ERROR ("LM cluster covariance: too many subsets for
 *          the index range"), DATAMUNGE_DOMAIN_ERROR ("LM cluster covariance: adjusted components need at
 *          least two groups"), DATAMUNGE_OVERFLOW ("LM covariance: entry exceeds finite double range") or
 *          DATAMUNGE_NO_MEMORY. (Label lengths are the caller's: the C++ wrapper checks them.) */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_covariance_from_scores(
    const long double* scores, size_t n, size_t rank, const int64_t* const* labels, size_t ndims,
    size_t residual_df, int finite_sample_adjustment, datamunge_stats_ClusterCovarianceResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CLUSTER_COVARIANCE_H */
