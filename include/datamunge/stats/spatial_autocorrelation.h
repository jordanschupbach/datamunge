/** @file spatial_autocorrelation.h
 *  @brief Spatial weights, global Moran's I and Geary's C tests, and local Moran (LISA) and
 *         Getis-Ord statistics with normal and permutation inference.
 *
 *  Weight matrices are dense n x n views; outputs are allocated with datamunge_alloc() and
 *  released with datamunge_free(). Permutations draw uniform01() from SplitMix64(seed).
 *
 *  C++: datamunge/stats/spatial_autocorrelation.hpp wraps this API.
 *
 *  References: Cliff and Ord (1981), Spatial Processes; Anselin (1995), Local indicators of
 *  spatial association - LISA; Getis and Ord (1992); Ord and Getis (1995).
 */
#ifndef DATAMUNGE_STATS_SPATIAL_AUTOCORRELATION_H
#define DATAMUNGE_STATS_SPATIAL_AUTOCORRELATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Direction of the alternative hypothesis. */
typedef enum datamunge_stats_SpatialAlternative {
  DATAMUNGE_STATS_SPATIAL_POSITIVE = 0, /**< Positive autocorrelation (spdep "greater"). */
  DATAMUNGE_STATS_SPATIAL_NEGATIVE = 1, /**< Negative autocorrelation (spdep "less"). */
  DATAMUNGE_STATS_SPATIAL_TWO_SIDED = 2 /**< Either direction. */
} datamunge_stats_SpatialAlternative;

/** @brief Options of the global tests (C++ defaults: randomisation, positive, 0 permutations, seed 1). */
typedef struct datamunge_stats_SpatialAutocorrelationOptions {
  bool randomisation;                             /**< Variance under randomisation (true) or normality. */
  datamunge_stats_SpatialAlternative alternative; /**< Alternative hypothesis. */
  size_t permutations;                            /**< Monte Carlo permutations (0 skips). */
  uint64_t seed;                                  /**< Seed of the permutations. */
} datamunge_stats_SpatialAutocorrelationOptions;

/** @brief Result of a global spatial autocorrelation test. */
typedef struct datamunge_stats_SpatialAutocorrelationTest {
  double statistic;           /**< I or C. */
  double expectation;         /**< Null expectation: -1/(n-1) for I, 1 for C. */
  double variance;            /**< Null variance under the chosen assumption. */
  double z;                   /**< Standard deviate, positive for positive autocorrelation. */
  double p_value;             /**< Normal-approximation p-value. */
  double permutation_p_value; /**< (1 + #{as or more extreme}) / (1 + permutations); NaN without permutations. */
  double permutation_mean;    /**< Mean of the permuted statistics (NaN without permutations). */
  double permutation_sd;      /**< SD of the permuted statistics (NaN without permutations). */
} datamunge_stats_SpatialAutocorrelationTest;

/** @brief Moran-scatterplot quadrant of a location. */
typedef enum datamunge_stats_LisaQuadrant {
  DATAMUNGE_STATS_LISA_HIGH_HIGH = 0, /**< Above the mean, neighbours above. */
  DATAMUNGE_STATS_LISA_LOW_LOW = 1,   /**< Below the mean, neighbours below. */
  DATAMUNGE_STATS_LISA_HIGH_LOW = 2,  /**< Above the mean, neighbours below. */
  DATAMUNGE_STATS_LISA_LOW_HIGH = 3   /**< Below the mean, neighbours above. */
} datamunge_stats_LisaQuadrant;

/** @brief Options of the local statistics (C++ defaults: conditional, two-sided, 0 permutations, seed 1). */
typedef struct datamunge_stats_LocalStatisticOptions {
  bool conditional;                               /**< Local Moran moments under conditional randomisation. */
  datamunge_stats_SpatialAlternative alternative; /**< Alternative for the p-values. */
  size_t permutations;                            /**< Conditional permutations per location (0 skips). */
  uint64_t seed;                                  /**< Seed of the permutations. */
} datamunge_stats_LocalStatisticOptions;

/** @brief A location-specific statistic with analytic and permutation inference. */
typedef struct datamunge_stats_LocalStatistic {
  double statistic;                      /**< I_i or G_i. */
  double expectation;                    /**< Null expectation. */
  double variance;                       /**< Null variance. */
  double z;                              /**< (statistic - expectation) / sqrt(variance). */
  double p_value;                        /**< Normal-approximation p-value. */
  double permutation_p_value;            /**< Conditional-permutation p-value (NaN without permutations). */
  double permutation_mean;               /**< Mean of the permuted statistic (NaN without permutations). */
  double permutation_sd;                 /**< SD of the permuted statistic (NaN without permutations). */
  datamunge_stats_LisaQuadrant quadrant; /**< Moran-scatterplot quadrant. */
} datamunge_stats_LocalStatistic;

/** @brief Binary k-nearest-neighbour weights (ties by lower index).
 *  @param coordinates Nonempty finite n x d coordinates.  @param k In [1, n).
 *  @param out Receives the n x n row-major weights.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("knn_weights: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_knn_weights(datamunge_cmat_f64 coordinates, size_t k, double** out);

/** @brief Binary distance-band weights: 1 when lower < d_ij <= upper (i != j).
 *  @param out Receives the n x n row-major weights.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("distance_band_weights: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_distance_band_weights(datamunge_cmat_f64 coordinates, double lower,
                                                                       double upper, double** out);

/** @brief Divides each row by its sum; rows summing to zero stay zero.
 *  @param out Receives the rows x cols row-major weights.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("row_standardize: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_row_standardize(datamunge_cmat_f64 weights, double** out);

/** @brief Global Moran's I test.
 *  @param values At least four finite, non-constant values.  @param n Number of values.
 *  @param weights Finite n x n weights with a zero diagonal and nonzero sum.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("spatial autocorrelation: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_morans_i(const double* values, size_t n, datamunge_cmat_f64 weights,
                                                          const datamunge_stats_SpatialAutocorrelationOptions* options,
                                                          datamunge_stats_SpatialAutocorrelationTest* out);

/** @brief Global Geary's C test (arguments and errors as datamunge_stats_morans_i()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gearys_c(const double* values, size_t n, datamunge_cmat_f64 weights,
                                                          const datamunge_stats_SpatialAutocorrelationOptions* options,
                                                          datamunge_stats_SpatialAutocorrelationTest* out);

/** @brief Local Moran statistics (LISA).
 *  @param out Receives @p n statistics (datamunge_alloc).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("local statistic: ..." or "spatial
 *          autocorrelation: values are constant") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_local_morans_i(const double* values, size_t n,
                                                                datamunge_cmat_f64 weights,
                                                                const datamunge_stats_LocalStatisticOptions* options,
                                                                datamunge_stats_LocalStatistic** out);

/** @brief Getis-Ord local G_i, or G_i* when @p star (the diagonal weights are then used).
 *  @param out Receives @p n statistics (datamunge_alloc).
 *  @return As datamunge_stats_local_morans_i(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_local_getis_ord(const double* values, size_t n,
                                                                 datamunge_cmat_f64 weights, bool star,
                                                                 const datamunge_stats_LocalStatisticOptions* options,
                                                                 datamunge_stats_LocalStatistic** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPATIAL_AUTOCORRELATION_H */
