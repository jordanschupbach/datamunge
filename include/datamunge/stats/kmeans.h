/** @file kmeans.h
 *  @brief K-means clustering: Lloyd iterations from k-means++ starts, best of several restarts.
 *
 *  An empty cluster is re-seeded at the point farthest from its nearest current center.
 *  Random draws come from MT19937-64(seed) through the library samplers.
 *
 *  C++: datamunge/stats/kmeans.hpp wraps this API (DataFrame access and summaries stay C++).
 *
 *  References: S. P. Lloyd (1982), Least squares quantization in PCM, IEEE Trans. Inf. Theory 28(2);
 *  D. Arthur and S. Vassilvitskii (2007), k-means++: the advantages of careful seeding, SODA.
 */
#ifndef DATAMUNGE_STATS_KMEANS_H
#define DATAMUNGE_STATS_KMEANS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit settings (see datamunge_stats_kmeans_defaults()). */
typedef struct datamunge_stats_KMeansOptions {
  size_t n_clusters;     /**< Number of clusters k (default 8). */
  size_t max_iterations; /**< Lloyd iterations per restart (default 300). */
  size_t n_init;         /**< Restarts; the lowest inertia wins (default 10). */
  double tolerance;      /**< Stop when every center moves less than this (default 1e-4). */
  uint64_t seed;         /**< Engine seed (default 42). */
} datamunge_stats_KMeansOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_KMeansResult_free()). */
typedef struct datamunge_stats_KMeansResult {
  double* centers;     /**< center_rows x center_cols row-major centers. */
  size_t center_rows;  /**< k, or 0 when n_init is 0. */
  size_t center_cols;  /**< Features, or 0 when n_init is 0. */
  size_t* labels;      /**< Cluster of each fitted row (label_count). */
  size_t label_count;  /**< Rows labelled (0 when n_init is 0). */
  double inertia;      /**< Within-cluster sum of squared distances. */
  size_t observations; /**< Complete rows used. */
  size_t iterations;   /**< Iterations of the best restart. */
} datamunge_stats_KMeansResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_KMeansOptions datamunge_stats_kmeans_defaults(void);

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_KMeansResult_free(datamunge_stats_KMeansResult* result);

/** @brief Validates the feature count and cluster count.
 *  @param features Number of feature columns.
 *  @param options Settings.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features or zero clusters. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kmeans_check(size_t features,
                                                              const datamunge_stats_KMeansOptions* options);

/** @brief Fits on the rows of @p nrows-row feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return datamunge_stats_kmeans_check() errors, DATAMUNGE_INVALID_ARGUMENT when fewer complete
 *          rows than clusters, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kmeans_fit(const double* const* values, const uint8_t* const* valid,
                                                            size_t features, size_t nrows,
                                                            const datamunge_stats_KMeansOptions* options,
                                                            datamunge_stats_KMeansResult* out);

/** @brief Nearest center (first on ties) of each row of @p x.
 *  @param centers k x d centers (k positive).
 *  @param x n x d points.
 *  @param out Receives n cluster indices.
 *  @return DATAMUNGE_INVALID_ARGUMENT for mismatched widths or no centers (when x has rows). */
DATAMUNGE_C_API datamunge_status datamunge_stats_kmeans_predict(datamunge_cmat_f64 centers, datamunge_cmat_f64 x,
                                                                size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KMEANS_H */
