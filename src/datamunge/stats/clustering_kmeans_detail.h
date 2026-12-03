/** @file clustering_kmeans_detail.h
 *  @brief Private helpers for k-means on observation matrices: translation to the first row and
 *         common-scale normalization in long double, and k-means on the normalized matrix with a
 *         scale-adjusted tolerance. Not installed.
 *
 *  C++: src/datamunge/stats/clustering_kmeans_detail.hpp (clustering_detail::scale_clustering_data,
 *  clustering_detail::matrix_kmeans) wraps these.
 */
#ifndef DATAMUNGE_SRC_STATS_CLUSTERING_KMEANS_DETAIL_H
#define DATAMUNGE_SRC_STATS_CLUSTERING_KMEANS_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/kmeans.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief values(i, j) = (data(i, j) - data(0, j)) / scale with scale the largest |difference|
 *         (long double); when that overflows, scale = max |data| and values = data / scale -
 *         data(0, j) / scale. A zero scale leaves the differences unscaled.
 *  @param data Row-major n x d observations.
 *  @param n Rows.  @param d Columns.
 *  @param values Receives the row-major n x d scaled differences.
 *  @param scale Receives the multiplier that restores original distances. */
DATAMUNGE_C_API void datamunge_stats_detail_scale_clustering_data(const double* data, size_t n, size_t d,
                                                                  long double* values, long double* scale);

/** @brief K-means labels of the n x d scaled values (converted to double) with @p k clusters and
 *         tolerance / scale (capped at DBL_MAX) when scale > 0.
 *  @param values Row-major n x d values.
 *  @param n Rows.  @param d Columns.
 *  @param scale The scale of datamunge_stats_detail_scale_clustering_data().
 *  @param k Number of clusters.
 *  @param controls Other k-means settings (n_clusters is replaced by k).
 *  @param labels Receives n labels (datamunge_alloc; release with datamunge_free).
 *  @param count Receives the label count.
 *  @return The errors of datamunge_stats_kmeans_fit(), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_matrix_kmeans(const long double* values, size_t n, size_t d,
                                                                      long double scale, size_t k,
                                                                      datamunge_stats_KMeansOptions controls,
                                                                      size_t** labels, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_SRC_STATS_CLUSTERING_KMEANS_DETAIL_H */
