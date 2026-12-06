/** @file knn_common.h
 *  @brief Neighbour search shared by the k-NN classifier and regressor: per-feature scaling,
 *         exact leave-one-out rescaling and the sorted distance list.
 *
 *  C++: datamunge/stats/detail/knn_common.hpp (DistanceMetric, detail::knn_*) wraps this API inline.
 */
#ifndef DATAMUNGE_STATS_DETAIL_KNN_COMMON_H
#define DATAMUNGE_STATS_DETAIL_KNN_COMMON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distance used to rank neighbours (C++ DistanceMetric). */
typedef enum datamunge_stats_DistanceMetric {
  DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN = 0, /**< Euclidean norm of the differences. */
  DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN = 1  /**< Sum of absolute differences. */
} datamunge_stats_DistanceMetric;

/** @brief Column means, population standard deviations (1 when constant) and centred sums of
 *         squares of @p X; with @p standardize false (or no rows) they are 0, 1 and 0.
 *  @param X Training predictors (n x p).  @param standardize Whether to standardise.
 *  @param mean Receives p means.  @param scale Receives p scales.  @param ss Receives p sums of squares. */
DATAMUNGE_C_API void datamunge_stats_detail_knn_scaling(datamunge_cmat_f64 X, int standardize, double* mean,
                                                        double* scale, double* ss);

/** @brief Multipliers 1 / scale[j] for @p p predictors. */
DATAMUNGE_C_API void datamunge_stats_detail_knn_multipliers(const double* scale, size_t p, double* out);

/** @brief Multipliers 1 / s_{-i,j} of the standardisation a fit without row @p i would use
 *         (all 1 when @p standardize is false).
 *  @param mean Column means.  @param scale Column scales.  @param ss Centred sums of squares.
 *  @param X Training predictors.  @param i Row left out.  @param standardize Whether to standardise.
 *  @param out Receives X.cols multipliers. */
DATAMUNGE_C_API void datamunge_stats_detail_knn_loo_multipliers(const double* mean, const double* scale,
                                                                const double* ss, datamunge_cmat_f64 X, size_t i,
                                                                int standardize, double* out);

/** @brief The @p kk nearest rows of @p X to @p query, sorted by (distance, row).
 *
 *  Each difference is taken on the raw values and then multiplied. Rows are ranked with a
 *  merge sort (the ordering is unique unless a distance is NaN).
 *  @param X Training predictors.  @param query X.cols raw query values.  @param metric Distance.
 *  @param kk Neighbours wanted (at most the candidates).  @param mult X.cols multipliers.
 *  @param exclude A row to skip, or SIZE_MAX.  @param distance Receives up to X.rows distances.
 *  @param index Receives the matching rows.  @param count Receives the number returned.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_knn_nearest(datamunge_cmat_f64 X, const double* query,
                                                                    datamunge_stats_DistanceMetric metric, size_t kk,
                                                                    const double* mult, size_t exclude,
                                                                    double* distance, size_t* index, size_t* count);

/** @brief Vote weight 1 / (d + 1e-12) when @p weighted, else 1. */
DATAMUNGE_C_API double datamunge_stats_detail_knn_weight(double d, int weighted);

/** @brief Caller-owned views for the neighbours of one query row. */
typedef struct datamunge_stats_KNNNeighborOutput {
  datamunge_vec_sz index;     /**< Training-row positions, nearest first. */
  datamunge_vec_f64 distance; /**< Matching distances in fitted units. */
} datamunge_stats_KNNNeighborOutput;

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_KNN_COMMON_H */
