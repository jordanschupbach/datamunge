/** @file manifold_diagnostics.h
 *  @brief Distance scales of a point cloud (for kernel bandwidths and neighbourhood sizes) and the
 *         between/within separation of labelled embeddings.
 *
 *  C++: datamunge/stats/manifold_diagnostics.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MANIFOLD_DIAGNOSTICS_H
#define DATAMUNGE_STATS_MANIFOLD_DIAGNOSTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Squared-distance scales of the rows of a matrix. */
typedef struct datamunge_stats_ManifoldDistanceScales {
  double upper_median_squared;          /**< Upper median over unordered distinct-row pairs. */
  double mean_squared;                  /**< Mean over unordered distinct-row pairs. */
  double upper_median_neighbor_squared; /**< Upper median of each row's kth other-row squared distance. */
} datamunge_stats_ManifoldDistanceScales;

/** @brief Squared Euclidean distance scales of the rows of @p points (sums in long double).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("manifold diagnostics: empty matrix",
 *          "manifold diagnostics: nonfinite coordinate", "manifold diagnostics: neighbor must be in
 *          [1,n)"); DATAMUNGE_LENGTH_ERROR ("manifold diagnostics: pair capacity");
 *          DATAMUNGE_OVERFLOW ("manifold diagnostics: squared sum overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_manifold_distance_scales(
    datamunge_cmat_f64 points, size_t neighbor, datamunge_stats_ManifoldDistanceScales* out);

/** @brief Between- and within-label sums of squares of an embedding. */
typedef struct datamunge_stats_EmbeddingSeparation {
  double within;  /**< Sum over rows of the squared distance to the row's label centroid. */
  double between; /**< Sum over labels of size times squared centroid-to-grand-mean distance. */
  double ratio;   /**< between / within; +Inf for positive/zero, NaN for zero/zero. */
} datamunge_stats_EmbeddingSeparation;

/** @brief Separation of the rows of @p embedding grouped by @p labels (one per row; labels are
 *         compared as byte strings and summed in sorted label order).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("manifold diagnostics: empty matrix",
 *          "manifold diagnostics: nonfinite coordinate", "embedding separation: label alignment");
 *          DATAMUNGE_OVERFLOW ("manifold diagnostics: squared sum overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_embedding_separation(datamunge_cmat_f64 embedding,
                                                                     const datamunge_text* labels, size_t label_count,
                                                                     datamunge_stats_EmbeddingSeparation* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MANIFOLD_DIAGNOSTICS_H */
