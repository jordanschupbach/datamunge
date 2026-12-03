/** @file embedding_projector.h
 *  @brief Embedding projector: nearest neighbours in the original space, neighbour-group
 *         agreement, a two-component PCA view and the projector figure.
 *
 *  Points are borrowed rows (`datamunge_cvec_f64`, one per point, equal sizes). Neighbour lists
 *  are ordered by distance, ties by point index.
 *
 *  C++: datamunge/stats/embedding_projector.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_EMBEDDING_PROJECTOR_H
#define DATAMUNGE_STATS_EMBEDDING_PROJECTOR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Neighbour distance (same order as EmbeddingMetric). */
typedef enum datamunge_stats_EmbeddingMetric {
  DATAMUNGE_STATS_EMBEDDING_COSINE = 0,   /**< 1 - cosine similarity (2 for a zero vector). */
  DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN = 1 /**< Euclidean distance. */
} datamunge_stats_EmbeddingMetric;

/** @brief The @p k nearest other points of point @p i.
 *  @param points The points (n rows).
 *  @param n Number of points.
 *  @param i Query point.
 *  @param k Neighbours wanted (< n).
 *  @param metric Distance.
 *  @param out Receives @p k point indices, nearest first.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no points, unequal or empty dimensions, nonfinite
 *          values or i, k out of range; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_embedding_neighbours(const datamunge_cvec_f64* points, size_t n,
                                                                     size_t i, size_t k,
                                                                     datamunge_stats_EmbeddingMetric metric,
                                                                     size_t* out);

/** @brief Share of the k nearest neighbours (over all points) that share the point's group.
 *  @param groups One group per point.
 *  @param ngroups Number of groups (must be n).
 *  @param out Receives the share (NaN when there are no points).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a group count mismatch, k = 0 or the
 *          datamunge_stats_embedding_neighbours() errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_neighbour_agreement(const datamunge_cvec_f64* points, size_t n,
                                                                    const datamunge_text* groups, size_t ngroups,
                                                                    size_t k, datamunge_stats_EmbeddingMetric metric,
                                                                    double* out);

/** @brief Scores on the first two principal components (power iteration with deflation; the
 *         largest-magnitude axis entry is made positive).
 *  @param x Receives n scores on component 1.
 *  @param y Receives n scores on component 2.
 *  @param explained Receives the share of the covariance trace on the two components.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid points, fewer than two points or dimension
 *          below two; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pca_projection(const datamunge_cvec_f64* points, size_t n, double* x,
                                                               double* y, double* explained);

/** @brief Figure settings (EmbeddingProjectorOptions); arrays are borrowed. */
typedef struct datamunge_stats_EmbeddingProjectorOptions {
  const datamunge_text* groups;           /**< Colour groups, one per point (NULL/0: one colour). */
  size_t ngroups;                         /**< Number of groups. */
  const datamunge_text* names;            /**< Point names (NULL/0: none). */
  size_t nnames;                          /**< Number of names. */
  const size_t* queries;                  /**< Points linked to their k nearest neighbours. */
  size_t nqueries;                        /**< Number of queries. */
  size_t k;                               /**< Neighbours per query and for the agreement check. */
  datamunge_stats_EmbeddingMetric metric; /**< Neighbour distance in the original space. */
  const double* x;                        /**< Precomputed 2-D x coordinates (0 of both: PCA). */
  size_t nx;                              /**< Number of x coordinates. */
  const double* y;                        /**< Precomputed 2-D y coordinates. */
  size_t ny;                              /**< Number of y coordinates. */
  datamunge_text method;                  /**< Name of the given view. */
  datamunge_text title;                   /**< Plot title. */
} datamunge_stats_EmbeddingProjectorOptions;

/** @brief Draws the projector (plot_embedding_projector) into @p p.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid points or settings; plot errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_embedding_projector(
    datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* points, size_t n,
    const datamunge_stats_EmbeddingProjectorOptions* options);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EMBEDDING_PROJECTOR_H */
