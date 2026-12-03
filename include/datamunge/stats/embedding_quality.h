/** @file embedding_quality.h
 *  @brief Rank-based embedding quality: trustworthiness, continuity, the co-ranking matrix and
 *         neighbourhood curves (Venna and Kaski 2001; Lee and Verleysen 2009).
 *
 *  Distances are Euclidean on the rows; distance ties are broken by row order (stable ordering).
 *
 *  C++: datamunge/stats/embedding_quality.hpp wraps this API (DataFrame column extraction stays C++).
 */
#ifndef DATAMUNGE_STATS_EMBEDDING_QUALITY_H
#define DATAMUNGE_STATS_EMBEDDING_QUALITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Trustworthiness T(k): penalises embedding neighbours that are far in the data.
 *  @param data n x p original points.
 *  @param embedding n x q embedded points.
 *  @param k Neighbourhood size, 1 <= k < n/2.
 *  @param out Receives T(k) in [0, 1].
 *  @return DATAMUNGE_INVALID_ARGUMENT for differing row counts or a bad k, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_trustworthiness(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding,
                                                                 size_t k, double* out);

/** @brief Continuity C(k): trustworthiness with the roles of data and embedding swapped.
 *  @param data n x p original points.
 *  @param embedding n x q embedded points.
 *  @param k Neighbourhood size, 1 <= k < n/2.
 *  @param out Receives C(k).
 *  @return As datamunge_stats_trustworthiness(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_continuity(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding,
                                                            size_t k, double* out);

/** @brief Co-ranking matrix: entry (a, b) counts pairs with data rank a+1 and embedding rank b+1.
 *  @param data n x p points.
 *  @param embedding n x q points.
 *  @param out Receives (n-1) x (n-1) row-major counts.
 *  @return DATAMUNGE_INVALID_ARGUMENT for differing row counts or n < 2, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_co_ranking_matrix(datamunge_cmat_f64 data,
                                                                   datamunge_cmat_f64 embedding, double* out);

/** @brief T(k), C(k) and Q_NX(k) for k = 1..max_k from one co-ranking matrix.
 *  @param data n x p points.
 *  @param embedding n x q points.
 *  @param max_k Largest k, 1 <= max_k < n/2.
 *  @param trustworthiness Receives max_k values.
 *  @param continuity Receives max_k values.
 *  @param q_nx Receives max_k values.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a bad max_k or differing row counts, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_neighbourhood_quality(datamunge_cmat_f64 data,
                                                                       datamunge_cmat_f64 embedding, size_t max_k,
                                                                       double* trustworthiness, double* continuity,
                                                                       double* q_nx);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EMBEDDING_QUALITY_H */
