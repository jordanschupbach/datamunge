/** @file ranking_losses.h
 *  @brief Query-grouped ranking weights, NDCG and differentiable objectives. */
#ifndef DATAMUNGE_NN_RANKING_LOSSES_H
#define DATAMUNGE_NN_RANKING_LOSSES_H

#include <datamunge/nn/ops.h>
#include <datamunge/nn/tensor.h>

DATAMUNGE_C_BEGIN

/** @brief Borrow a ranking matrix and its CPU storage when available. */
typedef struct datamunge_nn_RankingMatrix {
  const void*               storage; /**< Storage origin, when host is true. */
  datamunge_nn_TensorLayout layout;  /**< Typed geometry, including signed element strides. */
  bool                      host;    /**< Whether the matrix resides on the CPU. */
} datamunge_nn_RankingMatrix;

/** @brief Check matching, nonempty query-by-document layouts.
 *  @param scores Predicted-score layout.
 *  @param grades Relevance-grade layout.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const int64_t dimensions[] = {2, 5};
 *  datamunge_nn_FormulaLayout layout = {{dimensions, 2}, DATAMUNGE_NN_FLOAT32};
 *  datamunge_nn_ranking_validate(layout, layout);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_ranking_validate(datamunge_nn_FormulaLayout scores, datamunge_nn_FormulaLayout grades);

/** @brief Sort a finite query in descending order, retaining input order for ties.
 *  @param values Borrowed packed scores.
 *  @param count Number of documents.
 *  @param out Receives count indices, disjoint from values.
 *  @return DATAMUNGE_OK or the first validation or allocation error.
 *  @par Example
 *  @code{.c}
 *  const double values[] = {1, 2, 1};
 *  int64_t order[3];
 *  datamunge_nn_ranking_order(values, 3, order); // {1, 0, 2}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_ranking_order(const double* values, size_t count, int64_t* out);

/** @brief Sum discounted gains in rank order.
 *  @param gains Per-document gains.
 *  @param order In-range document indices in rank order.
 *  @param discount Per-rank discount factors.
 *  @param count Number of entries in order and discount.
 *  @return Discounted cumulative gain.
 *  @par Example
 *  @code{.c}
 *  const double gain[] = {0, 1}, discount[] = {1, .5};
 *  const size_t order[] = {1, 0};
 *  double dcg = datamunge_nn_ranking_dcg(gain, order, discount, 2); // 1.0
 *  @endcode
 */
DATAMUNGE_C_API double datamunge_nn_ranking_dcg(
    const double* gains,
    const size_t* order,
    const double* discount,
    size_t        count);

/** @brief Compute detached ranking weights and the mean full-list NDCG.
 *  Exclude all-zero queries from the diagnostic and give them zero weights.
 *  @param scores Finite CPU score matrix [queries,documents].
 *  @param grades Finite nonnegative CPU relevance matrix with finite exponential gains.
 *  @param lambda Use absolute NDCG changes for swapped ranks instead of unit preferences.
 *  @param mean_ndcg Receives mean NDCG on success.
 *  @param weights Receives owned packed double weights [queries,documents,documents] on success.
 *                 Release with datamunge_free().
 *  @return DATAMUNGE_OK or the first validation or allocation error.
 *  @par Example
 *  @code{.c}
 *  // With two compatible CPU matrices:
 *  double mean, *weights;
 *  datamunge_nn_ranking_weights(scores, grades, true, &mean, &weights);
 *  datamunge_free(weights);
 *  @endcode
 *  @par References
 *  - Burges (2010), From RankNet to LambdaRank to LambdaMART.
 *    https://www.microsoft.com/en-us/research/publication/from-ranknet-to-lambdarank-to-lambdamart-an-overview/
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_ranking_weights(
    datamunge_nn_RankingMatrix scores,
    datamunge_nn_RankingMatrix grades,
    bool                       lambda,
    double*                    mean_ndcg,
    double**                   weights);

/** @brief Average the summed logistic preference loss across queries.
 *  @param backend Formula workspace with scores and detached-on-use weights in consecutive inputs.
 *  @return DATAMUNGE_OK with the scalar in RESULT, or the first validation or callback error.
 *  @par Example
 *  @code{.c}
 *  // With scores [N,D] and weights [N,D,D] in a configured backend:
 *  datamunge_nn_pairwise_ranking_loss(&backend);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_pairwise_ranking_loss(const datamunge_nn_FormulaBackend* backend);

/** @brief Average ListNet top-one cross entropy across queries.
 *  @param backend Formula workspace with scores and relevance logits in consecutive inputs.
 *  @return DATAMUNGE_OK with the scalar in RESULT, or the first validation or callback error.
 *  @par Example
 *  @code{.c}
 *  // With score and grade logits [N,D] in a configured backend:
 *  datamunge_nn_listnet_loss(&backend);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_listnet_loss(const datamunge_nn_FormulaBackend* backend);

DATAMUNGE_C_END
#endif
