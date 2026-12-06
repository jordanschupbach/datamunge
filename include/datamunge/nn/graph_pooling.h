/** @file graph_pooling.h
 *  @brief Coarsen dense graphs with a soft or hard assignment. */
#ifndef DATAMUNGE_NN_GRAPH_POOLING_H
#define DATAMUNGE_NN_GRAPH_POOLING_H

#include <datamunge/nn/ops.h>

DATAMUNGE_C_BEGIN

/** @brief Tensor primitives specific to hard assignment. */
typedef struct datamunge_nn_GraphPoolBackend {
  datamunge_nn_FormulaBackend tensor; /**< Shared input slots and generic Tensor primitives. */
  /** @brief Write the first keep positions by stable descending score into dest. */
  datamunge_status (*top_indices)(void* user, size_t dest, size_t scores, int64_t keep);
  /** @brief Write one-hot rows to dest with the given depth and floating dtype. */
  datamunge_status (*one_hot)(void* user, size_t dest, size_t indices, int64_t depth, int dtype);
} datamunge_nn_GraphPoolBackend;

/** @brief Compute assignment times features and assignment times adjacency times its transpose.
 *  @param backend With features, adjacency, and assignment in successive input slots.
 *                 Receives pooled features in RESULT and pooled adjacency in TEMP.
 *  @return DATAMUNGE_OK, a validation error, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // Given compatible matrices in the configured backend:
 *  datamunge_nn_coarsen_graph(&backend);
 *  @endcode
 *  @par References
 *  - Ying et al. (2018), Hierarchical Graph Representation Learning with Differentiable Pooling.
 *    https://arxiv.org/abs/1806.08804
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_coarsen_graph(const datamunge_nn_FormulaBackend* backend);

/** @brief Gate features by tanh scores and keep the highest-scoring nodes.
 *  Equal scores keep node order.
 *  @param backend With features, adjacency, and scores in successive input slots.
 *                 Receives pooled features in RESULT, pooled adjacency in TEMP,
 *                 and the hard assignment in AUX.
 *  @param keep Number of nodes to retain per batch.
 *  @return DATAMUNGE_OK, a validation error, or the first backend failure.
 *  @par Example
 *  @code{.c}
 *  // Given one or more nodes per graph in the configured backend:
 *  datamunge_nn_graph_topk_pool(&backend, 1);
 *  @endcode
 *  @par References
 *  - Gao and Ji (2019), Graph U-Nets. https://arxiv.org/abs/1905.05178
 *  - Lee, Lee, and Kang (2019), Self-Attention Graph Pooling. https://arxiv.org/abs/1904.08082
 */
DATAMUNGE_C_API datamunge_status
datamunge_nn_graph_topk_pool(const datamunge_nn_GraphPoolBackend* backend, int64_t keep);

DATAMUNGE_C_END
#endif
