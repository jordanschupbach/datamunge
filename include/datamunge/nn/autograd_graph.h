/** @file autograd_graph.h
 *  @brief Native planning for an eager reverse-mode graph. */
#ifndef DATAMUNGE_NN_AUTOGRAD_GRAPH_H
#define DATAMUNGE_NN_AUTOGRAD_GRAPH_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Metadata queried once per discovered node. */
typedef struct datamunge_nn_BackwardInfo {
  uint64_t sequence; /**< Recording order, compared to the checkpoint boundary. */
  size_t edges;     /**< Number of outgoing edges in iteration order. */
  size_t slots;     /**< Number of incoming gradient slots. */
} datamunge_nn_BackwardInfo;

/** @brief One requested gradient in input order, with duplicates allowed. */
typedef struct datamunge_nn_BackwardCapture {
  void* node;     /**< Receiving node, or null for an undefined input edge. */
  uint32_t slot; /**< Incoming slot at that node. */
} datamunge_nn_BackwardCapture;

/** @brief Borrowed graph reader. Node identities and edges must remain valid for the plan. */
typedef struct datamunge_nn_BackwardReader {
  void* userdata; /**< Passed to each callback. */
  void* (*root)(void* userdata, size_t index); /**< Root identity, or NULL. */
  datamunge_nn_BackwardCapture (*capture)(void* userdata, size_t index); /**< Requested gradient. */
  datamunge_nn_BackwardInfo (*describe)(void* userdata, const void* node); /**< Node metadata. */
  void* (*edge)(void* userdata, const void* node, size_t index); /**< Upstream identity, or NULL. */
  datamunge_status (*pin)(void* userdata, const void* node); /**< Optional lifetime hook called immediately after
                                                               reading a new root or edge, before describing it. */
} datamunge_nn_BackwardReader;

/** @brief Invocation-local record for one reachable node. */
typedef struct datamunge_nn_BackwardNode {
  void* node;       /**< Borrowed node identity. */
  size_t offset;    /**< First gradient slot in the invocation's flat buffer when needed. */
  size_t edges;     /**< Number of traversable edges, zero at a checkpoint boundary. */
  bool needed;     /**< Selected for gradient propagation. */
  bool captured;   /**< Explicit gradient capture target. */
  bool upstream;   /**< A traversable edge leads to a needed upstream node. */
  bool received;   /**< Reserved for the executor to mark incoming gradients. */
  bool finished;   /**< Internal traversal state. */
  bool boundary;   /**< Node predates the checkpoint recomputation. */
  size_t slots;    /**< Number of incoming gradient slots. */
} datamunge_nn_BackwardNode;

/** @brief A reachable capture mapped from its node slot to the caller's input index. */
typedef struct datamunge_nn_BackwardCaptureSlot {
  size_t node;     /**< Index in the plan's node array. */
  size_t position; /**< Position in the original capture sequence. */
  uint32_t slot;  /**< Incoming gradient slot at the node. */
} datamunge_nn_BackwardCaptureSlot;

/** @brief Owned plan arrays. Initialize to zero and release with datamunge_nn_backward_plan_free(). */
typedef struct datamunge_nn_BackwardPlan {
  datamunge_nn_BackwardNode* nodes; /**< Reachable nodes in first discovery order. */
  size_t count;                   /**< Number of nodes and postorder entries. */
  size_t* postorder;               /**< Node indices, with upstream nodes preceding consumers. */
  size_t slots;                   /**< Total slots across needed nodes. */
  datamunge_nn_BackwardCaptureSlot* captures; /**< Reachable captures grouped by node index. */
  size_t capture_count;            /**< Number of reachable captures. */
  size_t* buckets;                 /**< Internal node index. */
  size_t bucket_count;            /**< Capacity of the internal node index. */
  bool capture_only;              /**< Whether leaf accumulators are skipped. */
} datamunge_nn_BackwardPlan;

/** @brief Plan an ordered reverse graph traversal without invoking gradient computation.
 *  @param reader Borrowed reader of an acyclic graph.
 *  @param root_count Number of roots.
 *  @param capture_count Number of capture targets, including possible duplicates.
 *  @param capture_only Select only nodes leading to a capture target when true.
 *  @param stop_before When nonzero, nodes with earlier sequence numbers have no traversable edges.
 *  @param out Empty output plan, populated on success.
 *  @return DATAMUNGE_OK or an argument, cycle, extent or allocation error.
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_backward_plan_build(
    datamunge_nn_BackwardReader reader, size_t root_count, size_t capture_count,
    bool capture_only, uint64_t stop_before, datamunge_nn_BackwardPlan* out);

/** @brief Find a node by identity. Returns SIZE_MAX if the node is null or unreachable. */
DATAMUNGE_C_API size_t datamunge_nn_backward_plan_find(
    const datamunge_nn_BackwardPlan* plan, const void* node);

/** @brief Release plan arrays and reset the plan. A null pointer is ignored. */
DATAMUNGE_C_API void datamunge_nn_backward_plan_free(datamunge_nn_BackwardPlan* plan);

/** @brief Operations over caller-owned gradient buffers for one reverse pass.
 *
 * The executor orders these callbacks. They provide typed gradient storage,
 * numerical accumulation, saved values and the implementation of each rule.
 * An error from a callback stops the pass immediately.
 */
typedef struct datamunge_nn_BackwardExecutor {
  void* userdata; /**< Passed to each callback. */
  datamunge_nn_BackwardCapture (*root)(void* user, size_t i); /**< Destination of seed i. */
  datamunge_status (*seed)(void* user, size_t i, size_t destination); /**< Add seed i to a flat slot. */
  datamunge_status (*receive)(void* user, const void* node, size_t first, size_t count);
      /**< Move slots into the current inputs. */
  datamunge_status (*capture)(void* user, size_t position, uint32_t slot); /**< Save a current input. */
  bool (*leaf)(void* user, const void* node); /**< Whether capture mode must skip this accumulator. */
  datamunge_status (*apply)(void* user, void* node, size_t* count, bool* ran); /**< Compute contributions, if any. */
  datamunge_status (*release)(void* user, void* node); /**< Discard the node's saved values. */
  size_t (*edge_count)(void* user, const void* node); /**< Current number of outgoing edges. */
  datamunge_nn_BackwardCapture (*edge)(void* user, const void* node, size_t i); /**< Destination of contribution i. */
  const char* (*name)(void* user, const void* node); /**< NUL-terminated name for arity errors. */
  datamunge_status (*send)(void* user, const void* node, size_t i, size_t destination, bool* received);
      /**< Validate and add a contribution, marking received only if defined. */
  void (*discard)(void* user); /**< Release the current returned contributions after routing. */
} datamunge_nn_BackwardExecutor;

/** @brief Reset readiness and add root gradients in caller order.
 *  @param plan Initialized plan for this invocation.
 *  @param roots Number of seeds provided by executor.
 *  @param executor Reader and writer of the caller-owned gradient buffers.
 *  @return DATAMUNGE_OK or a graph slot or callback error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_backward_seed(
    datamunge_nn_BackwardPlan* plan, size_t roots, const datamunge_nn_BackwardExecutor* executor);

/** @brief Route gradients in reverse postorder, from consumers to upstream nodes.
 *  @param plan Initialized, seeded plan for this invocation.
 *  @param retain_graph Whether to keep saved values after use.
 *  @param executor Operations over caller-owned gradient buffers and nodes.
 *  @return DATAMUNGE_OK or a graph slot, gradient arity or callback error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_backward_execute(
    datamunge_nn_BackwardPlan* plan, bool retain_graph, const datamunge_nn_BackwardExecutor* executor);

DATAMUNGE_C_END
#endif
