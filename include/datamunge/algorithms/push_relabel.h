/** @file push_relabel.h
 *  @brief FIFO push-relabel (preflow) maximum flow with operation counts, final heights and
 *         excesses, and an optional history of every push and relabel.
 *
 *  Each input edge gets an independent residual pair (forward arc with the capacity, reverse
 *  arc with zero), so parallel and antiparallel edges keep their identities. The source is
 *  labelled n and saturated; active vertices are discharged in FIFO order with current-arc
 *  scanning; the final residual BFS from the source gives the minimum cut.
 *
 *  C++: datamunge/algorithms/push_relabel.hpp (push_relabel_max_flow, push_relabel_run,
 *  push_relabel_trace) wraps this API.
 *
 *  Reference: Goldberg and Tarjan (1988), A new approach to the maximum-flow problem, J. ACM
 *  35(4), 921-940, doi:10.1145/48014.61051.
 */
#ifndef DATAMUNGE_ALGORITHMS_PUSH_RELABEL_H
#define DATAMUNGE_ALGORITHMS_PUSH_RELABEL_H

#include <datamunge/algorithms/edmonds_karp.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Limits (zero disables a limit). */
typedef struct datamunge_algorithms_PushRelabelOptions {
  size_t max_operations;    /**< Arc inspections, pushes, relabels and queue pops (default 10000000). */
  size_t max_trace_entries; /**< Network records, initial heights/excesses and events (default 1000000). */
} datamunge_algorithms_PushRelabelOptions;

/** @brief Event kind (values match PreflowEventKind). */
typedef enum datamunge_algorithms_PreflowEventKind {
  DATAMUNGE_ALGORITHMS_PREFLOW_PUSH = 0,   /**< Residual/excess push. */
  DATAMUNGE_ALGORITHMS_PREFLOW_RELABEL = 1 /**< Height increase. */
} datamunge_algorithms_PreflowEventKind;

/** @brief One push or relabel. */
typedef struct datamunge_algorithms_PreflowEvent {
  datamunge_algorithms_PreflowEventKind kind; /**< Kind. */
  bool preflow;              /**< Initial source saturation. */
  size_t from;               /**< Pushing or relabelled vertex. */
  size_t to;                 /**< Push target, or from for a relabel. */
  size_t input;              /**< Input edge id, SIZE_MAX for a relabel. */
  bool forward;              /**< Whether the arc has the original direction. */
  size_t height_before;      /**< from's height before. */
  size_t height_after;       /**< from's height after. */
  size_t target_height;      /**< Target height. */
  double amount;             /**< Push amount (zero for a relabel). */
  double residual_before;    /**< Arc residual before. */
  double residual_after;     /**< Arc residual after. */
  double reverse_before;     /**< Paired residual before. */
  double reverse_after;      /**< Paired residual after. */
  double from_excess_before; /**< from's excess before. */
  double from_excess_after;  /**< from's excess after. */
  double to_excess_before;   /**< Target excess before. */
  double to_excess_after;    /**< Target excess after. */
} datamunge_algorithms_PreflowEvent;

/** @brief Operation counts. */
typedef struct datamunge_algorithms_PushRelabelWork {
  size_t arc_inspections; /**< Residual arc reads. */
  size_t pushes;          /**< Positive pushes, including source saturation. */
  size_t relabels;        /**< Height updates. */
  size_t queue_pops;      /**< Discharges started. */
  size_t operations;      /**< Sum of the four counts. */
} datamunge_algorithms_PushRelabelWork;

/** @brief Result, final state and optional history.
 *  Release with datamunge_algorithms_PushRelabelTrace_free(). */
typedef struct datamunge_algorithms_PushRelabelTrace {
  datamunge_algorithms_MaxFlowResult result;  /**< Flow value, edge flows, source-side cut. */
  datamunge_algorithms_PushRelabelWork work;  /**< Counts, including the final cut traversal. */
  size_t vertex_count;                        /**< n. */
  size_t* heights;                            /**< Final heights (n values). */
  double* excess;                             /**< Final excesses (n values). */
  size_t* initial_heights;                    /**< Heights before saturation (capture only). */
  double* initial_excess;                     /**< Initial zero excesses (capture only). */
  datamunge_algorithms_PreflowEvent* events;  /**< Pushes and relabels (capture only). */
  size_t event_count;                         /**< Number of events. */
  size_t captured_entries;                    /**< Admitted history entries. */
} datamunge_algorithms_PushRelabelTrace;

/** @brief The C++ default options. */
DATAMUNGE_C_API datamunge_algorithms_PushRelabelOptions datamunge_algorithms_PushRelabelOptions_default(void);
/** @brief Releases a trace (including its result arrays) and zeroes it (NULL is ignored).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PushRelabelTrace_free(datamunge_algorithms_PushRelabelTrace* t);

/** @brief Runs FIFO push-relabel.
 *  @param n Vertex count.  @param edges Directed edges.  @param edge_count Their number.
 *  @param source Source.  @param sink Sink.  @param options Limits (NULL = defaults).
 *  @param capture Whether to record the history.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("preflow terminals", "preflow invalid
 *          edge"); DATAMUNGE_LENGTH_ERROR ("preflow residual geometry", "preflow history
 *          geometry", "preflow work cap", "preflow history cap"); DATAMUNGE_OVERFLOW ("preflow
 *          nonfinite update"); DATAMUNGE_RUNTIME_ERROR ("preflow nonrepresentable progress",
 *          "preflow relabel invariant"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_push_relabel_run(
    size_t n, const datamunge_algorithms_FlowEdge* edges, size_t edge_count, size_t source, size_t sink,
    const datamunge_algorithms_PushRelabelOptions* options, bool capture, datamunge_algorithms_PushRelabelTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PUSH_RELABEL_H */
