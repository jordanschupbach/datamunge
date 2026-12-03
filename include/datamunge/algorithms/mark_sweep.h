/** @file mark_sweep.h
 *  @brief Mark-sweep classification of a unit-slot object graph: one canonical marking pass
 *         (object_liveness.h) followed by an in-order sweep into survivors and reclaimed ids.
 *
 *  This is a graph/heap model: nothing is freed. Survivors and reclaimed ids are both in
 *  increasing slot order.
 *
 *  C++: datamunge/algorithms/mark_sweep.hpp (mark_sweep, mark_sweep_analyze, mark_sweep_trace,
 *  mark_sweep_demo_graph) wraps this API.
 *
 *  Reference: McCarthy (1960), Recursive functions of symbolic expressions and their computation
 *  by machine, Part I, Communications of the ACM 3(4), doi:10.1145/367177.367199.
 */
#ifndef DATAMUNGE_ALGORITHMS_MARK_SWEEP_H
#define DATAMUNGE_ALGORITHMS_MARK_SWEEP_H

#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Marking plus sweep counts. */
typedef struct datamunge_algorithms_MarkSweepWork {
  datamunge_algorithms_ObjectLivenessWork marking; /**< Validation and marking work. */
  size_t scanned;   /**< Sweep slots examined (num_objects). */
  size_t live;      /**< Survivors appended. */
  size_t reclaimed; /**< Unreachable ids appended. */
} datamunge_algorithms_MarkSweepWork;

/** @brief Marks and survivor/reclaimed partition. Release with datamunge_algorithms_MarkSweepAnalysis_free(). */
typedef struct datamunge_algorithms_MarkSweepAnalysis {
  char* marked;       /**< Root-reachable mark per object. */
  size_t marked_size; /**< num_objects. */
  int* live;          /**< Surviving ids, ascending. */
  size_t live_count;  /**< Number of survivors. */
  int* freed;         /**< Unreachable ids, ascending. */
  size_t freed_count; /**< Number of unreachable ids. */
  datamunge_algorithms_MarkSweepWork work; /**< Counts. */
} datamunge_algorithms_MarkSweepAnalysis;

/** @brief One sweep classification. */
typedef struct datamunge_algorithms_MarkSweepStep {
  int object;          /**< Visited id. */
  bool live;           /**< Its final mark. */
  size_t live_before;  /**< Survivors before. */
  size_t freed_before; /**< Reclaimed before. */
  size_t live_after;   /**< Survivors after. */
  size_t freed_after;  /**< Reclaimed after. */
} datamunge_algorithms_MarkSweepStep;

/** @brief Marking history, sweep steps and analysis (the graph stays borrowed).
 *  Release with datamunge_algorithms_MarkSweepTrace_free(). */
typedef struct datamunge_algorithms_MarkSweepTrace {
  datamunge_algorithms_ObjectLivenessTrace marking; /**< Marking history. */
  datamunge_algorithms_MarkSweepStep* sweep;        /**< One step per object. */
  size_t sweep_count;                               /**< Number of steps. */
  datamunge_algorithms_MarkSweepAnalysis analysis;  /**< Partition and work. */
  size_t captured_entries;                          /**< Marking entries plus one per sweep step. */
} datamunge_algorithms_MarkSweepTrace;

/** @brief Releases an analysis and zeroes it (NULL is ignored). @param a The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MarkSweepAnalysis_free(datamunge_algorithms_MarkSweepAnalysis* a);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MarkSweepTrace_free(datamunge_algorithms_MarkSweepTrace* t);

/** @brief Marks and sweeps.
 *  @param graph The graph (validated by the marking pass).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_algorithms_object_liveness_analyze() status, or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mark_sweep_analyze(const datamunge_algorithms_ObjectGraph* graph,
                                                                         datamunge_algorithms_MarkSweepAnalysis* out);

/** @brief Marks and sweeps, recording the marking events and every sweep step.
 *  @param graph The graph.
 *  @param max_entries Cap on captured_entries (C++ default 1000000); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); a datamunge_algorithms_object_liveness_trace() status; or
 *          DATAMUNGE_LENGTH_ERROR ("Mark sweep: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mark_sweep_trace(const datamunge_algorithms_ObjectGraph* graph,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_MarkSweepTrace* out);

/** @brief The demo heap: eight objects, root 0, chain 0 -> 1 -> 2, cycle 3 <-> 4 and 6 -> 7,
 *         with no size metadata.
 *  @param out Receives a view of static storage (never freed). */
DATAMUNGE_C_API void datamunge_algorithms_mark_sweep_demo_graph(datamunge_algorithms_ObjectGraph* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MARK_SWEEP_H */
