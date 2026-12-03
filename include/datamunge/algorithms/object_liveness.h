/** @file object_liveness.h
 *  @brief Checked iterative mark-on-push object marking with root/pop/reference traversal records.
 *
 *  The whole graph is validated (sizes ignored) before any indexing. Roots are examined in slot
 *  order; each newly marked object is pushed, and popped objects visit their fields in slot order
 *  (LIFO), so duplicates, sharing and cycles never add duplicate stack entries.
 *
 *  C++: datamunge/algorithms/object_liveness.hpp wraps this API (object_liveness_analyze,
 *  object_liveness_trace, reachable_from_roots).
 *
 *  Reference: McCarthy (1960), Recursive Functions of Symbolic Expressions and Their Computation by
 *  Machine, Part I.
 */
#ifndef DATAMUNGE_ALGORITHMS_OBJECT_LIVENESS_H
#define DATAMUNGE_ALGORITHMS_OBJECT_LIVENESS_H

#include <datamunge/algorithms/object_graph.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validation plus traversal work. */
typedef struct datamunge_algorithms_ObjectLivenessWork {
  datamunge_algorithms_ObjectGraphWork validation; /**< Full-graph guard visits (sizes ignored). */
  size_t initialized;   /**< Dense mark slots initialized, one per object. */
  size_t roots;         /**< Root slots examined, including duplicates. */
  size_t pops;          /**< Marked objects popped for field traversal. */
  size_t references;    /**< Live-owner field visits, including duplicate/self/cyclic edges. */
  size_t marks;         /**< Zero-to-one discoveries. */
  size_t pushes;        /**< Stack pushes, one per discovery. */
  size_t maximum_stack; /**< Largest pending stack size. */
} datamunge_algorithms_ObjectLivenessWork;

/** @brief Final marks and work. Release with datamunge_algorithms_ObjectLivenessAnalysis_free(). */
typedef struct datamunge_algorithms_ObjectLivenessAnalysis {
  char* marked;       /**< One per object: 1 iff root reachable (NULL when there are no objects). */
  size_t marked_size; /**< num_objects. */
  datamunge_algorithms_ObjectLivenessWork work; /**< Selected work. */
} datamunge_algorithms_ObjectLivenessAnalysis;

/** @brief Event category. */
typedef enum datamunge_algorithms_ObjectMarkEventKind {
  DATAMUNGE_ALGORITHMS_OBJECT_MARK_ROOT = 0,     /**< Examine a root slot. */
  DATAMUNGE_ALGORITHMS_OBJECT_MARK_POP = 1,      /**< Pop one pending live object. */
  DATAMUNGE_ALGORITHMS_OBJECT_MARK_REFERENCE = 2 /**< Examine one field of a popped object. */
} datamunge_algorithms_ObjectMarkEventKind;

/** @brief One traversal record. */
typedef struct datamunge_algorithms_ObjectMarkEvent {
  datamunge_algorithms_ObjectMarkEventKind kind; /**< Category. */
  int object;          /**< Root/field target, or the popped object. */
  int parent;          /**< Owner for Reference, -1 otherwise. */
  size_t slot;         /**< Root/field slot; SIZE_MAX for Pop. */
  bool already_marked; /**< Pre-event target mark (true for Pop). */
  bool pushed;         /**< Whether the target was newly marked and pushed. */
  size_t stack_before; /**< Pending stack size before the event. */
  size_t stack_after;  /**< Pending stack size after the event. */
} datamunge_algorithms_ObjectMarkEvent;

/** @brief Traversal records plus analysis (the graph itself stays borrowed).
 *  Release with datamunge_algorithms_ObjectLivenessTrace_free(). */
typedef struct datamunge_algorithms_ObjectLivenessTrace {
  datamunge_algorithms_ObjectMarkEvent* events;         /**< Root/pop/reference records. */
  size_t event_count;                                   /**< Number of events. */
  datamunge_algorithms_ObjectLivenessAnalysis analysis; /**< Marks and work. */
  size_t captured_entries; /**< 2N + E + R + S graph slots plus one per event. */
} datamunge_algorithms_ObjectLivenessTrace;

/** @brief Releases an analysis (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_ObjectLivenessAnalysis_free(datamunge_algorithms_ObjectLivenessAnalysis* a);
/** @brief Releases a trace (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_ObjectLivenessTrace_free(datamunge_algorithms_ObjectLivenessTrace* t);

/** @brief Marks every root-reachable object.
 *  @param graph The graph.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK, a validation status, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_object_liveness_analyze(
    const datamunge_algorithms_ObjectGraph* graph, datamunge_algorithms_ObjectLivenessAnalysis* out);

/** @brief Marks every root-reachable object and records every root, pop and reference event.
 *  @param graph The graph.
 *  @param max_entries Capture cap on captured_entries (0 = unlimited).
 *  @param out Receives the trace.
 *  @return As analyze(), plus DATAMUNGE_LENGTH_ERROR ("Object liveness: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_object_liveness_trace(
    const datamunge_algorithms_ObjectGraph* graph, size_t max_entries, datamunge_algorithms_ObjectLivenessTrace* out);

/** @brief Root-reachable marks only.
 *  @param graph The graph.
 *  @param marked Receives num_objects marks (NULL when empty); release with datamunge_free().
 *  @return As analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reachable_from_roots(const datamunge_algorithms_ObjectGraph* graph,
                                                                          char** marked);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_OBJECT_LIVENESS_H */
