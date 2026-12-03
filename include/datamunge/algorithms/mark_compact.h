/** @file mark_compact.h
 *  @brief Stable mark-compact relocation of a unit-slot object graph: one canonical marking pass
 *         (object_liveness.h), dense forwarding addresses in old-slot order, and every survivor
 *         field and root rewritten through the forwarding map.
 *
 *  This is a graph/layout model (every object occupies one slot; size metadata is ignored); it
 *  does not move memory.
 *
 *  C++: datamunge/algorithms/mark_compact.hpp (mark_compact, mark_compact_analyze,
 *  mark_compact_trace, mark_compact_demo_graph) wraps this API.
 *
 *  Reference: Morris (1978), A time- and space-efficient garbage compaction algorithm,
 *  Communications of the ACM 21(8), doi:10.1145/359576.359583.
 */
#ifndef DATAMUNGE_ALGORITHMS_MARK_COMPACT_H
#define DATAMUNGE_ALGORITHMS_MARK_COMPACT_H

#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Marking plus forwarding/rewrite counts. */
typedef struct datamunge_algorithms_MarkCompactWork {
  datamunge_algorithms_ObjectLivenessWork marking; /**< Validation and marking work. */
  size_t scanned;    /**< Old slots scanned (num_objects). */
  size_t forwarded;  /**< Survivors assigned a new slot. */
  size_t references; /**< Survivor fields read. */
  size_t rewritten;  /**< Survivor fields translated. */
  size_t roots;      /**< Root slots translated. */
} datamunge_algorithms_MarkCompactWork;

/** @brief Forwarding map, rewritten fields and roots.
 *  Release with datamunge_algorithms_MarkCompactAnalysis_free(). */
typedef struct datamunge_algorithms_MarkCompactAnalysis {
  char* marked;         /**< Root-reachable mark per old id. */
  size_t marked_size;   /**< num_objects. */
  int* new_address;     /**< New slot per old id, -1 for unreachable ids (marked_size values). */
  int* order;           /**< Surviving old ids by new slot. */
  size_t order_count;   /**< Number of survivors. */
  size_t* ref_offsets;  /**< Survivor k's fields are refs[ref_offsets[k] .. ref_offsets[k+1]) (order_count + 1 values). */
  int* refs;            /**< Rewritten survivor fields, concatenated. */
  int* relocated_roots; /**< Roots translated in original order. */
  size_t root_count;    /**< Number of roots. */
  datamunge_algorithms_MarkCompactWork work; /**< Counts. */
} datamunge_algorithms_MarkCompactAnalysis;

/** @brief One old-slot forwarding decision. */
typedef struct datamunge_algorithms_MarkCompactForward {
  int object;         /**< Old slot. */
  bool live;          /**< Final mark. */
  size_t next_before; /**< Next new slot before. */
  int assigned;       /**< New slot, -1 for unreachable. */
  size_t next_after;  /**< Next new slot after. */
} datamunge_algorithms_MarkCompactForward;

/** @brief One rewritten survivor field. */
typedef struct datamunge_algorithms_MarkCompactReference {
  int owner_old;  /**< Owner's old id. */
  int owner_new;  /**< Owner's new slot. */
  size_t field;   /**< Field position. */
  int target_old; /**< Referenced old id. */
  int target_new; /**< Translated target. */
} datamunge_algorithms_MarkCompactReference;

/** @brief One rewritten root. */
typedef struct datamunge_algorithms_MarkCompactRoot {
  size_t slot;  /**< Root slot. */
  int old_id;   /**< Original root id. */
  int new_slot; /**< Translated root. */
} datamunge_algorithms_MarkCompactRoot;

/** @brief Marking history, every decision and the analysis (the graph stays borrowed).
 *  Release with datamunge_algorithms_MarkCompactTrace_free(). */
typedef struct datamunge_algorithms_MarkCompactTrace {
  datamunge_algorithms_ObjectLivenessTrace marking;     /**< Marking history. */
  datamunge_algorithms_MarkCompactForward* forwarding;  /**< One per old slot. */
  size_t forwarding_count;                              /**< Number of decisions. */
  datamunge_algorithms_MarkCompactReference* references; /**< One per survivor field. */
  size_t reference_count;                               /**< Number of field records. */
  datamunge_algorithms_MarkCompactRoot* roots;          /**< One per root slot. */
  size_t root_count;                                    /**< Number of root records. */
  datamunge_algorithms_MarkCompactAnalysis analysis;    /**< Forwarding result and work. */
  size_t captured_entries;                              /**< Marking entries plus all records. */
} datamunge_algorithms_MarkCompactTrace;

/** @brief Releases an analysis and zeroes it (NULL is ignored). @param a The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MarkCompactAnalysis_free(datamunge_algorithms_MarkCompactAnalysis* a);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MarkCompactTrace_free(datamunge_algorithms_MarkCompactTrace* t);

/** @brief Marks, forwards and rewrites.
 *  @param graph The graph (validated by the marking pass).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_algorithms_object_liveness_analyze() status,
 *          DATAMUNGE_LOGIC_ERROR (internal invariant), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mark_compact_analyze(const datamunge_algorithms_ObjectGraph* graph,
                                                                           datamunge_algorithms_MarkCompactAnalysis* out);

/** @brief As analyze(), recording the marking events and every forward/field/root record.
 *  @param graph The graph.
 *  @param max_entries Cap on captured_entries (C++ default 1000000); zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); a datamunge_algorithms_object_liveness_trace() status; or
 *          DATAMUNGE_LENGTH_ERROR ("Mark compact: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_mark_compact_trace(const datamunge_algorithms_ObjectGraph* graph,
                                                                         size_t max_entries,
                                                                         datamunge_algorithms_MarkCompactTrace* out);

/** @brief The demo heap: ten objects, root 0, chain 0 -> 2 -> 4 -> 6 -> 8, odd ids unreachable.
 *  @param out Receives a view of static storage (never freed). */
DATAMUNGE_C_API void datamunge_algorithms_mark_compact_demo_graph(datamunge_algorithms_ObjectGraph* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MARK_COMPACT_H */
