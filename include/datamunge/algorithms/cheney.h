/** @file cheney.h
 *  @brief Cheney breadth-first copying collection over an object graph: relocation order,
 *         forwarding map, rewritten evacuated heap with packed offsets, work counts and events.
 *
 *  C++: datamunge/algorithms/cheney.hpp wraps this API (datamunge::algorithms::cheney_copy,
 *  cheney_evacuate, cheney_copy_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_CHENEY_H
#define DATAMUNGE_ALGORITHMS_CHENEY_H

#include <datamunge/algorithms/object_graph.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validation, forward requests, scans and forwarding outcomes. */
typedef struct datamunge_algorithms_CheneyWork {
  datamunge_algorithms_ObjectGraphWork validation; /**< Graph checks. */
  size_t root_probes;                              /**< Root forward requests. */
  size_t reference_probes;                         /**< Field forward requests. */
  size_t scans;                                    /**< Completed object scans. */
  size_t copies;                                   /**< New copies. */
  size_t reuses;                                   /**< Requests resolved by forwarding. */
} datamunge_algorithms_CheneyWork;

/** @brief Evacuation result. Release with datamunge_algorithms_CheneyCopy_free().
 *  The heap fields are filled only by the materializing calls. */
typedef struct datamunge_algorithms_CheneyCopy {
  int* to_space_order;      /**< Old ids in new slot order (copy_count entries). */
  size_t copy_count;        /**< Number of copied objects. */
  int* forwarding;          /**< forwarding[old] = new slot or -1 (num_objects entries). */
  size_t forwarding_count;  /**< num_objects. */
  int heap_num_objects;     /**< Objects of the evacuated heap. */
  size_t* heap_ref_offsets; /**< heap_num_objects + 1 offsets into heap_refs. */
  int* heap_refs;           /**< Rewritten fields, row by row. */
  int* heap_roots;          /**< Rewritten roots. */
  size_t heap_root_count;   /**< Number of roots. */
  int* heap_sizes;          /**< Survivor sizes (heap_num_objects entries). */
  size_t* offsets;          /**< Packed prefix offsets per survivor. */
  size_t used_units;        /**< Sum of survivor sizes. */
  datamunge_algorithms_CheneyWork work; /**< Work counts. */
} datamunge_algorithms_CheneyCopy;

/** @brief Kind of event. */
typedef enum datamunge_algorithms_CheneyPhase {
  DATAMUNGE_ALGORITHMS_CHENEY_ROOT = 0,      /**< Root slot forwarded. */
  DATAMUNGE_ALGORITHMS_CHENEY_REFERENCE = 1, /**< Field of the scanned object forwarded. */
  DATAMUNGE_ALGORITHMS_CHENEY_SCAN = 2       /**< Object scan completed. */
} datamunge_algorithms_CheneyPhase;

/** @brief One forward or scan-completion record. */
typedef struct datamunge_algorithms_CheneyEvent {
  datamunge_algorithms_CheneyPhase phase; /**< Kind. */
  int source;                             /**< Old source id, or -1 for a root. */
  size_t field;                           /**< Root/field slot index (0 for scans). */
  int target;                             /**< Old target id (scanned id for scans). */
  int destination;                        /**< Forwarding slot (scan slot for scans). */
  bool copied;                            /**< Whether a copy was made. */
  size_t scan;                            /**< Scan index. */
  size_t free_before;                     /**< Allocated slots before. */
  size_t free_after;                      /**< Allocated slots after. */
  size_t used_before;                     /**< Packed units before. */
  size_t used_after;                      /**< Packed units after. */
} datamunge_algorithms_CheneyEvent;

/** @brief Release @p c's arrays and zero it (NULL is allowed).  @param c The result. */
DATAMUNGE_C_API void datamunge_algorithms_CheneyCopy_free(datamunge_algorithms_CheneyCopy* c);

/** @brief Cheney evacuation.
 *  @param graph The heap.
 *  @param materialize Whether to build the rewritten heap (and validate sizes).
 *  @param capacity To-space capacity in size units (SIZE_MAX for unbounded).
 *  @param events Receives library-allocated events when non-NULL (release with datamunge_free()).
 *  @param event_count Receives the number of events (with @p events).
 *  @param max_events Event cap (0 disables; only with @p events).
 *  @param out Receives the result; release with datamunge_algorithms_CheneyCopy_free().
 *  @return DATAMUNGE_OK; object-graph validation errors; DATAMUNGE_LENGTH_ERROR ("cheney: survivor
 *          size exceeds to-space capacity", "cheney: event budget exhausted", "cheney: work counter
 *          overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cheney_run(const datamunge_algorithms_ObjectGraph* graph,
                                                                bool materialize, size_t capacity,
                                                                datamunge_algorithms_CheneyEvent** events,
                                                                size_t* event_count, size_t max_events,
                                                                datamunge_algorithms_CheneyCopy* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CHENEY_H */
