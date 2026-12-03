/** @file generational.h
 *  @brief Fixed-age generational (minor) collection over an object graph: young roots and
 *         old-to-young boundary discovery, LIFO young marking, a full-reachability comparison,
 *         primitive event traces, a chain fixture and a maintained remembered-slot collector.
 *
 *  C++: datamunge/algorithms/generational.hpp wraps this API (datamunge::algorithms::minor_gc,
 *  minor_gc_run, minor_gc_trace, generational_chain_example and GenerationalHeap, whose sorted
 *  (source, field) slot set stays a C++ container while preparation and collection run here).
 */
#ifndef DATAMUNGE_ALGORITHMS_GENERATIONAL_H
#define DATAMUNGE_ALGORITHMS_GENERATIONAL_H

#include <datamunge/algorithms/object_graph.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counts (see the C++ GenerationalWork for each field's meaning). */
typedef struct datamunge_algorithms_GenerationalWork {
  datamunge_algorithms_ObjectGraphWork validation; /**< Graph checks. */
  size_t ages_checked;       /**< Generation entries checked. */
  size_t discovery_objects;  /**< Objects tested during old-slot discovery. */
  size_t root_checks;        /**< Root slots tested for youth. */
  size_t old_fields;         /**< Old-source fields examined. */
  size_t remembered_fields;  /**< Remembered slots enumerated (collect). */
  size_t seed_candidates;    /**< Seed candidates, with duplicates. */
  size_t seed_marks;         /**< Candidates newly marked. */
  size_t young_objects;      /**< Young objects popped. */
  size_t young_fields;       /**< Fields of popped young objects. */
  size_t classified_young;   /**< Young ids classified. */
  size_t dense_result_slots; /**< Dense promotion slots initialized. */
  size_t full_roots;         /**< Full-comparison root slots. */
  size_t full_objects;       /**< Full-comparison objects popped. */
  size_t full_fields;        /**< Full-comparison fields. */
  size_t full_result_slots;  /**< Full marks inspected. */
  size_t peak_young_stack;   /**< Largest young stack. */
} datamunge_algorithms_GenerationalWork;

/** @brief Minor collection result. Release with datamunge_algorithms_GenerationalRun_free(). */
typedef struct datamunge_algorithms_GenerationalRun {
  size_t num_objects;     /**< Length of promoted and full_reachable. */
  char* promoted;         /**< Retained-young flags. */
  int* young_freed;       /**< Ascending unretained young ids. */
  size_t young_freed_count; /**< Their number. */
  int* remembered_set;    /**< Ascending old ids with a young reference. */
  size_t remembered_count; /**< Their number. */
  int minor_scanned;      /**< Young objects popped. */
  int full_scanned;       /**< Root-reachable objects. */
  char* full_reachable;   /**< Full-root marks. */
  datamunge_algorithms_GenerationalWork work; /**< Work counts. */
} datamunge_algorithms_GenerationalRun;

/** @brief Primitive event kinds (labels from datamunge_algorithms_generational_event_label()). */
typedef enum datamunge_algorithms_GenerationalEventKind {
  DATAMUNGE_ALGORITHMS_GENERATIONAL_ROOT = 0,     /**< "root" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_OLD_FIELD,    /**< "old_field" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_REMEMBER,     /**< "remember" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_SEED,         /**< "seed" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_MARK,         /**< "mark" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_VISIT,        /**< "visit" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_YOUNG_FIELD,  /**< "young_field" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_PROMOTE,      /**< "promote" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_FREE,         /**< "free" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_ROOT,    /**< "full_root" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_MARK,    /**< "full_mark" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_VISIT,   /**< "full_visit" */
  DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_FIELD    /**< "full_field" */
} datamunge_algorithms_GenerationalEventKind;

/** @brief One primitive event. */
typedef struct datamunge_algorithms_GenerationalEvent {
  datamunge_algorithms_GenerationalEventKind kind; /**< Kind. */
  int object;        /**< Source/current id. */
  int target;        /**< Target/current id, or -1 for "remember". */
  bool accepted;     /**< Decision at the emitting point. */
  size_t stack_size; /**< Stack size at capture (0 outside traversal). */
} datamunge_algorithms_GenerationalEvent;

/** @brief Young collection of a prepared heap. Release with datamunge_algorithms_YoungCollection_free(). */
typedef struct datamunge_algorithms_YoungCollection {
  int* survivors;          /**< Ascending retained young ids. */
  size_t survivor_count;   /**< Their number. */
  int* freed;              /**< Ascending unretained young ids. */
  size_t freed_count;      /**< Their number. */
  datamunge_algorithms_GenerationalWork work; /**< Per-call work. */
} datamunge_algorithms_YoungCollection;

/** @brief Chain fixture graph (CSR rows). Release with datamunge_algorithms_GenerationalInput_free(). */
typedef struct datamunge_algorithms_GenerationalInput {
  int num_objects;     /**< Objects. */
  size_t* ref_offsets; /**< num_objects + 1 offsets into refs. */
  int* refs;           /**< Reference ids. */
  int roots[2];        /**< Roots {0, old_count}. */
  int* generations;    /**< Binary ages (old chain first). */
} datamunge_algorithms_GenerationalInput;

/** @brief Prepared heap tables. Release with datamunge_algorithms_GenerationalPrepared_free(). */
typedef struct datamunge_algorithms_GenerationalPrepared {
  int* young_ids;        /**< Ascending young ids. */
  size_t young_count;    /**< Their number. */
  int* young_index;      /**< Dense id -> young position, -1 for old ids (num_objects entries). */
  int* slot_sources;     /**< Old sources of old-to-young slots, sorted with slot_fields. */
  size_t* slot_fields;   /**< Field indices of those slots. */
  size_t slot_count;     /**< Number of slots. */
  datamunge_algorithms_GenerationalWork work; /**< Validation and discovery work. */
} datamunge_algorithms_GenerationalPrepared;

/** @brief Releases @p r's arrays and zeroes it (NULL is allowed).  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_GenerationalRun_free(datamunge_algorithms_GenerationalRun* r);
/** @brief Releases @p c's arrays and zeroes it (NULL is allowed).  @param c The collection. */
DATAMUNGE_C_API void datamunge_algorithms_YoungCollection_free(datamunge_algorithms_YoungCollection* c);
/** @brief Releases @p g's arrays and zeroes it (NULL is allowed).  @param g The fixture. */
DATAMUNGE_C_API void datamunge_algorithms_GenerationalInput_free(datamunge_algorithms_GenerationalInput* g);
/** @brief Releases @p p's arrays and zeroes it (NULL is allowed).  @param p The tables. */
DATAMUNGE_C_API void datamunge_algorithms_GenerationalPrepared_free(datamunge_algorithms_GenerationalPrepared* p);

/** @brief The label of an event kind ("root", "old_field", ...).
 *  @param kind The kind.
 *  @return A static NUL-terminated label ("" for an unknown kind). */
DATAMUNGE_C_API const char* datamunge_algorithms_generational_event_label(
    datamunge_algorithms_GenerationalEventKind kind);

/** @brief Validated minor collection with full comparison.
 *  @param graph The heap (sizes ignored).
 *  @param generations Binary ages (0 young, 1 old), one per object.
 *  @param generation_count Their number.
 *  @param events Receives library-allocated events when non-NULL (release with datamunge_free()).
 *  @param event_count Receives the number of events (with @p events).
 *  @param max_events Event cap (0 disables; only with @p events).
 *  @param out Receives the run; release with datamunge_algorithms_GenerationalRun_free().
 *  @return DATAMUNGE_OK; object-graph errors; DATAMUNGE_INVALID_ARGUMENT ("generational: exact
 *          generation length required", "generational: ages must be0 or1"); DATAMUNGE_LENGTH_ERROR
 *          ("generational: counter overflow", "generational: actual event cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_minor_gc_run(
    const datamunge_algorithms_ObjectGraph* graph, const int* generations, size_t generation_count,
    datamunge_algorithms_GenerationalEvent** events, size_t* event_count, size_t max_events,
    datamunge_algorithms_GenerationalRun* out);

/** @brief Chain fixture: old chain 0..old_count-1 ending at young survivor old_count+1, young root
 *         old_count, and @p unreachable_young garbage objects.
 *  @param old_count Old chain length (positive).
 *  @param unreachable_young Young garbage objects.
 *  @param max_objects Object cap (0 disables).
 *  @param out Receives the fixture; release with datamunge_algorithms_GenerationalInput_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("generational: old chain must be nonempty");
 *          DATAMUNGE_LENGTH_ERROR ("generational: dense object id capacity", "generational: complete
 *          object quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_generational_chain_example(
    size_t old_count, size_t unreachable_young, size_t max_objects, datamunge_algorithms_GenerationalInput* out);

/** @brief Validates a heap and discovers its old-to-young slots, sorted by (source, field).
 *  @param graph The heap.
 *  @param generations Binary ages.
 *  @param generation_count Their number.
 *  @param out Receives the tables; release with datamunge_algorithms_GenerationalPrepared_free().
 *  @return As datamunge_algorithms_minor_gc_run() (without event errors). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_generational_prepare(
    const datamunge_algorithms_ObjectGraph* graph, const int* generations, size_t generation_count,
    datamunge_algorithms_GenerationalPrepared* out);

/** @brief Collects the young generation of a prepared heap from its roots and remembered slots.
 *  @param graph The (validated) heap.
 *  @param young_ids Ascending young ids.
 *  @param young_count Their number.
 *  @param young_index Dense young index.
 *  @param slot_sources Remembered slot sources, in (source, field) order.
 *  @param slot_fields Remembered slot fields.
 *  @param slot_count Number of slots.
 *  @param out Receives the collection; release with datamunge_algorithms_YoungCollection_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("generational: counter overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_generational_collect(
    const datamunge_algorithms_ObjectGraph* graph, const int* young_ids, size_t young_count, const int* young_index,
    const int* slot_sources, const size_t* slot_fields, size_t slot_count, datamunge_algorithms_YoungCollection* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GENERATIONAL_H */
