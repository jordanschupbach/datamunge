/** @file reference_counting.h
 *  @brief Reference-count simulation: count every root and field reference, then reclaim
 *         zero-count objects in LIFO order, releasing their outgoing references; cycles leak.
 *
 *  C++: datamunge/algorithms/reference_counting.hpp wraps this API.
 *
 *  Reference: Collins (1960), A method for overlapping and erasure of lists, CACM 3(12),
 *  doi:10.1145/367487.367501.
 */
#ifndef DATAMUNGE_ALGORITHMS_REFERENCE_COUNTING_H
#define DATAMUNGE_ALGORITHMS_REFERENCE_COUNTING_H

#include <datamunge/algorithms/object_graph.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Initial counts and reclamation outcome. */
typedef struct datamunge_algorithms_RefCountResult {
  int* refcount;       /**< Initial incoming root + field counts, one per object. */
  char* freed;         /**< Reclaimed mark, one per object. */
  size_t object_count; /**< Length of refcount and freed. */
  int* leaked;         /**< Unreachable unreclaimed objects in id order. */
  size_t leaked_count; /**< Number of leaked objects. */
} datamunge_algorithms_RefCountResult;

/** @brief Mutation category. */
typedef enum datamunge_algorithms_RefCountEventKind {
  DATAMUNGE_ALGORITHMS_REFCOUNT_ROOT = 0,   /**< Root-reference increment. */
  DATAMUNGE_ALGORITHMS_REFCOUNT_FIELD = 1,  /**< Field increment. */
  DATAMUNGE_ALGORITHMS_REFCOUNT_FREE = 2,   /**< Zero-count reclamation. */
  DATAMUNGE_ALGORITHMS_REFCOUNT_RELEASE = 3 /**< Outgoing-reference decrement from a reclaimed object. */
} datamunge_algorithms_RefCountEventKind;

/** @brief One count mutation. */
typedef struct datamunge_algorithms_RefCountEvent {
  datamunge_algorithms_RefCountEventKind kind; /**< Mutation type. */
  int source;     /**< Referring/reclaimed object; -1 for a root. */
  int target;     /**< Object whose count changes; source for Free. */
  int before;     /**< Target count before. */
  int after;      /**< Target count after. */
  size_t pending; /**< Work-stack length after the event (0 during initialization). */
} datamunge_algorithms_RefCountEvent;

/** @brief Policies (0 disables a limit). */
typedef struct datamunge_algorithms_RefCountOptions {
  size_t max_objects;       /**< Object-count limit (default 1000000). */
  size_t max_operations;    /**< Count updates, zero scans, pops and leak scans (default 10000000). */
  size_t max_trace_entries; /**< Mutation records retained (default 1000000). */
} datamunge_algorithms_RefCountOptions;

/** @brief One run. Release with datamunge_algorithms_RefCountRun_free(). */
typedef struct datamunge_algorithms_RefCountRun {
  datamunge_algorithms_RefCountResult result; /**< Initial counts and outcome. */
  int* final_counts;                          /**< Counts after the cascade (object_count). */
  int* freed_order;                           /**< LIFO reclamation order. */
  size_t freed_count;                         /**< Number reclaimed. */
  datamunge_algorithms_RefCountEvent* events; /**< Mutation history (capture only). */
  size_t event_count;                         /**< Number of events. */
  size_t increments;                          /**< Root/field increments. */
  size_t decrements;                          /**< Outgoing-reference decrements. */
  size_t operations;                          /**< Selected operations. */
} datamunge_algorithms_RefCountRun;

/** @brief An owned chain graph 0 -> 1 -> ... -> n-1. Release with datamunge_algorithms_RefCountChain_free(). */
typedef struct datamunge_algorithms_RefCountChain {
  datamunge_algorithms_ObjectGraph graph;     /**< View into the owned arrays below. */
  datamunge_algorithms_ObjectGraphRow* rows; /**< Owned rows. */
  int* ids;                                   /**< Owned field ids followed by the optional root. */
} datamunge_algorithms_RefCountChain;

/** @brief Default policies. */
DATAMUNGE_C_API datamunge_algorithms_RefCountOptions datamunge_algorithms_reference_counting_default_options(void);
/** @brief Releases a run (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_RefCountRun_free(datamunge_algorithms_RefCountRun* r);
/** @brief Releases a chain (safe on a zeroed struct). */
DATAMUNGE_C_API void datamunge_algorithms_RefCountChain_free(datamunge_algorithms_RefCountChain* c);

/** @brief Simulates reference counting on @p graph.
 *  @param graph The graph (sizes ignored).
 *  @param options Policies, or NULL for the defaults.
 *  @param capture Whether to record mutation events.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK, a validation status, DATAMUNGE_LENGTH_ERROR (input/work/history policy, count
 *          capacity), DATAMUNGE_LOGIC_ERROR (inconsistent release) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reference_counting_run(
    const datamunge_algorithms_ObjectGraph* graph, const datamunge_algorithms_RefCountOptions* options, bool capture,
    datamunge_algorithms_RefCountRun* out);

/** @brief A chain of @p count objects, optionally rooted at 0.
 *  @param count Objects.
 *  @param rooted Whether object 0 is a root.
 *  @param max_objects Size policy (0 = unlimited).
 *  @param out Receives the chain.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR ("reference_count_chain: input policy") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reference_count_chain(size_t count, bool rooted,
                                                                           size_t max_objects,
                                                                           datamunge_algorithms_RefCountChain* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_REFERENCE_COUNTING_H */
