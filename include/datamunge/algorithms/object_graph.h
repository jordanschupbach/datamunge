/** @file object_graph.h
 *  @brief Borrowed object-reference graph views with checked structure and size lookup.
 *
 *  Objects have dense ids 0..num_objects-1 and exactly one reference row each. Duplicate roots
 *  and fields, sharing, self references and cycles are permitted. The optional sizes prefix
 *  supplies positive units; missing entries mean one.
 *
 *  C++: datamunge/algorithms/object_graph.hpp wraps this API (validate_object_graph,
 *  object_size). reachable_from_roots() belongs to the object_liveness unit.
 */
#ifndef DATAMUNGE_ALGORITHMS_OBJECT_GRAPH_H
#define DATAMUNGE_ALGORITHMS_OBJECT_GRAPH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One borrowed reference row. */
typedef struct datamunge_algorithms_ObjectGraphRow {
  const int* ids; /**< Referenced object ids. */
  size_t count;   /**< Number of ids. */
} datamunge_algorithms_ObjectGraphRow;

/** @brief Borrowed directed heap model (all arrays are owned by the caller). */
typedef struct datamunge_algorithms_ObjectGraph {
  int num_objects;                                /**< Number of dense object ids. */
  const datamunge_algorithms_ObjectGraphRow* refs; /**< Reference rows. */
  size_t row_count;                               /**< Number of rows (must equal num_objects). */
  const int* roots;                               /**< Root ids. */
  size_t root_count;                              /**< Number of roots. */
  const int* sizes;                               /**< Optional positive size prefix. */
  size_t size_count;                              /**< Length of the size prefix. */
} datamunge_algorithms_ObjectGraph;

/** @brief Counts of successful validation visits. */
typedef struct datamunge_algorithms_ObjectGraphWork {
  size_t rows;       /**< Checked rows. */
  size_t references; /**< Checked reference ids. */
  size_t roots;      /**< Checked roots. */
  size_t sizes;      /**< Checked size entries (zero unless requested). */
} datamunge_algorithms_ObjectGraphWork;

/** @brief Validates shape, ids and (optionally) sizes.
 *  @param graph The graph.  @param check_sizes Whether to validate the size prefix.
 *  @param out Receives the work counts.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ObjectGraph: expected nonnegative count and one reference
 *          row per object", "ObjectGraph: reference id outside graph", "ObjectGraph: root id outside graph",
 *          "ObjectGraph: size prefix exceeds object count", "ObjectGraph: object sizes must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("ObjectGraph: reference count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_validate_object_graph(const datamunge_algorithms_ObjectGraph* graph,
                                                                           bool check_sizes,
                                                                           datamunge_algorithms_ObjectGraphWork* out);

/** @brief Size of object @p id (one when outside the size prefix).
 *  @param num_objects Object count.  @param sizes Size prefix.  @param size_count Its length.
 *  @param id Object id.  @param out Receives the size.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("ObjectGraph: size id outside graph");
 *          DATAMUNGE_INVALID_ARGUMENT ("ObjectGraph: selected size must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_object_size(int num_objects, const int* sizes, size_t size_count,
                                                                  int id, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_OBJECT_GRAPH_H */
