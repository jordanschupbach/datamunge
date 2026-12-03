/** @file object_graph.c
 *  @brief Checked object-graph structure and size lookup.
 */
#include <datamunge/algorithms/object_graph.h>

#include <stdint.h>

datamunge_status datamunge_algorithms_validate_object_graph(const datamunge_algorithms_ObjectGraph* g,
                                                           bool check_sizes,
                                                           datamunge_algorithms_ObjectGraphWork* out) {
  if (g->num_objects < 0 || g->row_count != (size_t)g->num_objects)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ObjectGraph: expected nonnegative count and one reference row per object");
  datamunge_algorithms_ObjectGraphWork work = {0, 0, 0, 0};
  for (size_t r = 0; r < g->row_count; ++r) {
    ++work.rows;
    for (size_t k = 0; k < g->refs[r].count; ++k) {
      const int child = g->refs[r].ids[k];
      if (child < 0 || child >= g->num_objects)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ObjectGraph: reference id outside graph");
      if (work.references == SIZE_MAX)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ObjectGraph: reference count overflow");
      ++work.references;
    }
  }
  for (size_t i = 0; i < g->root_count; ++i) {
    if (g->roots[i] < 0 || g->roots[i] >= g->num_objects)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ObjectGraph: root id outside graph");
    ++work.roots;
  }
  if (check_sizes) {
    if (g->size_count > (size_t)g->num_objects)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ObjectGraph: size prefix exceeds object count");
    for (size_t i = 0; i < g->size_count; ++i) {
      if (g->sizes[i] <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ObjectGraph: object sizes must be positive");
      ++work.sizes;
    }
  }
  *out = work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_object_size(int num_objects, const int* sizes, size_t size_count, int id,
                                                  int* out) {
  if (num_objects < 0 || id < 0 || id >= num_objects)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ObjectGraph: size id outside graph");
  const size_t index = (size_t)id;
  if (index >= size_count) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  if (sizes[index] <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ObjectGraph: selected size must be positive");
  *out = sizes[index];
  return DATAMUNGE_OK;
}
