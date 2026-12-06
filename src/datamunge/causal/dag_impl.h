/** @file dag_impl.h
 *  @brief Private helpers for the native DAG and its renderers. */
#ifndef DATAMUNGE_CAUSAL_DAG_IMPL_H
#define DATAMUNGE_CAUSAL_DAG_IMPL_H

#include <datamunge/causal/dag.h>
#include <limits.h>

/** @brief Buffer large enough for the decimal digits of a vertex index and its terminator. */
#define DAG_NODE_ID_SIZE (sizeof(size_t) * CHAR_BIT + 1)

/** @brief Formats a vertex ID into a buffer of at least DAG_NODE_ID_SIZE bytes. */
static inline datamunge_text dag_node_id(char* buffer, size_t node) {
  const int len = datamunge_text_snprintf(buffer, DAG_NODE_ID_SIZE, "%zu", node);
  return datamunge_text_n(buffer, (size_t)len);
}

/** @brief Returns the index of a parent in an ascending list, or SIZE_MAX when absent. */
static inline size_t dag_parent_slot(datamunge_cvec_sz parents, size_t parent) {
  size_t lo = 0, hi = parents.size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (parents.data[mid] < parent) lo = mid + 1;
    else hi = mid;
  }
  return lo < parents.size && parents.data[lo] == parent ? lo : SIZE_MAX;
}

/** @brief Advances fixed-length position indices in lexicographic order. */
static inline bool dag_next_subset(size_t* index, size_t size, size_t count) {
  size_t j = size;
  while (j > 0 && index[j - 1] == count - size + j - 1) --j;
  if (!j) return false;
  ++index[j - 1];
  for (size_t i = j; i < size; ++i) index[i] = index[i - 1] + 1;
  return true;
}

/** @brief Compares two vertex indices for ascending sort. */
static inline int dag_compare_nodes(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

#endif
