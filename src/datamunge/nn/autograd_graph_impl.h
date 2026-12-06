/** @file autograd_graph_impl.h
 *  @brief Shared indexing for graph planning and gradient propagation. */
#ifndef DATAMUNGE_NN_AUTOGRAD_GRAPH_IMPL_H
#define DATAMUNGE_NN_AUTOGRAD_GRAPH_IMPL_H
#include <datamunge/nn/autograd_graph.h>

/** @brief Mix aligned pointer identities before indexing a power-of-two table. */
static inline size_t datamunge_nn_backward_hash(const void* node) {
  uint64_t key = (uint64_t)(uintptr_t)node;
  key = (key ^ (key >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  key = (key ^ (key >> 27)) * UINT64_C(0x94d049bb133111eb);
  return (size_t)(key ^ (key >> 31));
}

/** @brief Find a candidate bucket, empty or equal to the requested identity. */
static inline size_t datamunge_nn_backward_bucket(const datamunge_nn_BackwardPlan* plan, const void* node) {
  const size_t mask = plan->bucket_count - 1;
  size_t bucket = datamunge_nn_backward_hash(node) & mask;
  while (plan->buckets[bucket] != SIZE_MAX && plan->nodes[plan->buckets[bucket]].node != node)
    bucket = (bucket + 1) & mask;
  return bucket;
}

/** @brief Look up a live node without going through the shared-library call boundary. */
static inline size_t datamunge_nn_backward_find_inline(
    const datamunge_nn_BackwardPlan* plan, const void* node) {
  if (!node || !plan->bucket_count)
    return SIZE_MAX;
  return plan->buckets[datamunge_nn_backward_bucket(plan, node)];
}

/** @brief Lower bound of captures for a node in the grouped capture array. */
static inline size_t datamunge_nn_backward_capture_begin(
    const datamunge_nn_BackwardPlan* plan, size_t node) {
  size_t begin = 0, end = plan->capture_count;
  while (begin < end) {
    const size_t mid = begin + (end - begin) / 2;
    if (plan->captures[mid].node < node)
      begin = mid + 1;
    else
      end = mid;
  }
  return begin;
}
#endif
