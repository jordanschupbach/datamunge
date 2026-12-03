/** @file burstsort_test.c
 *  @brief The C burstsort kernels: order, stability, bursts, slots, counters, budget and prefixes. */
#include <datamunge/algorithms/burstsort.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  const datamunge_text in[4] = {datamunge_text_of("ab"), datamunge_text_of("aa"), datamunge_text_of("a"),
                                datamunge_text_n("", 0)};
  const datamunge_algorithms_BurstSortOptions def = {8, 0}, one = {1, 0};
  size_t order[4];
  CHECK_OK(datamunge_algorithms_burstsort(in, 4, def, order));
  CHECK(order[0] == 3 && order[1] == 2 && order[2] == 1 && order[3] == 0);

  datamunge_algorithms_BurstSortTrace t;
  CHECK_OK(datamunge_algorithms_burstsort_trace(in, 4, one, &t));
  CHECK(!t.shortcut && t.node_count == 2 && t.burst_count == 1 && t.output_input_indices[0] == 3 && t.output_input_indices[3] == 0);
  CHECK(t.nodes[1].depth == 1 && t.nodes[1].incoming_byte == 'a' && t.nodes[1].terminal_count == 1);
  CHECK(t.terminal_indices[t.nodes[1].terminal_begin] == 2 && t.nodes[0].terminal_count == 1);
  CHECK(t.bursts[0].strings == 2 && t.bursts[0].trigger_input_index == 1 && t.max_depth == 1);
  CHECK(t.collection_slot_scans == 512 && t.slot_count == 3);
  char* prefix = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_burstsort_prefix(t.nodes, t.node_count, 1, &prefix, &n));
  CHECK(n == 1 && prefix[0] == 'a');
  datamunge_free(prefix);
  CHECK_STATUS(datamunge_algorithms_burstsort_prefix(t.nodes, t.node_count, 2, &prefix, &n), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "burstsort node is absent");
  t.nodes[1].depth = 5;
  CHECK_STATUS(datamunge_algorithms_burstsort_prefix(t.nodes, t.node_count, 1, &prefix, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "burstsort prefix depths are inconsistent");
  datamunge_algorithms_BurstSortTrace_free(&t);
  CHECK(t.nodes == NULL);

  /* Stable equal strings inside one leaf; merge sort of 3 ids costs 2 or 3 comparisons. */
  const datamunge_text eq[3] = {datamunge_text_of("x"), datamunge_text_of("x"), datamunge_text_of("w")};
  CHECK_OK(datamunge_algorithms_burstsort_trace(eq, 3, def, &t));
  CHECK(t.output_input_indices[0] == 2 && t.output_input_indices[1] == 0 && t.output_input_indices[2] == 1);
  CHECK(t.leaf_comparisons == 1 && t.slot_count == 2 && t.burst_count == 0);
  datamunge_algorithms_BurstSortTrace_free(&t);

  CHECK_OK(datamunge_algorithms_burstsort_trace(in, 1, def, &t));
  CHECK(t.shortcut && t.count == 1 && t.node_count == 0 && t.collection_slot_scans == 0);
  datamunge_algorithms_BurstSortTrace_free(&t);
  const datamunge_algorithms_BurstSortOptions zero = {0, 0}, tight = {1, 1};
  CHECK_STATUS(datamunge_algorithms_burstsort(in, 0, zero, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "burstsort bucket capacity must be positive");
  CHECK_STATUS(datamunge_algorithms_burstsort_trace(in, 4, tight, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "burstsort node budget exceeded");
  CHECK(t.output_input_indices == NULL);
  return check_finish();
}
