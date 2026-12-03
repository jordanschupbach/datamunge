/* C tests for datamunge/algorithms/branch_and_bound.h. */
#include "../check.h"

#include <datamunge/algorithms/branch_and_bound.h>
#include <limits.h>

int main(void) {
  datamunge_algorithms_KnapsackResult r;
  const int v[] = {60, 100, 120}, w[] = {10, 20, 30};
  CHECK_OK(datamunge_algorithms_knapsack_branch_and_bound(v, 3, w, 3, 50, &r));
  CHECK(r.value == 220 && r.chosen_count == 3);
  CHECK(r.chosen[0] == 0 && r.chosen[1] == 1 && r.chosen[2] == 1);
  CHECK(r.nodes_explored > 0);
  datamunge_algorithms_KnapsackResult_free(&r);
  CHECK(r.chosen == NULL);

  /* Nonpositive values are ignored; zero-weight items are always taken. */
  const int v2[] = {-5, 0, 7, 3}, w2[] = {1, 1, 0, 4};
  CHECK_OK(datamunge_algorithms_knapsack_branch_and_bound(v2, 4, w2, 4, 3, &r));
  CHECK(r.value == 7 && r.chosen[0] == 0 && r.chosen[1] == 0 && r.chosen[2] == 1 && r.chosen[3] == 0);
  datamunge_algorithms_KnapsackResult_free(&r);

  CHECK_OK(datamunge_algorithms_knapsack_branch_and_bound(NULL, 0, NULL, 0, 0, &r));
  CHECK(r.value == 0 && r.nodes_explored == 0 && r.chosen_count == 0);
  datamunge_algorithms_KnapsackResult_free(&r);

  CHECK_STATUS(datamunge_algorithms_knapsack_branch_and_bound(v, 3, w, 2, 50, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knapsack: mismatched lengths or negative capacity");
  CHECK_STATUS(datamunge_algorithms_knapsack_branch_and_bound(v, 3, w, 3, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  const int wneg[] = {1, -1, 1};
  CHECK_STATUS(datamunge_algorithms_knapsack_branch_and_bound(v, 3, wneg, 3, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knapsack: negative weight");
  const int vbig[] = {INT_MAX, INT_MAX}, wz[] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_knapsack_branch_and_bound(vbig, 2, wz, 2, 1, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "knapsack: optimum exceeds int");

  datamunge_algorithms_KnapsackTrace t;
  CHECK_OK(datamunge_algorithms_knapsack_branch_and_bound_trace(v, 3, w, 3, 50, &t));
  CHECK(t.result.value == 220 && t.original_size == 3);
  CHECK(t.item_order_count == 3 && t.item_order[0] == 0 && t.item_order[1] == 1 && t.item_order[2] == 2);
  CHECK((long long)t.node_count == t.result.nodes_explored);
  CHECK(t.nodes[0].parent == DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX && t.nodes[0].level == 0);
  CHECK(t.nodes[0].bound.whole_value == 160 && t.nodes[0].bound.fractional_numerator == 120 * 20);
  CHECK(t.nodes[0].bound.fractional_denominator == 30 && t.nodes[0].bound.integer_upper == 240);
  CHECK(t.nodes[0].bound.fractional_item == 2 && t.nodes[0].state == DATAMUNGE_ALGORITHMS_KNAPSACK_BRANCH);
  long long leaves = 0, prunes = 0;
  for (size_t i = 0; i < t.node_count; ++i) {
    leaves += t.nodes[i].state == DATAMUNGE_ALGORITHMS_KNAPSACK_LEAF;
    prunes += t.nodes[i].state == DATAMUNGE_ALGORITHMS_KNAPSACK_PRUNED;
    if (i) CHECK(t.nodes[i].parent < i);
  }
  CHECK(leaves == t.leaves && prunes == t.bound_prunes);
  datamunge_algorithms_KnapsackTrace_free(&t);

  const size_t sizes[] = {4, 0, 6};
  datamunge_algorithms_KnapsackInstance* inst = NULL;
  CHECK_OK(datamunge_algorithms_knapsack_random_instances(sizes, 3, 5, 777, 100, 30, &inst));
  CHECK(inst[0].size == 4 && inst[0].capacity == 20 && inst[1].size == 0 && inst[2].capacity == 30);
  int ok = 1;
  for (size_t i = 0; i < 3; ++i)
    for (size_t k = 0; k < inst[i].size; ++k)
      ok &= inst[i].values[k] >= 1 && inst[i].values[k] <= 100 && inst[i].weights[k] >= 1 && inst[i].weights[k] <= 30;
  CHECK(ok);
  datamunge_algorithms_KnapsackInstance* again = NULL;
  CHECK_OK(datamunge_algorithms_knapsack_random_instances(sizes, 3, 5, 777, 100, 30, &again));
  CHECK(again[2].values[5] == inst[2].values[5] && again[0].weights[0] == inst[0].weights[0]);
  datamunge_algorithms_knapsack_instances_free(again, 3);
  datamunge_algorithms_knapsack_instances_free(inst, 3);
  CHECK_STATUS(datamunge_algorithms_knapsack_random_instances(sizes, 3, -1, 1, 100, 30, &inst), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knapsack_random_instances: invalid ranges or capacity multiplier");
  const size_t huge[] = {(size_t)INT_MAX};
  CHECK_STATUS(datamunge_algorithms_knapsack_random_instances(huge, 1, 2, 1, 100, 30, &inst), DATAMUNGE_OVERFLOW);
  return check_finish();
}
