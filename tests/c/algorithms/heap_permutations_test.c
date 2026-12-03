/* C tests for datamunge/algorithms/heap_permutations.h */
#include "../check.h"
#include <datamunge/algorithms/heap_permutations.h>

int main(void) {
  const int items[] = {1, 2, 3};
  /* Heap's recursive order for (1,2,3). */
  const int expect[] = {1, 2, 3, 2, 1, 3, 3, 1, 2, 1, 3, 2, 2, 3, 1, 3, 2, 1};
  datamunge_algorithms_HeapPermutationSize s;
  datamunge_algorithms_HeapPermutationRun r;
  datamunge_algorithms_HeapPermutationTrace t;
  datamunge_algorithms_HeapPermutationOptions none = {0, 0, 0};
  datamunge_algorithms_HeapPermutationOptions cap = {5, 0, 0};
  datamunge_algorithms_HeapPermutationOptions hcap = {0, 0, 4};
  size_t i;
  CHECK_OK(datamunge_algorithms_heap_permutation_size(0, &s));
  CHECK(s.permutations == 1 && s.copied_values == 0 && s.recursive_calls == 1);
  CHECK_OK(datamunge_algorithms_heap_permutation_size(4, &s));
  CHECK(s.permutations == 24 && s.copied_values == 96 && s.recursive_calls == 41);
  CHECK_STATUS(datamunge_algorithms_heap_permutation_size(21, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Heap count overflow");

  CHECK_OK(datamunge_algorithms_heap_permutations_run(items, 3, none, &r));
  CHECK(r.rows == 6 && r.width == 3);
  for (i = 0; i < 18; ++i) CHECK(r.values[i] == expect[i]);
  CHECK(r.work.recursive_calls == 10 && r.work.emissions == 6 && r.work.swaps == 5);
  CHECK(r.work.even_swaps == 3 && r.work.odd_swaps == 2 && r.work.copied_values == 18);
  datamunge_algorithms_HeapPermutationRun_free(&r);

  CHECK_OK(datamunge_algorithms_heap_permutations_trace(items, 3, none, &t));
  CHECK(t.swap_count == 5 && t.run.rows == 6);
  CHECK(t.swaps[0].output_index == 1 && t.swaps[0].prefix_size == 2 && t.swaps[0].left == 0 && t.swaps[0].right == 1);
  CHECK(t.swaps[0].left_value == 1 && t.swaps[0].right_value == 2);
  CHECK(t.swaps[1].prefix_size == 3 && t.swaps[1].left == 0 && t.swaps[1].right == 2 && t.swaps[1].output_index == 2);
  datamunge_algorithms_HeapPermutationTrace_free(&t);

  CHECK_OK(datamunge_algorithms_heap_permutations_run(items, 0, none, &r));
  CHECK(r.rows == 1 && r.width == 0 && r.work.emissions == 1);
  datamunge_algorithms_HeapPermutationRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_heap_permutations_run(items, 3, cap, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Heap complete output limit");
  CHECK_STATUS(datamunge_algorithms_heap_permutations_trace(items, 3, hcap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Heap complete history limit");
  CHECK_OK(datamunge_algorithms_heap_permutations_run(items, 3, hcap, &r)); /* history cap ignored */
  datamunge_algorithms_HeapPermutationRun_free(&r);
  return check_finish();
}
