#include <datamunge/algorithms/permutations.h>

#include "../check.h"

int main(void) {
  const int    input[]   = {3, 1, 2};
  const size_t choices[] = {0, 0};
  int          shuffled[3];
  CHECK_OK(datamunge_algorithms_fisher_yates_from_choices(input, 3, choices, 2, shuffled));
  CHECK(shuffled[0] == 1 && shuffled[1] == 2 && shuffled[2] == 3);

  datamunge_algorithms_HeapPermutationRun heap = {0};
  CHECK_OK(datamunge_algorithms_heap_permutations_run(
      input, 3, (datamunge_algorithms_HeapPermutationOptions){0}, &heap));
  CHECK(heap.work.emissions == 6 && heap.work.swaps == 5);
  datamunge_algorithms_HeapPermutationRun_free(&heap);

  datamunge_algorithms_SJTRun sjt = {0};
  CHECK_OK(datamunge_algorithms_sjt_run(3, NULL, &sjt));
  CHECK(sjt.permutation_count == 6 && sjt.adjacent_swaps == 5);
  datamunge_algorithms_SJTRun_free(&sjt);

  const datamunge_algorithms_SchenstedOptions options = DATAMUNGE_ALGORITHMS_SCHENSTED_OPTIONS_INIT;
  datamunge_algorithms_SchenstedRun           tableaux = {0};
  CHECK_OK(datamunge_algorithms_schensted(input, 3, &options, false, &tableaux));
  CHECK(tableaux.row_count == 2 && tableaux.appends == 3);
  datamunge_algorithms_SchenstedRun_free(&tableaux);
  return check_finish();
}
