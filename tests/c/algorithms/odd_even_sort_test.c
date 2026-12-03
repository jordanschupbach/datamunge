/** @file odd_even_sort_test.c
 *  @brief C tests for odd-even transposition sort. */
#include <datamunge/algorithms/odd_even_sort.h>

#include "../check.h"

int main(void) {
  int a[7];
  size_t ids[7];
  datamunge_algorithms_odd_even_sort_demo_input(a);
  CHECK(a[0] == 5 && a[6] == 7);
  datamunge_algorithms_OddEvenSortWork w;
  CHECK_OK(datamunge_algorithms_odd_even_sort(a, 7, ids, &w));
  const int want[7] = {1, 2, 3, 5, 7, 8, 9};
  for (int i = 0; i < 7; ++i) CHECK(a[i] == want[i]);
  CHECK(ids[0] == 3 && ids[6] == 4);
  CHECK(w.phases == 2 * w.rounds && w.comparisons == 6 * w.rounds);
  int st[5] = {2, 1, 2, 1, 2};
  size_t sid[5];
  CHECK_OK(datamunge_algorithms_odd_even_sort(st, 5, sid, NULL));
  CHECK(sid[0] == 1 && sid[1] == 3 && sid[2] == 0 && sid[3] == 2 && sid[4] == 4); /* stable */
  CHECK_OK(datamunge_algorithms_odd_even_sort(NULL, 0, NULL, &w));
  CHECK(w.rounds == 1 && w.phases == 2 && w.comparisons == 0);
  datamunge_algorithms_odd_even_sort_demo_input(a);
  datamunge_algorithms_OddEvenSortTrace t;
  CHECK_OK(datamunge_algorithms_odd_even_sort_trace(a, 7, ids, &w, 0, &t));
  CHECK(t.comparison_count == w.comparisons && t.phase_count == w.phases);
  CHECK(t.captured_entries == 21 + w.comparisons + w.phases * 15);
  CHECK(t.phase_values[(t.phase_count - 1) * 7] == 1);
  CHECK(t.phases[0].odd && !t.phases[1].odd);
  datamunge_algorithms_OddEvenSortTrace_free(&t);
  datamunge_algorithms_odd_even_sort_demo_input(a);
  CHECK_STATUS(datamunge_algorithms_odd_even_sort_trace(a, 7, ids, &w, 30, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "odd-even capture quota");
  CHECK(t.comparisons == NULL && t.phase_count == 0);
  return check_finish();
}
