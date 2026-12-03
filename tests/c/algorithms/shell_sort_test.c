/** @file shell_sort_test.c
 *  @brief The C Shell/insertion sort: gap sequence, exact counts, histories, study arrays and policies. */
#include <datamunge/algorithms/shell_sort.h>

#include "../check.h"

int main(void) {
  int v[8] = {8, 7, 6, 5, 4, 3, 2, 1};
  datamunge_algorithms_ShellSortRun r;
  CHECK_OK(datamunge_algorithms_shell_sort_run(v, 8, datamunge_algorithms_ShellSortOptions_default(), 1, 0, &r));
  int ok = 1;
  for (int i = 0; i < 8; ++i) ok &= v[i] == i + 1;
  CHECK(ok);
  CHECK(r.passes_size == 3 && r.passes[0].gap == 4 && r.passes[1].gap == 2 && r.passes[2].gap == 1);
  CHECK(r.passes[0].comparisons == 4 && r.passes[0].shifts == 4);
  CHECK(r.afters[0] == 4 && r.afters[4] == 8); /* after gap 4: 4 3 2 1 8 7 6 5 */
  CHECK(r.comparisons == r.passes[0].comparisons + r.passes[1].comparisons + r.passes[2].comparisons);
  datamunge_algorithms_ShellSortRun_free(&r);
  datamunge_algorithms_ShellSortRun_free(NULL);

  /* Insertion sort of a reversed array: n(n-1)/2 shifts and comparisons. */
  int w[6] = {6, 5, 4, 3, 2, 1};
  CHECK_OK(datamunge_algorithms_shell_sort_run(w, 6, datamunge_algorithms_ShellSortOptions_default(), 0, 1, &r));
  CHECK(r.shifts == 15 && r.comparisons == 15 && w[0] == 1 && w[5] == 6 && r.passes == NULL);
  datamunge_algorithms_ShellSortRun_free(&r);
  int one[1] = {1};
  CHECK_OK(datamunge_algorithms_shell_sort_run(one, 1, datamunge_algorithms_ShellSortOptions_default(), 1, 1, &r));
  CHECK(r.passes_size == 0 && r.comparisons == 0);
  datamunge_algorithms_ShellSortRun_free(&r);

  int ex[DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_TOTAL];
  datamunge_algorithms_shell_sort_example_arrays(ex);
  long long sum = 0;
  for (int i = 0; i < 400; ++i) sum += ex[DATAMUNGE_ALGORITHMS_SHELL_SORT_EXAMPLE_TOTAL - 400 + i];
  CHECK(sum == 400LL * 399 / 2);
  CHECK_OK(datamunge_algorithms_shell_sort_run(ex, 10, datamunge_algorithms_ShellSortOptions_default(), 0, 0, &r));
  ok = 1;
  for (int i = 0; i < 10; ++i) ok &= ex[i] == i;
  CHECK(ok);
  datamunge_algorithms_ShellSortRun_free(&r);

  datamunge_algorithms_ShellSortOptions o = {7, 0, 0};
  CHECK_STATUS(datamunge_algorithms_shell_sort_run(v, 8, o, 0, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shell: keys");
  o.max_keys = 0;
  o.max_comparisons = 3;
  CHECK_STATUS(datamunge_algorithms_shell_sort_run(w, 6, o, 0, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shell: comparisons");
  o.max_comparisons = 0;
  o.max_history_values = 10;
  CHECK_STATUS(datamunge_algorithms_shell_sort_run(v, 8, o, 1, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shell: history");
  return check_finish();
}
