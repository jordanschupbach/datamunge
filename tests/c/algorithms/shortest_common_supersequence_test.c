/** @file shortest_common_supersequence_test.c
 *  @brief The C shortest common supersequence: lengths, subsequence property, traces and policies. */
#include <datamunge/algorithms/shortest_common_supersequence.h>

#include "../check.h"

static int is_subsequence(const int* s, size_t n, const int* t, size_t m) {
  size_t i = 0;
  for (size_t j = 0; j < m && i < n; ++j)
    if (t[j] == s[i]) ++i;
  return i == n;
}

int main(void) {
  /* "AGGTAB" / "GXTXAYB": SCS length 9, LCS 4. */
  const int a[6] = {'A', 'G', 'G', 'T', 'A', 'B'};
  const int b[7] = {'G', 'X', 'T', 'X', 'A', 'Y', 'B'};
  datamunge_algorithms_SCSRun r;
  CHECK_OK(datamunge_algorithms_shortest_common_supersequence_run(a, 6, b, 7, datamunge_algorithms_SCSOptions_default(), 1, &r));
  CHECK(r.lcs_length == 4 && r.sequence_size == 9);
  CHECK(is_subsequence(a, 6, r.sequence, r.sequence_size) && is_subsequence(b, 7, r.sequence, r.sequence_size));
  CHECK(r.table_rows == 7 && r.table_cols == 8 && r.table[6 * 8 + 7] == 4 && r.table[0] == 0);
  CHECK(r.steps_size == 9 && r.steps[0].first_size == 6 && r.steps[0].second_size == 7);
  CHECK(r.steps[0].choice == DATAMUNGE_ALGORITHMS_SCS_SHARED && r.steps[0].value == 'B');
  CHECK(r.equality_tests >= 42);
  datamunge_algorithms_SCSRun_free(&r);
  datamunge_algorithms_SCSRun_free(NULL);

  CHECK_OK(datamunge_algorithms_shortest_common_supersequence_run(a, 6, NULL, 0, datamunge_algorithms_SCSOptions_default(), 0, &r));
  CHECK(r.sequence_size == 6 && r.sequence[0] == 'A' && r.lcs_length == 0 && r.table == NULL && r.steps == NULL);
  datamunge_algorithms_SCSRun_free(&r);
  CHECK_OK(datamunge_algorithms_shortest_common_supersequence_run(NULL, 0, NULL, 0, datamunge_algorithms_SCSOptions_default(), 1, &r));
  CHECK(r.sequence_size == 0 && r.table_rows == 1);
  datamunge_algorithms_SCSRun_free(&r);

  datamunge_algorithms_SCSOptions o = {5, 0, 0};
  CHECK_STATUS(datamunge_algorithms_shortest_common_supersequence_run(a, 6, b, 7, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SCS: input/table capacity");
  o.max_length = 0;
  o.max_cells = 55;
  CHECK_STATUS(datamunge_algorithms_shortest_common_supersequence_run(a, 6, b, 7, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SCS: intrinsic table policy");
  o.max_cells = 0;
  o.max_trace_entries = 70;
  CHECK_STATUS(datamunge_algorithms_shortest_common_supersequence_run(a, 6, b, 7, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SCS: history policy");
  return check_finish();
}
