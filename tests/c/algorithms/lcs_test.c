/** @file lcs_test.c
 *  @brief C tests for the longest common subsequence. */
#include <datamunge/algorithms/lcs.h>
#include "../check.h"

int main(void) {
  const int a[] = {1, 2, 3, 2, 4, 1, 2}, b[] = {2, 4, 3, 1, 2, 1};
  datamunge_algorithms_LCSAnalysis r;
  CHECK_OK(datamunge_algorithms_lcs_analyze(a, 7, b, 6, &r));
  CHECK(r.length == 4 && r.work.cells == 42 && r.work.matches == 4);
  /* result is a common subsequence */
  size_t ia = 0, ib = 0;
  for (size_t k = 0; k < r.length; ++k) {
    while (ia < 7 && a[ia] != r.sequence[k]) ++ia;
    while (ib < 6 && b[ib] != r.sequence[k]) ++ib;
    CHECK(ia < 7 && ib < 6);
    ++ia;
    ++ib;
  }
  datamunge_algorithms_LCSAnalysis_free(&r);
  CHECK(r.sequence == NULL);
  CHECK_OK(datamunge_algorithms_lcs_analyze(NULL, 0, b, 6, &r));
  CHECK(r.length == 0 && r.work.cells == 0);
  datamunge_algorithms_LCSAnalysis_free(&r);

  const int x[] = {1, 2}, y[] = {2, 1};
  datamunge_algorithms_LCSTrace t;
  CHECK_OK(datamunge_algorithms_lcs_trace(x, 2, y, 2, 1000000, &t));
  CHECK(t.rows == 3 && t.cols == 3 && t.table[8] == 1);
  CHECK(t.analysis.length == 1 && t.analysis.sequence[0] == 1); /* Up preferred on ties */
  CHECK(t.step_count == 2 && t.steps[0].move == DATAMUNGE_ALGORITHMS_LCS_UP && t.steps[1].move == DATAMUNGE_ALGORITHMS_LCS_MATCH);
  CHECK(t.captured_entries == 4 + 9 + 2);
  datamunge_algorithms_LCSTrace_free(&t);
  CHECK(t.table == NULL);
  CHECK_STATUS(datamunge_algorithms_lcs_trace(x, 2, y, 2, 16, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LCS complete conservative capture quota");
  CHECK_OK(datamunge_algorithms_lcs_trace(x, 2, y, 2, 17, &t));
  datamunge_algorithms_LCSTrace_free(&t);
  datamunge_algorithms_LCSTrace_free(NULL);
  datamunge_algorithms_LCSAnalysis_free(NULL);
  return check_finish();
}
