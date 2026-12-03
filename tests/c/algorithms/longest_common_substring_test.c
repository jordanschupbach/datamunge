/* C tests for datamunge/algorithms/longest_common_substring.h. */
#include "../check.h"

#include <datamunge/algorithms/longest_common_substring.h>

int main(void) {
  int a[6], b[6];
  datamunge_algorithms_lcsubstring_bytes("xabcdy", 6, a);
  datamunge_algorithms_lcsubstring_bytes("zzbcdq", 6, b);
  CHECK(a[0] == 'x' && b[5] == 'q');
  int hi[1];
  datamunge_algorithms_lcsubstring_bytes("\xff", 1, hi);
  CHECK(hi[0] == 255);

  datamunge_algorithms_LCSubstringAnalysis r;
  CHECK_OK(datamunge_algorithms_lcsubstring_analyze(a, 6, b, 6, &r));
  CHECK(r.length == 3 && r.a_start == 2 && r.b_start == 2);
  CHECK(r.sequence[0] == 'b' && r.sequence[2] == 'd');
  CHECK(r.work.cells == 36 && r.work.matches + r.work.resets == 36 && r.work.records == 3);
  datamunge_algorithms_LCSubstringAnalysis_free(&r);

  CHECK_OK(datamunge_algorithms_lcsubstring_analyze(a, 6, NULL, 0, &r));
  CHECK(r.length == 0 && r.a_start == 0 && r.work.cells == 0);
  datamunge_algorithms_LCSubstringAnalysis_free(&r);

  /* Ties keep the first row-major occurrence. */
  const int x[] = {1, 2, 9, 3, 4}, y[] = {3, 4, 0, 1, 2};
  CHECK_OK(datamunge_algorithms_lcsubstring_analyze(x, 5, y, 5, &r));
  CHECK(r.length == 2 && r.a_start == 0 && r.b_start == 3);
  datamunge_algorithms_LCSubstringAnalysis_free(&r);

  datamunge_algorithms_LCSubstringTrace t;
  CHECK_OK(datamunge_algorithms_lcsubstring_trace(x, 5, y, 5, 0, &t));
  CHECK(t.row_count == 6 && t.row_size == 6 && t.cell_count == 25);
  CHECK(t.captured_entries == 10 + 36 + 25);
  CHECK(t.rows[1 * 6 + 4] == 1 && t.rows[2 * 6 + 5] == 2);
  CHECK(t.cells[0].i == 1 && t.cells[0].j == 1 && !t.cells[0].equal);
  CHECK(t.analysis.length == 2);
  datamunge_algorithms_LCSubstringTrace_free(&t);
  CHECK_OK(datamunge_algorithms_lcsubstring_trace(x, 5, y, 5, 71, &t));
  datamunge_algorithms_LCSubstringTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lcsubstring_trace(x, 5, y, 5, 70, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LCSubstring: complete trace quota");
  CHECK(t.rows == NULL);
  return check_finish();
}
