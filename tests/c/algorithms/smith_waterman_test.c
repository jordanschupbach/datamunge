/* C tests for datamunge/algorithms/smith_waterman.h. */
#include <datamunge/algorithms/smith_waterman.h>

#include <limits.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_AlignmentScoring sc = {3, -3, -2};
  datamunge_algorithms_Alignment al;
  /* Wikipedia example: TGTTACGG vs GGTTGACTA, best local score 13 (GTT-AC / GTTGAC). */
  CHECK_OK(datamunge_algorithms_smith_waterman("TGTTACGG", 8, "GGTTGACTA", 9, sc, &al));
  CHECK(al.score == 13);
  CHECK_STR(al.a_aligned, "GTT-AC");
  CHECK_STR(al.b_aligned, "GTTGAC");
  datamunge_algorithms_Alignment_free(&al);

  datamunge_algorithms_SmithWatermanOptions o = {1000000, 1000000};
  datamunge_algorithms_SmithWatermanRun r;
  CHECK_OK(datamunge_algorithms_smith_waterman_trace("TGTTACGG", 8, "GGTTGACTA", 9, sc, o, &r));
  CHECK(r.begin_a == 1 && r.end_a == 6 && r.begin_b == 1 && r.end_b == 7 && r.evaluated_cells == 72);
  CHECK(r.traceback_steps == 6 && r.traceback_count == 6 && r.traceback[0].move == 'D' && r.traceback[0].score == 13);
  CHECK(r.traceback[2].move == 'L' && r.table_rows == 9 && r.table_columns == 10 && r.table[0] == 0);
  datamunge_algorithms_SmithWatermanRun_free(&r);
  CHECK_OK(datamunge_algorithms_smith_waterman_run("TGTTACGG", 8, "GGTTGACTA", 9, sc, o, &r));
  CHECK(r.table == NULL && r.traceback == NULL && r.traceback_steps == 6);
  datamunge_algorithms_SmithWatermanRun_free(&r);
  CHECK_OK(datamunge_algorithms_smith_waterman_run("", 0, "ABC", 3, sc, o, &r));
  CHECK(r.alignment.score == 0 && r.alignment.a_size == 0 && r.evaluated_cells == 0);
  datamunge_algorithms_SmithWatermanRun_free(&r);

  o.max_trace_steps = 2;
  CHECK_STATUS(datamunge_algorithms_smith_waterman_trace("TGTTACGG", 8, "GGTTGACTA", 9, sc, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "smith waterman: trace policy");
  o.max_cells = 10;
  CHECK_STATUS(datamunge_algorithms_smith_waterman_run("TGTTACGG", 8, "GGTTGACTA", 9, sc, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "smith waterman: DP policy");
  sc.gap = 1;
  CHECK_STATUS(datamunge_algorithms_smith_waterman("A", 1, "A", 1, sc, &al), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "smith waterman: nonpositive gap");
  sc.gap = -1;
  sc.match = INT_MAX;
  CHECK_STATUS(datamunge_algorithms_smith_waterman("AA", 2, "AA", 2, sc, &al), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "smith waterman: score capacity");
  return check_finish();
}
