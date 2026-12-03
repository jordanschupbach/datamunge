/* C tests for datamunge/algorithms/needleman_wunsch.h. */
#include <datamunge/algorithms/needleman_wunsch.h>

#include <limits.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_AlignmentScoring sc = {1, -1, -1};
  datamunge_algorithms_Alignment al;
  /* Wikipedia example: GATTACA vs GCATGCU scores 0. */
  CHECK_OK(datamunge_algorithms_needleman_wunsch("GATTACA", 7, "GCATGCU", 7, sc, &al));
  CHECK(al.score == 0 && al.a_size == al.b_size && al.a_size >= 7);
  datamunge_algorithms_Alignment_free(&al);
  sc = datamunge_algorithms_AlignmentScoring_default();
  CHECK_OK(datamunge_algorithms_needleman_wunsch("AC", 2, "A", 1, sc, &al));
  CHECK(al.score == 0);
  CHECK_STR(al.a_aligned, "AC");
  CHECK_STR(al.b_aligned, "A-");
  datamunge_algorithms_Alignment_free(&al);

  datamunge_algorithms_NeedlemanWunschOptions o = {1000000, 1000000};
  datamunge_algorithms_NeedlemanWunschRun r;
  CHECK_OK(datamunge_algorithms_needleman_wunsch_run("AC", 2, "A", 1, sc, o, &r));
  CHECK(r.rows == 3 && r.columns == 2 && r.cells == 6 && r.scores[0] == 0 && r.scores[1] == -2 && r.scores[5] == 0);
  CHECK(r.boundary_assignments == 5 && r.interior_cells == 2 && r.traceback_steps == 2);
  CHECK(r.diagonal_steps == 1 && r.up_steps == 1 && r.left_steps == 0);
  datamunge_algorithms_NeedlemanWunschRun_free(&r);
  CHECK(r.scores == NULL);

  datamunge_algorithms_NeedlemanWunschTrace t;
  CHECK_OK(datamunge_algorithms_needleman_wunsch_trace("AC", 2, "A", 1, sc, o, &t));
  CHECK(t.cell_count == 2 && t.cells[0].score == 2 && t.cells[0].chosen == DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_DIAGONAL);
  CHECK(t.traceback_count == 2 && t.traceback[0].move == DATAMUNGE_ALGORITHMS_NEEDLEMAN_WUNSCH_UP && t.traceback[0].a == 'C');
  CHECK(t.captured_entries == 3 + 3 + 3 + 6 + 2 + 6);
  CHECK_STR(t.a, "AC");
  datamunge_algorithms_NeedlemanWunschTrace_free(&t);
  o.max_trace_entries = 20;
  CHECK_STATUS(datamunge_algorithms_needleman_wunsch_trace("AC", 2, "A", 1, sc, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Needleman-Wunsch: capture quota exceeded");
  o.max_cells = 5;
  CHECK_STATUS(datamunge_algorithms_needleman_wunsch_run("AC", 2, "A", 1, sc, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Needleman-Wunsch: complete cell cap exceeded");
  CHECK_STATUS(datamunge_algorithms_needleman_wunsch("-", 1, "A", 1, sc, &al), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Needleman-Wunsch: input '-' reserved for inserted gaps");
  sc.gap = INT_MIN;
  CHECK_STATUS(datamunge_algorithms_needleman_wunsch("A", 1, "A", 1, sc, &al), DATAMUNGE_OVERFLOW);

  CHECK_STR(datamunge_algorithms_needleman_wunsch_move_name(1), "up");
  CHECK_STR(datamunge_algorithms_needleman_wunsch_move_name(9), "unknown");
  const char* const* first = NULL;
  const char* const* second = NULL;
  CHECK(datamunge_algorithms_needleman_wunsch_demo_pairs(&first, &second) == 3);
  CHECK_STR(first[1], "HELLO");
  CHECK_STR(second[2], "ALIGNMENT");
  return check_finish();
}
