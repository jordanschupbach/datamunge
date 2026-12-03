/** @file davis_putnam_test.c
 *  @brief The C Davis-Putnam kernel: verdicts, rules, traces, grid formula and errors. */
#include <datamunge/algorithms/davis_putnam.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  bool sat = false;
  size_t off_sat[] = {0, 2, 4};
  int lit_sat[] = {1, 2, -1, 3};
  datamunge_algorithms_DpFormula f = {2, off_sat, lit_sat};
  CHECK_OK(datamunge_algorithms_davis_putnam(3, &f, &sat));
  CHECK(sat);
  size_t off_unsat[] = {0, 1, 2};
  int lit_unsat[] = {1, -1};
  datamunge_algorithms_DpFormula g = {2, off_unsat, lit_unsat};
  CHECK_OK(datamunge_algorithms_davis_putnam(1, &g, &sat));
  CHECK(!sat);

  datamunge_algorithms_DpTrace t;
  CHECK_OK(datamunge_algorithms_davis_putnam_trace(1, &g, 0, 0, 0, &t));
  CHECK(!t.satisfiable && t.step_count == 1 && t.steps[0].rule == DATAMUNGE_ALGORITHMS_DP_UNIT);
  CHECK(t.steps[0].literal == -1 && t.steps[0].after.clause_count == 1 && t.steps[0].after.offsets[1] == 0);
  CHECK(t.initial.clause_count == 2 && t.initial.literals[0] == -1);
  datamunge_algorithms_DpTrace_free(&t);
  CHECK(t.steps == NULL);

  datamunge_algorithms_DpFormula grid;
  CHECK_OK(datamunge_algorithms_davis_putnam_grid_formula(2, 0, &grid));
  CHECK(grid.clause_count == 6 && grid.offsets[6] == 12 && grid.literals[4] == 1 && grid.literals[5] == 3);
  CHECK_OK(datamunge_algorithms_davis_putnam_trace(5, &grid, 0, 0, 0, &t));
  CHECK(!t.satisfiable && t.work.resolution_steps == 3 && t.step_count == 5 && t.steps[0].rule == DATAMUNGE_ALGORITHMS_DP_RESOLUTION);
  CHECK(t.steps[0].literal == 1 && t.steps[0].pairs == 4 && t.work.resolution_pairs == 10);
  datamunge_algorithms_DpTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_davis_putnam_trace(5, &grid, 0, 3, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Davis-Putnam resource limit");
  datamunge_algorithms_DpFormula_free(&grid);

  CHECK_STATUS(datamunge_algorithms_davis_putnam_grid_formula(0, 0, &grid), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Davis-Putnam grid order must be positive");
  CHECK_STATUS(datamunge_algorithms_davis_putnam(-1, &f, &sat), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Davis-Putnam negative variable bound");
  CHECK_STATUS(datamunge_algorithms_davis_putnam(2, &f, &sat), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Davis-Putnam literal outside domain");
  size_t off_empty[] = {0};
  datamunge_algorithms_DpFormula e = {0, off_empty, NULL};
  CHECK_OK(datamunge_algorithms_davis_putnam(0, &e, &sat));
  CHECK(sat);
  return check_finish();
}
