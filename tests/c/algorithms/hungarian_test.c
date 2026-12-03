/* C tests for datamunge/algorithms/hungarian.h */
#include "../check.h"
#include <datamunge/algorithms/hungarian.h>

int main(void) {
  /* classic 3x3: optimum 0->1, 1->0, 2->2 with cost 1 + 2 + 2 = 5 */
  const double m[3][3] = {{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
  const double* rows[3] = {m[0], m[1], m[2]};
  const size_t sizes[3] = {3, 3, 3};
  const size_t ragged[3] = {3, 2, 3};
  const double nanrow[3] = {1, NAN, 1};
  datamunge_algorithms_AssignmentOptions none = {0, 0};
  datamunge_algorithms_AssignmentOptions few = {0, 20};
  datamunge_algorithms_AssignmentRun r;
  datamunge_algorithms_AssignmentTrace t;
  size_t i;
  double dual = 0;
  CHECK_OK(datamunge_algorithms_hungarian_run(rows, sizes, 3, none, &r));
  CHECK(r.n == 3 && r.cost == 5.0);
  CHECK(r.assignment[0] == 1 && r.assignment[1] == 0 && r.assignment[2] == 2);
  for (i = 0; i < 3; ++i) dual += r.row_potentials[i] + r.column_potentials[i];
  CHECK(dual == 5.0); /* strong duality */
  CHECK(r.work.reprices >= 3 && r.work.path_writes >= 3);
  datamunge_algorithms_AssignmentRun_free(&r);
  CHECK_OK(datamunge_algorithms_hungarian_trace(rows, sizes, 3, none, &t));
  CHECK(t.event_count == t.run.work.reprices + 3);
  CHECK(t.events[t.event_count - 1].kind == DATAMUNGE_ALGORITHMS_ASSIGNMENT_AUGMENT);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_ASSIGNMENT_REPRICE && t.events[0].introduced_row == 0);
  CHECK(t.event_column_to_row[0] == DATAMUNGE_ALGORITHMS_ASSIGNMENT_UNMATCHED);
  datamunge_algorithms_AssignmentTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_hungarian_trace(rows, sizes, 3, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hungarian complete history cap");
  CHECK_STATUS(datamunge_algorithms_hungarian_run(rows, sizes, 0, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hungarian: nonempty cost matrix required");
  CHECK_STATUS(datamunge_algorithms_hungarian_run(rows, ragged, 3, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hungarian: square cost matrix required");
  rows[1] = nanrow;
  CHECK_STATUS(datamunge_algorithms_hungarian_run(rows, sizes, 3, none, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hungarian: finite costs required");
  few.max_input_cells = 8;
  CHECK_STATUS(datamunge_algorithms_hungarian_run(rows, sizes, 3, few, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hungarian complete input cap");
  {
    const double big[2][2] = {{1.7e308, -1.7e308}, {-1.7e308, 1.7e308}};
    const double* brows[2] = {big[0], big[1]};
    const size_t bs[2] = {2, 2};
    CHECK_STATUS(datamunge_algorithms_hungarian_run(brows, bs, 2, none, &r), DATAMUNGE_OVERFLOW);
  }
  return check_finish();
}
