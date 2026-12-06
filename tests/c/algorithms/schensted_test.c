#include <datamunge/algorithms/schensted.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const int                             values[] = {3, 1, 2};
  datamunge_algorithms_SchenstedOptions limits   = {3, 2, 11};
  datamunge_algorithms_SchenstedRun     run      = {0};
  CHECK_OK(datamunge_algorithms_schensted(values, 3, &limits, true, &run));
  CHECK(run.comparisons == 2 && run.bumps == 1 && run.appends == 3);
  CHECK(
      run.row_count == 2 && run.row_offsets[0] == 0 && run.row_offsets[1] == 2 &&
      run.row_offsets[2] == 3);
  CHECK(run.p[0] == 1 && run.p[1] == 2 && run.p[2] == 3);
  CHECK(run.q[0] == 1 && run.q[1] == 3 && run.q[2] == 2);
  CHECK(run.step_count == 4 && run.history_size == 7);
  const datamunge_algorithms_SchenstedStep bump = run.steps[1];
  CHECK(bump.bumped && bump.input_index == 1 && bump.row == 0 && bump.column == 0);
  CHECK(bump.carried == 1 && bump.outgoing == 3 && bump.comparisons == 1);
  CHECK(run.history[bump.before] == 3 && run.history[bump.after] == 1);
  const datamunge_algorithms_SchenstedStep append = run.steps[3];
  CHECK(!append.bumped && append.before_size == 1 && append.after_size == 2);
  CHECK(run.history[append.after] == 1 && run.history[append.after + 1] == 2);

  const int*              p[]     = {run.p, run.p + 2};
  const int*              q[]     = {run.q, run.q + 2};
  const size_t            sizes[] = {2, 1};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_schensted_diagram(p, sizes, 2, q, sizes, 2, 6, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Actual P");
  CHECK_CONTAINS(svg, "Actual Q");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_schensted_diagram(p, sizes, 2, q, sizes, 2, 5, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!diagram);
  datamunge_algorithms_SchenstedRun_free(&run);

  limits.max_trace_entries = 10;
  CHECK_STATUS(
      datamunge_algorithms_schensted(values, 3, &limits, true, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK(!run.p && !run.history && !run.steps);
  CHECK_OK(datamunge_algorithms_schensted(values, 3, &limits, false, &run));
  CHECK(run.p[0] == 1 && !run.steps && !run.history);
  datamunge_algorithms_SchenstedRun_free(&run);
  limits.max_comparisons = 1;
  CHECK_STATUS(
      datamunge_algorithms_schensted(values, 3, &limits, false, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_schensted(NULL, 0, NULL, true, &run));
  CHECK(!run.row_count && !run.p && !run.steps && !run.row_offsets);
  datamunge_algorithms_SchenstedRun_free(&run);
  return check_finish();
}
