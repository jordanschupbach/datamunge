#include <datamunge/algorithms/hungarian.h>
#include <datamunge/algorithms/hungarian_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_cmat_f64 example = datamunge_algorithms_assignment_example_costs();
  CHECK(example.rows == 3 && example.cols == 3 && datamunge_cmat_f64_get(example, 2, 2) == 1);
  double* work = NULL;
  CHECK_STATUS(
      datamunge_algorithms_assignment_work_costs(3, false, 8, &work), DATAMUNGE_LENGTH_ERROR);
  CHECK(!work);
  CHECK_OK(datamunge_algorithms_assignment_work_costs(3, false, 9, &work));
  CHECK(work[0] == 0 && work[1] == 1 && work[4] == 0);
  datamunge_free(work);
  CHECK_OK(datamunge_algorithms_assignment_work_costs(3, true, 9, &work));
  CHECK(work[1] == 0 && work[4] == 0);
  datamunge_free(work);

  const double*                      raw[]   = {example.data, example.data + 3, example.data + 6};
  const size_t                       sizes[] = {3, 3, 3};
  const datamunge_cvec_f64           rows[]  = {{raw[0], 3, 1}, {raw[1], 3, 1}, {raw[2], 3, 1}};
  datamunge_algorithms_AssignmentRun run     = {0};
  CHECK_OK(datamunge_algorithms_hungarian_run(
      raw, sizes, 3, (datamunge_algorithms_AssignmentOptions){0}, &run));
  datamunge_algorithms_AssignmentCandidate candidate = {
      {run.assignment, 3, 1}, {run.row_potentials, 3, 1}, {run.column_potentials, 3, 1}, 400};
  datamunge_algorithms_AssignmentDiagnostics diagnostics;
  CHECK_OK(datamunge_algorithms_assignment_diagnostics(rows, 3, candidate, &diagnostics));
  CHECK(diagnostics.primal == 9 && diagnostics.dual == 9 && diagnostics.gap == 0);
  CHECK(diagnostics.minimum_slack == 0 && diagnostics.maximum_matched_residual == 0);
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_assignment_diagram(rows, 3, candidate, 2, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_assignment_diagram(rows, 3, candidate, 3, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "cost 2");
  CHECK_CONTAINS(svg, "cost 6");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  const size_t duplicate[] = {0, 0, 1};
  candidate.assignment     = datamunge_cvec_sz_of(duplicate, 3);
  CHECK_STATUS(
      datamunge_algorithms_assignment_diagnostics(rows, 3, candidate, &diagnostics),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "assignment diagnostic permutation");
  datamunge_algorithms_AssignmentRun_free(&run);
  return check_finish();
}
