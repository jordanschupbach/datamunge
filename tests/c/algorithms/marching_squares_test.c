/* C tests for datamunge/algorithms/marching_squares.h. */
#include "../check.h"

#include <datamunge/algorithms/marching_squares.h>
#include <float.h>
#include <math.h>

int main(void) {
  /* Single cell with one corner above: case 1, one segment from the left edge to the top edge. */
  const double cell[4] = {1, 0, 0, 0};
  datamunge_algorithms_MarchingSquaresAnalysis a;
  CHECK_OK(datamunge_algorithms_marching_squares_analyze(cell, 2, 2, .5, DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED, &a));
  CHECK(a.segment_count == 1 && a.work.cells == 1 && a.work.classifications == 4 && a.work.interpolations == 2);
  CHECK(a.segments[0].v[0] == 0 && a.segments[0].v[1] == .5 && a.segments[0].v[2] == .5 && a.segments[0].v[3] == 0);
  datamunge_algorithms_MarchingSquaresAnalysis_free(&a);

  /* Saddle: the rule picks the pairing. */
  const double saddle[4] = {1, 0, 0, 1}; /* row-major: corners 0 and 2 above, case 5 */
  CHECK_OK(datamunge_algorithms_marching_squares_analyze(saddle, 2, 2, .5, DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED, &a));
  CHECK(a.segment_count == 2 && a.work.saddle_cells == 1 && a.segments[0].v[0] == 0);
  datamunge_algorithms_MarchingSquaresAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_marching_squares_analyze(saddle, 2, 2, .5, DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_CONNECTED, &a));
  CHECK(a.segment_count == 2 && a.segments[0].v[0] == .5 && a.segments[0].v[1] == 0);
  datamunge_algorithms_MarchingSquaresAnalysis_free(&a);

  /* Overflowing differences use common scaling. */
  datamunge_algorithms_MarchingSquaresTrace t;
  const double huge[4] = {DBL_MAX, -DBL_MAX, -DBL_MAX, -DBL_MAX};
  CHECK_OK(datamunge_algorithms_marching_squares_trace(huge, 2, 2, 0, 0, 0, &t));
  CHECK(t.crossing_count == 2 && t.crossings[0].scaled && t.crossings[0].fraction == .5);
  CHECK(t.cell_count == 1 && t.cells[0].case_index == 1 && t.captured_entries == 4 + 2 + 1 + 1);
  datamunge_algorithms_MarchingSquaresTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_marching_squares_trace(huge, 2, 2, 0, 0, 7, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Marching squares: capture quota");

  const double bad[4] = {0, NAN, 0, 0};
  CHECK_STATUS(datamunge_algorithms_marching_squares_analyze(bad, 2, 2, 0, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Marching squares: nonfinite sample");
  CHECK_STATUS(datamunge_algorithms_marching_squares_analyze(cell, 2, 2, 0, 7, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(a.segments == NULL);

  datamunge_algorithms_MarchingRadialStudy s;
  CHECK_OK(datamunge_algorithms_marching_radial_study(21, 6, &s));
  CHECK(s.size == 21 && s.contour.segment_count > 0 && s.maximum_midpoint_error < .2);
  CHECK(s.mean_midpoint_error <= s.maximum_midpoint_error);
  datamunge_algorithms_MarchingRadialStudy_free(&s);
  CHECK_STATUS(datamunge_algorithms_marching_radial_study(5, -1, &s), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
