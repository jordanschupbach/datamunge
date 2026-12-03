/** @file dtw_test.c
 *  @brief C tests for geometry/dtw.h. */
#include "../check.h"

#include <datamunge/base/status.h>
#include <datamunge/geometry/dtw.h>
#include <math.h>

int main(void) {
  size_t e = 0;
  CHECK_OK(datamunge_geometry_dtw_trace_entries(2, 3, &e));
  CHECK(e == 2 + 3 + 12);
  CHECK_STATUS(datamunge_geometry_dtw_trace_entries(0, 3, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DTW inputs must be nonempty");
  CHECK_STATUS(datamunge_geometry_dtw_trace_entries((size_t)1 << 32, 3, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DTW index or product bounds exceeded");

  const double a[4] = {0, 1, 2, 3}, b[5] = {0, 1, 1, 2, 3};
  datamunge_geometry_DTWComputation c;
  CHECK_OK(datamunge_geometry_dynamic_time_warping_work(a, 4, b, 5, &c));
  CHECK(c.result.distance == 0 && c.result.length == 5);
  CHECK(c.result.path_a[2] == 1 && c.result.path_b[2] == 2 && c.result.path_a[4] == 3);
  CHECK(c.work.cells == 20 && c.work.predecessor_reads == 60 && c.work.traceback_steps == 5);
  double cost = -1;
  CHECK_OK(datamunge_geometry_dtw_path_cost(a, 4, b, 5, c.result.path_a, c.result.length, c.result.path_b,
                                            c.result.length, &cost));
  CHECK(cost == 0);
  datamunge_geometry_DTWComputation_free(&c);
  CHECK(c.result.path_a == NULL);

  datamunge_geometry_DTWTrace t;
  CHECK_OK(datamunge_geometry_dynamic_time_warping_trace(a, 4, b, 5, 0, &t));
  CHECK(t.cells == 20 && t.captured_entries == 49 && t.predecessors[0] == DATAMUNGE_GEOMETRY_DTW_ORIGIN);
  CHECK(t.cumulative[19] == 0 && t.cumulative[4] == 7); /* row 0: |0-b|: 0,1,2,4,7 */
  datamunge_geometry_DTWTrace_free(&t);
  CHECK_STATUS(datamunge_geometry_dynamic_time_warping_trace(a, 4, b, 5, 48, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DTW complete capture cap exceeded");

  const double huge[2] = {1.7e308, -1.7e308}, small[2] = {-1.7e308, 1.7e308};
  CHECK_STATUS(datamunge_geometry_dynamic_time_warping_work(huge, 2, small, 2, &c), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "DTW optimal cost exceeds finite double range");
  const double bad[1] = {NAN};
  CHECK_STATUS(datamunge_geometry_dynamic_time_warping_work(bad, 1, a, 4, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DTW inputs must be finite");

  const int pa[3] = {0, 2, 3}, pb[3] = {0, 1, 4};
  CHECK_STATUS(datamunge_geometry_dtw_path_cost(a, 4, b, 5, pa, 3, pb, 3, &cost), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DTW witness step must advance one or both axes by one");

  {
    const int qa[5] = {0, 1, 1, 2, 3}, qb[5] = {0, 1, 2, 3, 4};
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder pbld = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_geometry_plot_dtw_alignment(&pbld, a, 4, b, 5, 0, qa, 5, qb, 5, 1.6, 4096));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 3 && v.n_legend == 3 && v.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
    CHECK(v.series[1].y[0] == 1.6 && v.series[2].y[0] == -1.6);
    CHECK_STATUS(datamunge_geometry_plot_dtw_alignment(&pbld, a, 4, b, 5, 1, qa, 5, qb, 5, 1.6, 4096),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_geometry_plot_dtw_alignment(&pbld, a, 4, b, 5, 0, qa, 5, qb, 5, 1.6, 4),
                 DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "DTW complete drawing pair cap exceeded");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
