/** @file distance_transform_test.c
 *  @brief C tests for geometry/distance_transform.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/distance_transform.h>
#include <math.h>

/** @brief Exercise both label modes and allow a caller to stop label generation. */
static datamunge_status format_distance(
    double value, int precision, bool fixed, datamunge_text_buffer* label, void* user) {
  if (!user)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "formatter declined label");
  ++*(size_t*)user;
  datamunge_text_appendf(label, "%s-%d-%d", fixed ? "cell" : "legend", precision, (int)value);
  return DATAMUNGE_OK;
}

int main(void) {
  /* One site at index 2: squared distances (q-2)^2. */
  const double f[5] = {INFINITY, INFINITY, 0, INFINITY, INFINITY};
  double out[5];
  CHECK_OK(datamunge_geometry_squared_distance_transform_1d(f, 5, out));
  CHECK(out[0] == 4 && out[1] == 1 && out[2] == 0 && out[4] == 4);
  const double g[4] = {3, 0, 5, 1};
  CHECK_OK(datamunge_geometry_squared_distance_transform_1d(g, 4, out));
  CHECK(out[0] == 1 && out[1] == 0 && out[2] == 1 && out[3] == 1);
  const double bad[2] = {0, -INFINITY};
  CHECK_STATUS(datamunge_geometry_squared_distance_transform_1d(bad, 2, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance transform: NaN/negative infinity cost");

  datamunge_geometry_SquaredDistanceTrace t;
  CHECK_OK(datamunge_geometry_squared_distance_transform_1d_trace(g, 4, 0, &t));
  CHECK(t.n == 4 && t.nearest_index[0] == 1 && t.nearest_index[3] == 3);
  CHECK(t.n_breakpoints == t.n_sites + 1 && isinf(t.breakpoints[0]) && t.breakpoints[0] < 0);
  CHECK(t.work.finite_candidates == 4 && t.work.envelope_pushes == 4 && t.work.evaluations == 4);
  CHECK(t.n_comparisons == t.work.intersections);
  datamunge_geometry_SquaredDistanceTrace_free(&t);
  CHECK_STATUS(datamunge_geometry_squared_distance_transform_1d_trace(g, 4, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "distance transform: sample cap");
  CHECK_OK(datamunge_geometry_squared_distance_transform_1d_trace(f, 0, 0, &t));
  CHECK(t.n == 0 && t.n_breakpoints == 0);
  datamunge_geometry_SquaredDistanceTrace_free(&t);

  /* 3x3 grid with a centre site. */
  const uint8_t r0[3] = {0, 0, 0}, r1[3] = {0, 1, 0};
  datamunge_cvec_u8 grid[3] = {datamunge_cvec_u8_of(r0, 3), datamunge_cvec_u8_of(r1, 3), datamunge_cvec_u8_of(r0, 3)};
  datamunge_geometry_DistanceTransformTrace d;
  CHECK_OK(datamunge_geometry_euclidean_distance_transform(grid, 3, DATAMUNGE_GEOMETRY_DT_TRACE, 0, &d));
  CHECK(d.rows == 3 && d.columns == 3 && d.squared_distance[0] == 2 && d.squared_distance[1] == 1 &&
        d.squared_distance[4] == 0);
  CHECK_NEAR(d.distance[8], sqrt(2.0), 0);
  CHECK(d.nearest_row[0] == 1 && d.nearest_column[0] == 1 && d.column_squared[0] == INFINITY &&
        d.column_squared[1] == 1);
  CHECK(d.work.lines == 6);
  datamunge_geometry_DistanceTransformTrace_free(&d);
  CHECK_OK(datamunge_geometry_euclidean_distance_transform(grid, 3, DATAMUNGE_GEOMETRY_DT_DISTANCE, 0, &d));
  CHECK(d.nearest_row == NULL && d.column_squared == NULL && d.distance[4] == 0);
  datamunge_geometry_DistanceTransformTrace_free(&d);
  CHECK_STATUS(datamunge_geometry_euclidean_distance_transform(grid, 3, DATAMUNGE_GEOMETRY_DT_TRACE, 8, &d),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "distance transform: complete shape/capacity limit");
  grid[2] = datamunge_cvec_u8_of(r0, 2);
  CHECK_STATUS(datamunge_geometry_euclidean_distance_transform(grid, 3, DATAMUNGE_GEOMETRY_DT_DISTANCE, 0, &d),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "distance transform: ragged grid");

  uint8_t* sg = NULL;
  const size_t sites[4] = {0, 1, 2, 2};
  CHECK_OK(datamunge_geometry_distance_site_grid(3, 3, sites, 2, 0, &sg));
  CHECK(sg && sg[1] == 1 && sg[8] == 1 && sg[0] == 0);
  datamunge_free(sg);
  CHECK_STATUS(datamunge_geometry_distance_site_grid(2, 3, sites, 2, 0, &sg), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "site grid: site outside shape");

  {
    const double d0[2] = {0, 1}, d1[2] = {1, INFINITY};
    datamunge_cvec_f64 field[2] = {datamunge_cvec_f64_of(d0, 2), datamunge_cvec_f64_of(d1, 2)};
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_geometry_plot_distance_field(&b, field, 2, true, 4096));
    datamunge_plot_RPlot_view(rp, &v);
    /* 4 cells + 2 labels (the two ones) + site points */
    CHECK(v.n_series == 7 && v.n_legend == 3 && v.n_y_tick_labels == 2 && !v.settings->show_grid);
    CHECK(v.series[2].label.size == 3 && v.series[2].label.data[0] == '1');
    CHECK(v.series[5].color.r == 220);
    datamunge_plot_RPlot_free(rp);
  }
  {
    const double distances[] = {1, -1, 0};
    const datamunge_cvec_f64 row = {distances + 2, 2, -2};
    datamunge_plot_RPlot* rp = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    size_t calls = 0;
    CHECK_OK(datamunge_geometry_plot_distance_field_with_formatter(
        &b, &row, 1, true, 0, format_distance, &calls));
    CHECK(calls == 2);
    datamunge_plot_PlotView view;
    datamunge_plot_RPlot_view(rp, &view);
    CHECK(view.series[2].label.size == 8);
    CHECK_STR(view.series[2].label.data, "cell-1-1");
    CHECK_STATUS(datamunge_geometry_plot_distance_field_with_formatter(
        &b, &row, 1, true, 0, format_distance, NULL), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "formatter declined label");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
