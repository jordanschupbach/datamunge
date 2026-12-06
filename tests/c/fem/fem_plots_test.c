/* C tests for fem/fem_plots.h. */
#include <datamunge/fem/fem_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_status one(void* user, double x, double y, double* out) {
  (void)x, (void)y;
  ++*(int*)user;
  *out = 1.0;
  return DATAMUNGE_OK;
}

static datamunge_status fail(void* user, double x, double y, double* out) {
  (void)user, (void)x, (void)y, (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no exact solution");
}

int main(void) {
  const datamunge_fem_PlotLayout2D two = datamunge_fem_plot_fem_2d_layout(0);
  const datamunge_fem_PlotLayout2D three = datamunge_fem_plot_fem_2d_layout(1);
  CHECK(two.columns == 2 && two.width == 1100 && two.height == 560);
  CHECK(three.columns == 3 && three.width == 1600 && three.height == 560);

  const datamunge_geometry_Point2D nodes[4] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
  const datamunge_geometry_Triangle tris[2] = {{0, 1, 2}, {1, 3, 2}}, flat[1] = {{0, 1, 1}}, missing[1] = {{0, 1, 7}};
  const double zero[4] = {0, 0, 0, 0}, u[4] = {0, 1, 2, 3};
  const int boundary[2] = {0, 3}, bad_boundary[1] = {4};
  double err[2];
  int calls = 0;
  datamunge_plot_RPlot *a = NULL, *b = NULL, *c = NULL;
  datamunge_plot_PlotBuilder ba, bb, bc;
  datamunge_plot_PlotView v;

  /* u = 0 against u = 1: d = -1 at each midpoint, error sqrt(area / 3 * 3) = sqrt(1/2). */
  CHECK_OK(datamunge_fem_element_l2_errors(nodes, 4, tris, 2, zero, 4, one, &calls, err));
  CHECK(calls == 6);
  CHECK_NEAR(err[0], sqrt(0.5), 1e-15);
  CHECK_NEAR(err[1], sqrt(0.5), 1e-15);
  CHECK_STATUS(datamunge_fem_element_l2_errors(nodes, 4, tris, 2, zero, 3, one, &calls, err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "element_l2_errors: one value per mesh node");
  CHECK_STATUS(datamunge_fem_element_l2_errors(nodes, 4, tris, 0, zero, 4, one, &calls, err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "element_l2_errors: empty mesh");
  CHECK_STATUS(datamunge_fem_element_l2_errors(nodes, 4, missing, 1, zero, 4, one, &calls, err),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "element_l2_errors: triangle refers to a missing node");
  CHECK_STATUS(datamunge_fem_element_l2_errors(nodes, 4, tris, 2, zero, 4, fail, NULL, err), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "no exact solution");

  CHECK_OK(datamunge_plot_RPlot_create(&a));
  CHECK_OK(datamunge_plot_RPlot_create(&b));
  CHECK_OK(datamunge_plot_RPlot_create(&c));
  ba = datamunge_plot_RPlot_builder(a), bb = datamunge_plot_RPlot_builder(b), bc = datamunge_plot_RPlot_builder(c);
  CHECK_OK(datamunge_fem_plot_fem_2d(&ba, &bb, &bc, nodes, 4, tris, 2, u, 4, boundary, 2, datamunge_text_of("u"), one,
                                     &calls));
  datamunge_plot_RPlot_view(a, &v);
  CHECK(text_is(v.title, "Mesh"));
  CHECK(text_is(v.subtitle, "4 nodes, 2 triangles; angles 45\xC2\xB0 to 90\xC2\xB0"));
  CHECK(v.n_series == 3);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[0].nx == 12);
  CHECK(text_is(v.series[2].label, "boundary nodes") && v.series[2].nx == 2);
  CHECK_NEAR(v.settings->y_max, 1.2, 1e-15);
  datamunge_plot_RPlot_view(b, &v);
  CHECK(text_is(v.title, "u"));
  CHECK(text_is(v.subtitle, "u from 0 to 3"));
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].filled);
  datamunge_plot_RPlot_view(c, &v);
  CHECK(text_is(v.title, "L2 error by element"));
  CHECK(v.n_series > 2);
  datamunge_plot_RPlot_free(a);
  datamunge_plot_RPlot_free(b);
  datamunge_plot_RPlot_free(c);

  CHECK_OK(datamunge_plot_RPlot_create(&a));
  ba = datamunge_plot_RPlot_builder(a);
  CHECK_STATUS(datamunge_fem_plot_fem_2d(&ba, &ba, &ba, nodes, 4, tris, 2, u, 4, bad_boundary, 1, datamunge_text_of("u"),
                                         NULL, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fem_2d: boundary node out of range");
  CHECK_STATUS(datamunge_fem_plot_fem_2d(&ba, &ba, &ba, nodes, 4, flat, 1, u, 4, NULL, 0, datamunge_text_of("u"), NULL,
                                         NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_fem_2d: degenerate triangle");
  datamunge_plot_RPlot_view(a, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(a);
  return check_finish();
}
