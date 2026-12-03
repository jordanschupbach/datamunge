/** @file de_boor_test.c
 *  @brief C tests for geometry/de_boor.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/de_boor.h>
#include <math.h>

int main(void) {
  /* Quadratic Bezier as a clamped B-spline: knots 0 0 0 1 1 1. */
  const double knots[6] = {0, 0, 0, 1, 1, 1};
  const datamunge_geometry_Point2D ctrl[3] = {{0, 0}, {1, 2}, {2, 0}};
  datamunge_geometry_DeBoorSpline s = {2, knots, 6, ctrl, 3};
  CHECK_OK(datamunge_geometry_DeBoorSpline_check(&s));
  double lo, hi;
  datamunge_geometry_DeBoorSpline_domain(&s, &lo, &hi);
  CHECK(lo == 0 && hi == 1);
  datamunge_geometry_Point2D p;
  CHECK_OK(datamunge_geometry_DeBoorSpline_evaluate(&s, 0.5, &p));
  CHECK(p.x == 1 && p.y == 1); /* B(1/2) = (P0 + 2 P1 + P2) / 4 */
  CHECK_OK(datamunge_geometry_DeBoorSpline_evaluate(&s, 1, &p));
  CHECK(p.x == 2 && p.y == 0);
  size_t span = 0;
  CHECK_OK(datamunge_geometry_DeBoorSpline_find_span(&s, 1, &span));
  CHECK(span == 2);
  CHECK_STATUS(datamunge_geometry_DeBoorSpline_evaluate(&s, 1.5, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeBoorSpline: parameter must be finite and within the domain");

  datamunge_geometry_DeBoorTrace t;
  CHECK_OK(datamunge_geometry_DeBoorSpline_trace(&s, 0.25, &t));
  CHECK(t.nsteps == 6 && t.span == 2 && t.steps[0].round == 0 && isnan(t.steps[0].alpha));
  CHECK(t.steps[3].round == 1 && t.steps[3].local_index == 2 && t.steps[3].alpha == 0.25);
  CHECK(t.point.x == t.steps[5].point.x && t.point.x == 0.5);
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_geometry_DeBoorTrace_plot(&b, t.degree, t.parameter, t.steps, t.nsteps));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 5); /* round 0 and 1: line + points; round 2: one point */
    CHECK(v.title.size == 34 && v.title.data[33] == '0'); /* "de Boor construction, t = 0.250000" */
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_geometry_DeBoorTrace_free(&t);

  datamunge_geometry_Point2D* pts = NULL;
  CHECK_OK(datamunge_geometry_DeBoorSpline_sample(&s, 3, &pts));
  CHECK(pts[1].x == 1 && pts[1].y == 1 && pts[2].x == 2);
  datamunge_free(pts);
  CHECK_STATUS(datamunge_geometry_DeBoorSpline_sample(&s, 1, &pts), DATAMUNGE_INVALID_ARGUMENT);

  const double params[2] = {0, 1};
  double sp[2], first[2], x[2], y[2];
  CHECK_OK(datamunge_geometry_DeBoorSpline_sample_table(&s, params, 2, sp, first, x, y));
  CHECK(sp[0] == 2 && first[0] == 0 && x[1] == 2);

  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_geometry_DeBoorSpline_plot_curve(&b, &s, 10));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 3 && v.series[2].nx == 10);
    CHECK_STATUS(datamunge_geometry_DeBoorSpline_plot_curve(&b, &s, 1), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(rp);
  }

  datamunge_geometry_DeBoorSpline bad = {3, knots, 6, ctrl, 3};
  CHECK_STATUS(datamunge_geometry_DeBoorSpline_check(&bad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeBoorSpline: require 0 <= degree < control count");
  const double k2[6] = {0, 0, 0, 0, 1, 1};
  datamunge_geometry_DeBoorSpline mult = {2, k2, 6, ctrl, 3};
  CHECK_STATUS(datamunge_geometry_DeBoorSpline_check(&mult), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeBoorSpline: knot multiplicity exceeds degree + 1");
  return check_finish();
}
