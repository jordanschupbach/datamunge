/* C tests for geometry/graham_analysis.h. */
#include <datamunge/geometry/graham_analysis.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_geometry_Point2D pts[DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS];
  datamunge_geometry_graham_demo_points(pts);
  CHECK(pts[0].x == 0 && pts[0].y == 0);
  CHECK(pts[5].x == 6 && pts[5].y == 22);
  CHECK(pts[19].x == 13 && pts[19].y == 11);

  {
    datamunge_plot_RPlot* rp = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    const datamunge_geometry_Point2D hull[3] = {{-4, 6}, {0, 0}, {6, 22}};
    CHECK_OK(datamunge_geometry_graham_hull_plot(&b, pts, DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS, hull, 3));
    datamunge_plot_PlotView v;
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 3);
    CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].filled);
    CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[1].nx == 20);
    CHECK(text_is(v.series[2].label, "hull vertices") && v.series[2].marker_size == 6);
    CHECK(v.settings->width == 850 && v.settings->height == 850 && v.settings->has_margins);
    /* x in [-4, 20], y in [0, 22]: span 24, half 18, centre (8, 11). */
    CHECK(v.settings->x_min == -10 && v.settings->x_max == 26);
    CHECK(v.settings->y_min == -7 && v.settings->y_max == 29);
    CHECK(text_is(v.title, "Graham scan: strict hull on equal coordinate scales"));
    datamunge_plot_RPlot_free(rp);
  }
  {
    datamunge_plot_RPlot* rp = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    const datamunge_geometry_Point2D one[1] = {{2, 3}};
    CHECK_OK(datamunge_geometry_graham_hull_plot(&b, one, 1, one, 1));
    datamunge_plot_PlotView v;
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 2);
    CHECK(v.settings->x_min == 1.25 && v.settings->x_max == 2.75); /* span clamps to 1 */
    CHECK_OK(datamunge_geometry_graham_hull_plot(&b, one, 1, pts, 2));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 5 && v.series[2].kind == DATAMUNGE_PLOT_KIND_LINE);
    CHECK(text_is(v.series[2].label, "hull segment"));

    CHECK_STATUS(datamunge_geometry_graham_hull_plot(&b, one, 0, one, 0), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Graham plot needs points");
    const datamunge_geometry_Point2D bad[1] = {{NAN, 0}};
    CHECK_STATUS(datamunge_geometry_graham_hull_plot(&b, bad, 1, one, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Graham plot needs finite points");
    CHECK_STATUS(datamunge_geometry_graham_hull_plot(&b, one, 1, bad, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Graham plot needs finite hull");
    const datamunge_geometry_Point2D wide[2] = {{-1e308, 0}, {1e308, 0}};
    CHECK_STATUS(datamunge_geometry_graham_hull_plot(&b, wide, 2, one, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Graham plot span is not representable");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
