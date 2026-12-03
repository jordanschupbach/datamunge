/* C tests for geometry/kdtree_analysis.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/kdtree_analysis.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_geometry_Point2D* pts = NULL;
  CHECK_OK(datamunge_geometry_kd_demo_points(200, 9001, 1000000, &pts));
  int in_range = 1;
  for (size_t i = 0; i < 200; ++i) in_range &= pts[i].x >= 0 && pts[i].x < 20 && pts[i].y >= 0 && pts[i].y < 20;
  CHECK(in_range);
  datamunge_geometry_Point2D* again = NULL;
  CHECK_OK(datamunge_geometry_kd_demo_points(3, 9001, 0, &again));
  CHECK(memcmp(again, pts, 3 * sizeof *pts) == 0); /* same seed, same prefix */
  datamunge_free(again);
  datamunge_free(pts);
  CHECK_OK(datamunge_geometry_kd_demo_points(0, 1, 0, &pts));
  CHECK(pts == NULL);
  CHECK_STATUS(datamunge_geometry_kd_demo_points(11, 1, 10, &pts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KD complete fixture ceiling");
  CHECK_STATUS(datamunge_geometry_kd_demo_points(SIZE_MAX, 1, 0, &pts), DATAMUNGE_LENGTH_ERROR);

  datamunge_geometry_Point2D cloud[3] = {{0, 0}, {4, 0}, {0, 2}};
  datamunge_geometry_KDNearestProbe probes[3];
  memset(probes, 0, sizeof probes);
  probes[0].action = DATAMUNGE_GEOMETRY_KD_PROBE_VISIT;
  probes[0].original_index = 0;
  probes[1].action = DATAMUNGE_GEOMETRY_KD_PROBE_FAR_PLANE;
  probes[1].original_index = 0;
  probes[2].action = DATAMUNGE_GEOMETRY_KD_PROBE_VISIT;
  probes[2].original_index = 2;
  datamunge_geometry_KDNearestTrace t;
  memset(&t, 0, sizeof t);
  t.query.x = 1;
  t.query.y = 1;
  t.original_index = 0;
  t.points = cloud;
  t.point_count = 3;
  t.probes = probes;
  t.probe_count = 3;

  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_geometry_kd_trace_plot(&b, &t, 10000));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 4);
  CHECK(text_is(v.series[1].label, "visited") && v.series[1].nx == 2 && v.series[1].y[1] == 2);
  CHECK(text_is(v.series[2].label, "nearest") && v.series[2].x[0] == 0);
  CHECK(text_is(v.series[3].label, "query") && v.series[3].x[0] == 1);
  /* span 4 -> half 2.6 around (2, 1). */
  CHECK(v.settings->x_min == 2 - (double)(.65L * 4) && v.settings->x_max == 2 + (double)(.65L * 4));
  CHECK(text_is(v.title, "Actual nearest-query visits on equal coordinates"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 2), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "KD complete display ceiling");
  t.original_index = 3;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KD display result");
  t.original_index = 0;
  t.query.x = NAN;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KD display query");
  t.query.x = 1;
  probes[1].original_index = 7;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KD display probe identity");
  probes[1].original_index = 0;
  probes[0].action = probes[2].action = DATAMUNGE_GEOMETRY_KD_PROBE_FAR_PLANE;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RPlot::points: series must not be empty");
  cloud[1].x = INFINITY;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KD display finite points");
  cloud[1].x = 1.7e308;
  cloud[2].x = -1.7e308;
  CHECK_STATUS(datamunge_geometry_kd_trace_plot(&b, &t, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KD display span");
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
