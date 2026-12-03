/** @file clipped_voronoi_test.c
 *  @brief C tests for geometry/clipped_voronoi.h. */
#include "../check.h"

#include <datamunge/base/status.h>
#include <datamunge/geometry/clipped_voronoi.h>
#include <math.h>

int main(void) {
  /* Two sites split the unit box at x = 0.5. */
  const datamunge_geometry_Point2D sites[2] = {{0.25, 0.5}, {0.75, 0.5}};
  const datamunge_geometry_VoronoiBox box = {0, 1, 0, 1};
  datamunge_geometry_ClippedVoronoi v;
  CHECK_OK(datamunge_geometry_clipped_voronoi(sites, 2, box, 10, &v));
  CHECK(v.ncells == 2 && v.halfplanes == 2 && v.edge_tests == 8 && v.nsteps == 2);
  CHECK(v.cell_offsets[1] == 4 && v.cell_offsets[2] == 8);
  double area0 = 0;
  for (size_t i = 0; i < 4; ++i) {
    const datamunge_geometry_Point2D a = v.cell_points[i], b = v.cell_points[(i + 1) % 4];
    area0 += a.x * b.y - b.x * a.y;
  }
  CHECK_NEAR(fabs(area0) / 2, 0.5, 1e-15);
  for (size_t i = 0; i < 4; ++i) CHECK(v.cell_points[i].x <= 0.5);
  CHECK(v.steps[1].site == 1 && v.steps[1].competitor == 0 && v.steps[1].count == 4);
  datamunge_geometry_ClippedVoronoi_free(&v);
  CHECK(v.cell_points == NULL);

  const datamunge_geometry_Point2D dup[2] = {{0.25, 0.5}, {0.25, 0.5}};
  CHECK_STATUS(datamunge_geometry_clipped_voronoi(dup, 2, box, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Voronoi duplicate");
  const datamunge_geometry_VoronoiBox flat = {0, 0, 0, 1};
  CHECK_STATUS(datamunge_geometry_clipped_voronoi(sites, 2, flat, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Voronoi viewport");

  datamunge_geometry_Point2D ex[24];
  CHECK_OK(datamunge_geometry_voronoi_example_sites(ex));
  for (int i = 0; i < 24; ++i) CHECK(ex[i].x >= 1 && ex[i].x < 9 && ex[i].y >= 1 && ex[i].y < 9);
  CHECK_OK(datamunge_geometry_clipped_voronoi(ex, 24, (datamunge_geometry_VoronoiBox){0, 10, 0, 10}, 0, &v));
  {
    double total = 0;
    for (size_t c = 0; c < v.ncells; ++c) {
      const size_t a = v.cell_offsets[c], k = v.cell_offsets[c + 1] - a;
      double s = 0;
      for (size_t i = 0; i < k; ++i) {
        const datamunge_geometry_Point2D p = v.cell_points[a + i], q = v.cell_points[a + (i + 1) % k];
        s += p.x * q.y - q.x * p.y;
      }
      total += fabs(s) / 2;
    }
    CHECK_NEAR(total, 100, 1e-9); /* cells tile the box */
  }
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView pv;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_geometry_clipped_voronoi_plot(&b, ex, 24, (datamunge_geometry_VoronoiBox){0, 10, 0, 10},
                                                     v.cell_points, v.cell_offsets, v.ncells));
    datamunge_plot_RPlot_view(rp, &pv);
    CHECK(pv.n_series == 25 && pv.settings->width == 760 && pv.settings->x_min == 0 && pv.settings->x_max == 10);
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_geometry_ClippedVoronoi_free(&v);
  return check_finish();
}
