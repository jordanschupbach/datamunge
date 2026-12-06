/** @file jump_walk_analysis_test.c
 *  @brief Seeded sites, bounded regular mesh, and graphics of native locator records. */
#include "../check.h"
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/jump_walk_analysis.h>

static void check_fixtures(void) {
  datamunge_geometry_Point2D* points = NULL;
  CHECK_OK(datamunge_geometry_jump_walk_demo_points(&points));
  if (points) {
    CHECK(points[0].x == 0x1.6bbe15c97a17ep+4);
    CHECK(points[0].y == 0x1.fe5b06465fdedp+4);
    for (size_t i = 0; i < DATAMUNGE_GEOMETRY_JUMP_WALK_DEMO_POINTS; ++i)
      CHECK(points[i].x >= 0 && points[i].x < 100 && points[i].y >= 0 && points[i].y < 100);
  }
  datamunge_free(points);
  datamunge_geometry_LocateMesh mesh = {0};
  CHECK_STATUS(datamunge_geometry_jump_walk_grid(0, 0, &mesh), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_jump_walk_grid(2, 16, &mesh), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator complete grid ceiling");
  CHECK_STATUS(datamunge_geometry_jump_walk_grid(SIZE_MAX, 0, &mesh), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator grid shape");
  CHECK_OK(datamunge_geometry_jump_walk_grid(2, 17, &mesh));
  CHECK(mesh.point_count == 9 && mesh.triangle_count == 8);
  if (mesh.points && mesh.triangles && mesh.triangle_count == 8 && mesh.point_count == 9) {
    CHECK(mesh.points[5].x == 2 && mesh.points[5].y == 1);
    CHECK(mesh.triangles[0].a == 0 && mesh.triangles[0].b == 1 && mesh.triangles[0].c == 4);
    CHECK(mesh.triangles[7].a == 4 && mesh.triangles[7].b == 8 && mesh.triangles[7].c == 7);
  }
  datamunge_geometry_LocateMesh_free(&mesh);
  CHECK(!mesh.points && !mesh.triangles && !mesh.point_count && !mesh.triangle_count);
}

static void check_native_display(void) {
  const datamunge_geometry_Point2D points[] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}};
  const datamunge_geometry_Triangle triangles[] = {{0, 1, 2}, {0, 2, 3}};
  datamunge_geometry_LocatorTable table = {0};
  CHECK_OK(datamunge_geometry_locator_build(points, 4, triangles, 2, 0, &table));
  datamunge_geometry_LocateTrace trace = {0};
  const datamunge_geometry_LocateOptions options = {1, 16};
  const datamunge_geometry_Point2D query = {3, 1};
  CHECK_OK(datamunge_geometry_locator_execute(points, triangles, 2, table.max_abs, query, 1,
      options, 1, datamunge_geometry_locator_table_neighbor, &table, &trace));
  CHECK(trace.step_count == 1 && trace.test_count > 0);
  datamunge_geometry_LocateDisplay display = {points, 4, triangles, 2, trace.steps, trace.step_count,
      trace.tests, trace.test_count, query, trace.analysis.triangle, trace.analysis.stop};
  datamunge_plot_Diagram* d = NULL;
  CHECK_OK(datamunge_geometry_jump_walk_diagram(&display, &d));
  if (d) {
    CHECK(datamunge_plot_Diagram_item_count(d) == 7);
    char* svg = NULL;
    CHECK_OK(datamunge_plot_Diagram_to_svg(d, &svg, NULL));
    CHECK_CONTAINS(svg, "Actual face");
    CHECK_CONTAINS(svg, "Cross to");
    datamunge_free(svg);
  }
  datamunge_plot_Diagram_free(d);
  d = NULL;
  display.test_count = 0;
  CHECK_STATUS(datamunge_geometry_jump_walk_diagram(&display, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!d);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_geometry_jump_walk_plot(&b, &display, 6), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "locator complete display ceiling");
  CHECK_OK(datamunge_geometry_jump_walk_plot(&b, &display, 7));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 3 && view.settings->width == 850);
  CHECK_CONTAINS(view.title.data, "Actual entered faces");
  CHECK_NEAR(view.settings->x_max - view.settings->x_min, view.settings->y_max - view.settings->y_min, 0);
  display.stop = DATAMUNGE_GEOMETRY_LOCATE_LOCATED;
  display.triangle = -1;
  CHECK_STATUS(datamunge_geometry_jump_walk_plot(&b, &display, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "locator display result");
  datamunge_plot_RPlot_free(plot);
  datamunge_geometry_LocateTrace_free(&trace);
  datamunge_geometry_LocatorTable_free(&table);
}

int main(void) {
  check_fixtures();
  check_native_display();
  return check_finish();
}
