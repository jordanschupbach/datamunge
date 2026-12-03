/** @file sutherland_hodgman_test.c
 *  @brief C tests for Sutherland-Hodgman polygon clipping. */
#include <datamunge/algorithms/sutherland_hodgman.h>
#include <math.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_SutherlandOptions o = datamunge_algorithms_SutherlandOptions_default();
  CHECK(o.max_vertices == 1000000 && o.max_edge_visits == 20000000);
  /* Square [-1,3]^2 clipped to [0,2]^2 gives [0,2]^2. */
  const datamunge_algorithms_Point2D sq[4] = {{-1, -1}, {3, -1}, {3, 3}, {-1, 3}};
  datamunge_algorithms_SutherlandRun r;
  CHECK_OK(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 0, 0, 2, 2, &o, false, &r));
  CHECK(r.polygon_size == 4 && r.phases == 4 && r.edge_visits == 16 && r.intersections == 8);
  double area = 0;
  for (size_t i = 0; i < r.polygon_size; ++i) {
    const datamunge_algorithms_Point2D a = r.polygon[i], b = r.polygon[(i + 1) % r.polygon_size];
    area += a.x * b.y - b.x * a.y;
    CHECK(a.x >= 0 && a.x <= 2 && a.y >= 0 && a.y <= 2);
  }
  CHECK_NEAR(fabs(area) / 2, 4, 1e-12);
  CHECK(r.steps == NULL && r.history == NULL);
  datamunge_algorithms_SutherlandRun_free(&r);

  /* Fully inside: unchanged, no crossings. */
  const datamunge_algorithms_Point2D tri[3] = {{0.5, 0.5}, {1.5, 0.5}, {1, 1.5}};
  CHECK_OK(datamunge_algorithms_sutherland_hodgman_run(tri, 3, 0, 0, 2, 2, &o, true, &r));
  CHECK(r.polygon_size == 3 && r.intersections == 0 && r.emissions == 12 && r.polygon[0].x == 0.5);
  CHECK(r.step_count == 12 && r.history_count == 4 && r.history_points_size == 12);
  CHECK(r.steps[0].boundary == 0 && r.steps[0].emitted_count == 1 && r.steps[0].previous.x == 1);
  CHECK(r.history[3].boundary == 3 && r.history[3].offset == 9 && r.history[3].count == 3);
  datamunge_algorithms_SutherlandRun_free(&r);

  /* Fully outside: empty after the first boundary. */
  const datamunge_algorithms_Point2D far[3] = {{-5, 0}, {-4, 0}, {-4, 1}};
  CHECK_OK(datamunge_algorithms_sutherland_hodgman_run(far, 3, 0, 0, 2, 2, &o, false, &r));
  CHECK(r.polygon_size == 0 && r.polygon == NULL && r.phases == 1);
  datamunge_algorithms_SutherlandRun_free(&r);
  CHECK_OK(datamunge_algorithms_sutherland_hodgman_run(NULL, 0, 0, 0, 2, 2, &o, true, &r));
  CHECK(r.phases == 0);
  datamunge_algorithms_SutherlandRun_free(&r);
  datamunge_algorithms_SutherlandRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 0, 0, NAN, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polygon finite bounds");
  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 3, 0, 2, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polygon bounds order");
  const datamunge_algorithms_Point2D bad[1] = {{INFINITY, 0}};
  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(bad, 1, 0, 0, 2, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polygon finite vertices");
  datamunge_algorithms_SutherlandOptions small = {3, 0, 0};
  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 0, 0, 2, 2, &small, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polygon complete vertices");
  datamunge_algorithms_SutherlandOptions visits = {0, 5, 0};
  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 0, 0, 2, 2, &visits, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polygon edge visits");
  datamunge_algorithms_SutherlandOptions hist = {0, 0, 10};
  CHECK_STATUS(datamunge_algorithms_sutherland_hodgman_run(sq, 4, 0, 0, 2, 2, &hist, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "polygon history");
  return check_finish();
}
