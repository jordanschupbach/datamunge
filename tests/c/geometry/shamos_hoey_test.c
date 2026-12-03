/** @file shamos_hoey_test.c
 *  @brief C tests for the Shamos-Hoey sweep. */
#include <datamunge/geometry/shamos_hoey.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  datamunge_geometry_Point2D* h = NULL;
  CHECK_OK(datamunge_geometry_shamos_horizontal_segments(16, 1, 10, 0, &h));
  CHECK(h[2].y == 1 && h[3].x == 10 && h[31].y == 15);
  datamunge_geometry_ShamosRun r;
  CHECK_OK(datamunge_geometry_shamos_hoey_run(h, 16, NULL, false, &r));
  CHECK(!r.found && r.first == SIZE_MAX && r.second == SIZE_MAX && r.events_processed == 32);
  CHECK(r.events == NULL && r.height_tests > 0);
  datamunge_geometry_ShamosRun_free(&r);

  h[31].y = 13.5; /* last segment now slopes down across segment 14 */
  CHECK_OK(datamunge_geometry_shamos_hoey_run(h, 16, NULL, true, &r));
  CHECK(r.found && ((r.first == 14 && r.second == 15) || (r.first == 15 && r.second == 14)));
  CHECK(r.event_count == r.events_processed && r.pair_count == r.pair_tests && r.height_count == r.height_tests);
  CHECK(r.pairs[r.pair_count - 1].intersects);
  datamunge_geometry_ShamosRun_free(&r);
  CHECK(r.pairs == NULL);

  datamunge_geometry_ShamosOptions o = datamunge_geometry_ShamosOptions_default();
  CHECK(o.max_segments == 1000000 && o.max_pair_tests == 10000000);
  o.max_segments = 15;
  CHECK_STATUS(datamunge_geometry_shamos_hoey_run(h, 16, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Shamos-Hoey: capacity/policy");
  datamunge_free(h);

  /* vertical segment crossing a horizontal one; touching endpoints count */
  const datamunge_geometry_Point2D cross[] = {{0, 0}, {4, 0}, {2, 3}, {2, -1}};
  CHECK_OK(datamunge_geometry_shamos_hoey_run(cross, 2, NULL, true, &r));
  CHECK(r.found && r.first == 1 && r.second == 0);
  CHECK(r.events[r.event_count - 1].kind == DATAMUNGE_GEOMETRY_SHAMOS_VERTICAL);
  datamunge_geometry_ShamosRun_free(&r);
  const datamunge_geometry_Point2D touch[] = {{0, 0}, {1, 1}, {1, 1}, {2, 0}};
  CHECK_OK(datamunge_geometry_shamos_hoey_run(touch, 2, NULL, false, &r));
  CHECK(r.found);
  datamunge_geometry_ShamosRun_free(&r);
  CHECK_OK(datamunge_geometry_shamos_hoey_run(NULL, 0, NULL, true, &r));
  CHECK(!r.found && r.events_processed == 0);
  datamunge_geometry_ShamosRun_free(&r);

  const datamunge_geometry_Point2D bad[] = {{0, 0}, {NAN, 1}};
  CHECK_STATUS(datamunge_geometry_shamos_hoey_run(bad, 1, NULL, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shamos-Hoey: finite coordinates required");
  CHECK_STATUS(datamunge_geometry_shamos_horizontal_segments(3, 0, 1, 0, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_shamos_horizontal_segments(6, 1, 1, 5, &h), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_geometry_shamos_horizontal_segments(3, 1e308, 1, 0, &h), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "horizontal segments: y range");
  CHECK(h == NULL);
  return check_finish();
}
