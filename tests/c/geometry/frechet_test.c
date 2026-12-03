/** @file frechet_test.c
 *  @brief C tests for datamunge/geometry/frechet.h. */
#include "../check.h"

#include <datamunge/geometry/frechet.h>

int main(void) {
  const datamunge_geometry_Point2D p[3] = {{0, 0}, {1, 0}, {2, 0}};
  const datamunge_geometry_Point2D q[3] = {{0, 1}, {1, 1}, {2, 1}};
  double d = -1;
  CHECK_OK(datamunge_geometry_discrete_frechet_distance(p, 3, q, 3, &d));
  CHECK(d == 1.0);
  CHECK_OK(datamunge_geometry_discrete_frechet_distance(p, 3, p, 3, &d));
  CHECK(d == 0.0);
  const datamunge_geometry_Point2D one[1] = {{3, 4}};
  CHECK_OK(datamunge_geometry_discrete_frechet_distance(one, 1, p, 1, &d));
  CHECK(d == 5.0);
  /* A single point against a curve: the farthest vertex. */
  CHECK_OK(datamunge_geometry_discrete_frechet_distance(one, 1, p, 3, &d));
  CHECK(d == 5.0);
  /* Reversed curve: the endpoints must be matched, so the bottleneck is 2. */
  const datamunge_geometry_Point2D r[3] = {{2, 0}, {1, 0}, {0, 0}};
  CHECK_OK(datamunge_geometry_discrete_frechet_distance(p, 3, r, 3, &d));
  CHECK(d == 2.0);
  CHECK_STATUS(datamunge_geometry_discrete_frechet_distance(p, 0, q, 3, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discrete_frechet_distance: both curves must be non-empty");
  CHECK_STATUS(datamunge_geometry_discrete_frechet_distance(p, 3, q, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
