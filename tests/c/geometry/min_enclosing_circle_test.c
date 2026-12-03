/** @file min_enclosing_circle_test.c
 *  @brief C tests for datamunge/geometry/min_enclosing_circle.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/min_enclosing_circle.h>

#include <float.h>
#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

static datamunge_geometry_Circle C(double x, double y, double r) {
  datamunge_geometry_Circle c;
  c.center = P(x, y);
  c.radius = r;
  return c;
}

int main(void) {
  datamunge_geometry_Circle c;
  const datamunge_geometry_Point2D sq[5] = {P(0, 0), P(2, 0), P(2, 2), P(0, 2), P(1, 1)};
  CHECK_OK(datamunge_geometry_min_enclosing_circle(sq, 5, &c));
  CHECK_NEAR(c.center.x, 1, 1e-12);
  CHECK_NEAR(c.center.y, 1, 1e-12);
  CHECK_NEAR(c.radius, sqrt(2.0), 1e-12);
  CHECK_OK(datamunge_geometry_min_enclosing_circle(sq, 1, &c));
  CHECK(c.center.x == 0 && c.radius == 0);
  CHECK_STATUS(datamunge_geometry_min_enclosing_circle(sq, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "min_enclosing_circle: nonempty input required");
  const datamunge_geometry_Point2D bad[2] = {P(0, 0), P(NAN, 0)};
  CHECK_STATUS(datamunge_geometry_min_enclosing_circle(bad, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "min_enclosing_circle: finite points required");

  datamunge_geometry_EnclosingCircleTrace t;
  CHECK_OK(datamunge_geometry_min_enclosing_circle_trace(sq, 5, 1000000, &t));
  CHECK(t.count == 5 && t.captured_entries == 15 + t.event_count);
  CHECK_NEAR(t.result.radius, sqrt(2.0), 1e-12);
  int seen[5] = {0, 0, 0, 0, 0};
  for (size_t i = 0; i < 5; ++i) {
    seen[t.permutation[i]]++;
    CHECK(t.shuffled[i].x == sq[t.permutation[i]].x && t.shuffled[i].y == sq[t.permutation[i]].y);
  }
  CHECK(seen[0] == 1 && seen[1] == 1 && seen[2] == 1 && seen[3] == 1 && seen[4] == 1);
  CHECK(t.initial.center.x == t.shuffled[0].x && t.initial.radius == 0);
  const size_t entries = t.captured_entries;
  datamunge_geometry_EnclosingCircleTrace_free(&t);
  CHECK(t.events == NULL);
  datamunge_geometry_EnclosingCircleTrace_free(NULL);
  CHECK_OK(datamunge_geometry_min_enclosing_circle_trace(sq, 5, entries, &t));
  datamunge_geometry_EnclosingCircleTrace_free(&t);
  CHECK_STATUS(datamunge_geometry_min_enclosing_circle_trace(sq, 5, entries - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "min_enclosing_circle: quota exceeded");
  CHECK(t.input == NULL && t.permutation == NULL);

  datamunge_geometry_EnclosingCircleCheck k;
  CHECK_OK(datamunge_geometry_enclosing_circle_check(C(0, 0, 1), sq, 3, &k));
  CHECK(k.count == 3 && k.residuals[0] == -1 && k.residuals[1] == 1 && k.outside == 2 && k.near_boundary == 0);
  datamunge_geometry_EnclosingCircleCheck_free(&k);
  CHECK_STATUS(datamunge_geometry_enclosing_circle_check(C(0, 0, -1), sq, 3, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circle: finite nonnegative geometry required");
  CHECK_STATUS(datamunge_geometry_enclosing_circle_check(C(0, 0, 1), bad, 2, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(k.residuals == NULL);

  datamunge_geometry_Point2D* pts = NULL;
  CHECK_OK(datamunge_geometry_enclosing_circle_demo(&pts));
  CHECK(pts != NULL && isfinite(pts[79].x));
  datamunge_free(pts);
  CHECK_OK(datamunge_geometry_circle_boundary(C(1, 2, 3), 4, &pts));
  CHECK_NEAR(pts[0].x, 4, 1e-15);
  CHECK_NEAR(pts[1].y, 5, 1e-15);
  CHECK(pts[4].x == pts[0].x && pts[4].y == pts[0].y);
  datamunge_free(pts);
  CHECK_STATUS(datamunge_geometry_circle_boundary(C(1, 2, 3), 0, &pts), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_geometry_circle_boundary(C(1, 2, 3), 1000001, &pts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_geometry_circle_boundary(C(1e308, 0, 1e308), 4, &pts), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "circle: unrepresentable boundary geometry");

  CHECK_OK(datamunge_geometry_circle_from_one_point(P(3, 4), &c));
  CHECK(c.center.x == 3 && c.radius == 0);
  CHECK_OK(datamunge_geometry_circle_from_two_points(P(0, 0), P(6, 8), &c));
  CHECK(c.center.x == 3 && c.center.y == 4 && c.radius == 5);
#if LDBL_MAX_EXP > DBL_MAX_EXP
  CHECK_OK(datamunge_geometry_circle_from_two_points(P(1e308, 0), P(1.5e308, 0), &c)); /* wide sums */
  CHECK(c.center.x == 1.25e308);
#endif
  CHECK_OK(datamunge_geometry_circle_from_three_points(P(0, 0), P(2, 0), P(0, 2), &c));
  CHECK_NEAR(c.center.x, 1, 1e-15);
  CHECK_NEAR(c.radius, sqrt(2.0), 1e-15);
  CHECK_OK(datamunge_geometry_circle_from_three_points(P(0, 0), P(4, 0), P(1, 0), &c)); /* collinear */
  CHECK(c.center.x == 2 && c.radius == 2);
  CHECK_STATUS(datamunge_geometry_circle_from_three_points(P(0, 0), P(4, 0), P(1, INFINITY), &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circle_from_one_point: finite point required");
  int in = 0;
  CHECK_OK(datamunge_geometry_circle_contains(C(0, 0, 1), P(1 + 1e-10, 0), &in));
  CHECK(in == 1);
  CHECK_OK(datamunge_geometry_circle_contains(C(0, 0, 1), P(1 + 1e-8, 0), &in));
  CHECK(in == 0);
  return check_finish();
}
