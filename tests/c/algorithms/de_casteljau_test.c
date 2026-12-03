/** @file de_casteljau_test.c
 *  @brief The C de Casteljau kernels: shape, values, rows, subdivision, sampling and errors. */
#include <datamunge/algorithms/de_casteljau.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PlanarPoint c[3] = {{0, 0}, {1, 2}, {2, 0}};
  datamunge_algorithms_DeCasteljauShape shape;
  CHECK_OK(datamunge_algorithms_de_casteljau_shape(3, &shape));
  CHECK(shape.stored_points == 6 && shape.point_blends == 3 && shape.coordinate_blends == 6);
  CHECK_OK(datamunge_algorithms_de_casteljau_shape(0, &shape));
  CHECK(shape.control_points == 0 && shape.stored_points == 0);
  CHECK_STATUS(datamunge_algorithms_de_casteljau_shape(SIZE_MAX, &shape), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_PlanarPoint p;
  CHECK_OK(datamunge_algorithms_de_casteljau(c, 3, 0.5, &p));
  CHECK(p.x == 1 && p.y == 1);
  CHECK_OK(datamunge_algorithms_de_casteljau(NULL, 0, 0.5, &p));
  CHECK(p.x == 0 && p.y == 0);
  CHECK_STATUS(datamunge_algorithms_de_casteljau(c, 3, NAN, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "de Casteljau parameter must be finite");

  datamunge_algorithms_DeCasteljauTrace t;
  CHECK_OK(datamunge_algorithms_de_casteljau_trace(c, 3, 0.5, 0, &t));
  CHECK(t.level_count == 3 && t.level_offsets[1] == 3 && t.level_offsets[3] == 6 && t.point_blends == 3);
  CHECK(t.points[3].x == 0.5 && t.points[3].y == 1 && t.point.x == 1);
  datamunge_algorithms_DeCasteljauTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_de_casteljau_trace(c, 3, 0.5, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "de Casteljau complete resource cap exceeded");

  datamunge_algorithms_BezierSubdivision s;
  CHECK_OK(datamunge_algorithms_de_casteljau_subdivide(c, 3, 0.5, 0, &s));
  CHECK(s.count == 3 && s.left[0].x == 0 && s.left[1].x == 0.5 && s.left[2].x == 1);
  CHECK(s.right[0].x == 1 && s.right[1].x == 1.5 && s.right[2].x == 2 && s.point_blends == 3);
  datamunge_algorithms_BezierSubdivision_free(&s);
  CHECK_STATUS(datamunge_algorithms_de_casteljau_subdivide(c, 3, 1.5, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bezier subdivision requires controls and a unit parameter");

  datamunge_algorithms_PlanarPoint* pts = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_de_casteljau_sample(c, 3, 4, 0, 1, 0, 0, &pts, &n));
  CHECK(n == 5 && pts[0].x == 0 && pts[2].x == 1 && pts[2].y == 1 && pts[4].x == 2);
  datamunge_free(pts);
  CHECK_STATUS(datamunge_algorithms_de_casteljau_sample(c, 3, 0, 0, 1, 0, 0, &pts, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_de_casteljau_sample(c, 3, 4, 0, 1, 0, 14, &pts, &n), DATAMUNGE_LENGTH_ERROR);
  const datamunge_algorithms_PlanarPoint big[2] = {{1e308, 0}, {-1e308, 0}};
  CHECK_STATUS(datamunge_algorithms_de_casteljau(big, 2, 3.0, &p), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "de Casteljau nonfinite weighted blend");
  return check_finish();
}
