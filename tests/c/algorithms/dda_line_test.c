/** @file dda_line_test.c
 *  @brief The C DDA kernels: counts, exact samples, accumulated raster, traces and errors. */
#include <datamunge/algorithms/dda_line.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_dda_point_count(0, 0, 14, 6) == 15);
  CHECK(datamunge_algorithms_dda_point_count(3, 3, 3, 3) == 1);
  CHECK(datamunge_algorithms_dda_point_count(INT_MIN, 0, INT_MAX, 0) == 4294967296ULL);
  datamunge_algorithms_DdaPoint p;
  CHECK_OK(datamunge_algorithms_dda_exact_sample(0, 0, 12, 1, 6, &p));
  CHECK(p.x == 6 && p.y == 1);
  CHECK_STATUS(datamunge_algorithms_dda_exact_sample(0, 0, 12, 1, 13, &p), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "DDA sample index exceeds steps");

  datamunge_algorithms_DdaPoint* pts = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_dda_line(0, 0, 4, 2, &pts, &n));
  CHECK(n == 5 && pts[1].x == 1 && pts[1].y == 1 && pts[2].y == 1 && pts[4].x == 4 && pts[4].y == 2);
  datamunge_free(pts);
  CHECK_OK(datamunge_algorithms_dda_line_exact(0, 0, 2, -1, 0, &pts, &n));
  CHECK(n == 3 && pts[1].x == 1 && pts[1].y == -1 && pts[2].y == -1);
  datamunge_free(pts);
  CHECK_STATUS(datamunge_algorithms_dda_line_exact(0, 0, 10, 0, 5, &pts, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK(pts == NULL && n == 0);

  datamunge_algorithms_DdaTrace t;
  CHECK_OK(datamunge_algorithms_dda_line_trace(0, 0, 4, 2, 5, &t));
  CHECK(t.point_count == 5 && t.sample_count == 5 && t.coordinate_additions == 8 && t.roundings == 10);
  CHECK(t.samples[1].y == 0.5 && t.differing_samples == 0 && t.max_coordinate_error == 0.5 && t.steps == 4);
  datamunge_algorithms_DdaTrace_free(&t);
  CHECK(t.points == NULL);
  CHECK_STATUS(datamunge_algorithms_dda_line_trace(0, 0, 4, 2, 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DDA complete output exceeds point limit or capacity");
  CHECK_OK(datamunge_algorithms_dda_line_trace(7, -2, 7, -2, 0, &t));
  CHECK(t.point_count == 1 && t.roundings == 2 && t.coordinate_additions == 0 && t.x_increment == 0);
  datamunge_algorithms_DdaTrace_free(&t);
  return check_finish();
}
