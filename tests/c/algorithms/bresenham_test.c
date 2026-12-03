/* C tests for datamunge/algorithms/bresenham.h. */
#include "../check.h"

#include <datamunge/algorithms/bresenham.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

int main(void) {
  CHECK(datamunge_algorithms_bresenham_point_count(0, 0, 14, 6) == 15);
  CHECK(datamunge_algorithms_bresenham_point_count(3, 3, 3, 3) == 1);
  CHECK(datamunge_algorithms_bresenham_point_count(INT_MIN, 0, INT_MAX, 0) == 4294967296ull);

  datamunge_algorithms_GridPoint* p = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_bresenham_line(0, 0, 2, 1, &p, &n));
  CHECK(n == 3 && p[0].first == 0 && p[0].second == 0 && p[1].first == 1 && p[1].second == 1 && p[2].first == 2 &&
        p[2].second == 1);
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_bresenham_line(5, -2, 5, -2, &p, &n));
  CHECK(n == 1 && p[0].first == 5 && p[0].second == -2);
  datamunge_free(p);
  /* Steep line, reversed direction: 8-connected and inclusive. */
  CHECK_OK(datamunge_algorithms_bresenham_line(3, 10, 0, 0, &p, &n));
  CHECK(n == 11 && p[10].first == 0 && p[10].second == 0);
  int connected = 1;
  for (size_t i = 1; i < n; ++i) {
    const int ddx = p[i].first - p[i - 1].first, ddy = p[i].second - p[i - 1].second;
    connected &= ddy == -1 && (ddx == 0 || ddx == -1);
  }
  CHECK(connected);
  datamunge_free(p);

  datamunge_algorithms_BresenhamTrace t;
  CHECK_OK(datamunge_algorithms_bresenham_line_trace(0, 0, 2, 1, 3, &t));
  CHECK(t.point_count == 3 && t.step_count == 3 && t.dx == 2 && t.dy == 1);
  CHECK(t.x_moves == 2 && t.y_moves == 1 && t.diagonal_moves == 1);
  CHECK(t.steps[0].error == 1 && t.steps[0].doubled_error == 2 && t.steps[0].step_x && t.steps[0].step_y);
  CHECK(t.steps[2].terminal && !t.steps[2].step_x && !t.steps[2].step_y);
  datamunge_algorithms_BresenhamTrace_free(&t);
  CHECK(t.points == NULL);
  CHECK_STATUS(datamunge_algorithms_bresenham_line_trace(0, 0, 2, 1, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Bresenham output exceeds point limit or vector capacity");
  CHECK(t.points == NULL && t.steps == NULL);
  return check_finish();
}
