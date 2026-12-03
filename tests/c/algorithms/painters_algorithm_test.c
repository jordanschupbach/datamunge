/** @file painters_algorithm_test.c
 *  @brief C tests for the painter's algorithm (painters_algorithm.h). */
#include <datamunge/algorithms/painters_algorithm.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const double depths[] = {1.0, 3.0, 3.0, -2.0};
  int order[4];
  CHECK_OK(datamunge_algorithms_painter_order(depths, 4, order));
  CHECK(order[0] == 1 && order[1] == 2 && order[2] == 0 && order[3] == 3);
  const double bad[] = {1.0, NAN};
  CHECK_STATUS(datamunge_algorithms_painter_order(bad, 2, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "painter nonfinite depth");

  /* A far red square under a near blue one; the near one wins the overlap. */
  const datamunge_algorithms_DepthRect rects[] = {{1, 0, 2, 0, 1.0, 5}, {0, 0, 1, 0, 9.0, 3}};
  datamunge_algorithms_PainterTrace t;
  CHECK_OK(datamunge_algorithms_painter_trace(rects, 2, 3, 1, 0, &t));
  CHECK(t.order_size == 2 && t.order[0] == 1 && t.order[1] == 0);
  CHECK(t.width == 3 && t.height == 1);
  CHECK(t.raster[0] == 3 && t.raster[1] == 5 && t.raster[2] == 5);
  CHECK(t.write_count == 4);
  CHECK(t.writes[2].object == 0 && t.writes[2].x == 1 && t.writes[2].before == 3 && t.writes[2].after == 5);
  datamunge_algorithms_PainterTrace_free(&t);
  CHECK(t.raster == NULL && t.writes == NULL);

  CHECK_OK(datamunge_algorithms_painter_render(rects, 2, 3, 1, &t));
  CHECK(t.writes == NULL && t.write_count == 0 && t.raster[1] == 5);
  datamunge_algorithms_PainterTrace_free(&t);

  /* Clipping: offscreen and reversed rectangles write nothing. */
  const datamunge_algorithms_DepthRect off[] = {{5, 5, 9, 9, 0.0, 1}, {1, 1, 0, 0, 0.0, 2}, {-4, -4, 0, 0, 0.0, 4}};
  CHECK_OK(datamunge_algorithms_painter_trace(off, 3, 2, 2, 0, &t));
  CHECK(t.write_count == 1 && t.raster[0] == 4 && t.raster[3] == 0);
  datamunge_algorithms_PainterTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_painter_trace(rects, 2, 3, 1, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "painter write history cap");
  CHECK(t.raster == NULL);
  CHECK_STATUS(datamunge_algorithms_painter_render(rects, 2, -1, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "painter negative dimensions");
  CHECK_OK(datamunge_algorithms_painter_render(NULL, 0, 0, 0, &t));
  CHECK(t.order_size == 0 && t.height == 0);
  datamunge_algorithms_PainterTrace_free(&t);
  datamunge_algorithms_PainterTrace_free(NULL);
  return check_finish();
}
