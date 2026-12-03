/** @file sobel_test.c
 *  @brief The C Sobel correlation: square example responses, history, edges and policies. */
#include <datamunge/algorithms/sobel.h>

#include <math.h>

#include "../check.h"

int main(void) {
  static double img[1024];
  datamunge_algorithms_sobel_square_example(img);
  CHECK(img[8 * 32 + 8] == 255 && img[7 * 32 + 8] == 0 && img[23 * 32 + 23] == 255 && img[24 * 32 + 23] == 0);
  datamunge_algorithms_SobelRun r;
  CHECK_OK(datamunge_algorithms_sobel_run(img, 32, 32, datamunge_algorithms_SobelOptions_default(), 1, &r));
  CHECK(r.interior_pixels == 900 && r.sample_visits == 8100 && r.history_size == 900);
  /* Left edge of the square, mid height: gx = 4 * 255, gy = 0. */
  CHECK(r.gx[16 * 32 + 8] == 1020 && r.gy[16 * 32 + 8] == 0 && r.magnitude[16 * 32 + 7] == 1020);
  CHECK(r.magnitude[0] == 0 && r.magnitude[16 * 32 + 16] == 0);
  CHECK(fabs(r.maximum_magnitude - hypot(765, 765)) < 1e-9);
  CHECK(r.history[0].row == 1 && r.history[0].column == 1 && r.history[0].gx == 0);

  datamunge_algorithms_SobelEdges e;
  CHECK_OK(datamunge_algorithms_sobel_edges(r.magnitude, 32, 32, 0.5, &e));
  CHECK(e.maximum == r.maximum_magnitude && e.threshold == 0.5 * e.maximum && e.pixels_size > 0);
  CHECK(e.pixels[0] == 7 && e.pixels[1] == 8); /* corners (hypot(255, 255)) stay below half the maximum */
  datamunge_algorithms_SobelEdges_free(&e);
  datamunge_algorithms_SobelEdges_free(NULL);
  CHECK_STATUS(datamunge_algorithms_sobel_edges(r.magnitude, 32, 32, 2, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sobel: threshold fraction");
  const double neg[1] = {-1};
  CHECK_STATUS(datamunge_algorithms_sobel_edges(neg, 1, 1, 0.5, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sobel: negative magnitude");
  datamunge_algorithms_SobelRun_free(&r);
  datamunge_algorithms_SobelRun_free(NULL);

  CHECK_OK(datamunge_algorithms_sobel_run(img, 2, 2, datamunge_algorithms_SobelOptions_default(), 0, &r));
  CHECK(r.interior_pixels == 0 && r.maximum_magnitude == 0 && r.history == NULL);
  datamunge_algorithms_SobelRun_free(&r);
  const double huge[9] = {1e308, 1e308, 1e308, 0, 0, 0, -1e308, -1e308, -1e308};
  CHECK_STATUS(datamunge_algorithms_sobel_run(huge, 3, 3, datamunge_algorithms_SobelOptions_default(), 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "sobel: response range");
  const double bad[4] = {0, NAN, 0, 0};
  CHECK_STATUS(datamunge_algorithms_sobel_run(bad, 2, 2, datamunge_algorithms_SobelOptions_default(), 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sobel: finite intensity");
  datamunge_algorithms_SobelOptions o = {100, 0};
  CHECK_STATUS(datamunge_algorithms_sobel_run(img, 32, 32, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sobel: cells policy");
  o.max_pixels = 0;
  o.max_history_values = 100;
  CHECK_STATUS(datamunge_algorithms_sobel_run(img, 32, 32, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sobel: capture/work geometry");
  return check_finish();
}
