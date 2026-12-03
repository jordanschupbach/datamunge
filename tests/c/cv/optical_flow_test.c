/** @file optical_flow_test.c
 *  @brief C tests for cv/optical_flow.h: sparse Lucas-Kanade flow. */
#include "../check.h"

#include <datamunge/cv/optical_flow.h>
#include <math.h>

int main(void) {
  enum { W = 40 };
  static uint8_t           a[W * W], b[W * W];
  datamunge_image_ImageRef prev = {a, W, W, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_image_ImageRef next = {b, W, W, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_image_ImageRef small = {b, W - 1, W, DATAMUNGE_IMAGE_GRAYSCALE};
  const int                pts[6] = {20, 20, 1, 1, 30, 18};
  datamunge_cv_FlowVector  f[3];
  int                      x, y;

  /* A smooth pattern shifted right by one pixel. */
  for (y = 0; y < W; ++y)
    for (x = 0; x < W; ++x) {
      a[y * W + x] = (uint8_t)(128.0 + 60.0 * sin(x * 0.3) * cos(y * 0.25));
      b[y * W + x] = (uint8_t)(128.0 + 60.0 * sin((x - 1) * 0.3) * cos(y * 0.25));
    }
  CHECK_OK(datamunge_cv_lucas_kanade_optical_flow(prev, next, pts, 3, 5, f));
  CHECK(f[0].valid == 1);
  CHECK_NEAR(f[0].dx, 1.0, 0.3);
  CHECK_NEAR(f[0].dy, 0.0, 0.3);
  CHECK(f[1].valid == 0 && f[1].dx == 0.0 && f[1].dy == 0.0); /* window leaves the image */
  CHECK(f[2].valid == 1);

  /* Identical flat frames: aperture problem. */
  CHECK_OK(datamunge_cv_lucas_kanade_optical_flow(prev, prev, pts, 0, 5, f));
  for (y = 0; y < W * W; ++y) a[y] = 50;
  CHECK_OK(datamunge_cv_lucas_kanade_optical_flow(prev, prev, pts, 1, 5, f));
  CHECK(f[0].valid == 0);

  CHECK_STATUS(datamunge_cv_lucas_kanade_optical_flow(prev, small, pts, 1, 5, f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lucas_kanade_optical_flow: prev and next must have the same dimensions");
  return check_finish();
}
