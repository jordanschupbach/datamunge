/** @file gradient_test.c
 *  @brief C tests for datamunge/cv/gradient.h. */
#include <datamunge/cv/gradient.h>

#include "../check.h"

int main(void) {
  /* A horizontal ramp of slope 1 gives gx = 1 in the interior, 0.5 on the clamped edge columns. */
  double gray[12], gx[12], gy[12];
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 4; ++x) gray[y * 4 + x] = x;
  CHECK_OK(datamunge_cv_sobel_gradient(gray, 12, 4, 3, gx, gy));
  for (int y = 0; y < 3; ++y) {
    CHECK(gx[y * 4 + 0] == 0.5);
    CHECK(gx[y * 4 + 1] == 1.0);
    CHECK(gx[y * 4 + 2] == 1.0);
    CHECK(gx[y * 4 + 3] == 0.5);
    for (int x = 0; x < 4; ++x) CHECK(gy[y * 4 + x] == 0.0);
  }
  /* A vertical ramp: gy positive downwards. */
  for (int y = 0; y < 3; ++y)
    for (int x = 0; x < 4; ++x) gray[y * 4 + x] = 2.0 * y;
  CHECK_OK(datamunge_cv_sobel_gradient(gray, 12, 4, 3, gx, gy));
  CHECK(gy[5] == 2.0 && gx[5] == 0.0);
  /* A single pixel has zero gradient. */
  CHECK_OK(datamunge_cv_sobel_gradient(gray, 1, 1, 1, gx, gy));
  CHECK(gx[0] == 0.0 && gy[0] == 0.0);

  CHECK_STATUS(datamunge_cv_sobel_gradient(gray, 12, 4, 2, gx, gy), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sobel_gradient: gray must hold width*height values");
  CHECK_STATUS(datamunge_cv_sobel_gradient(gray, 0, 0, 0, gx, gy), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
