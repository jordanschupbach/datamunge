/** @file gaussian_double_test.c
 *  @brief The C double-buffer luma and Gaussian blur: constants, symmetry, borders and errors. */
#include <datamunge/cv/detail/gaussian_double.h>
#include <datamunge/image/image.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const uint8_t rgb[] = {255, 255, 255, 0, 0, 0, 10, 10, 10, 200, 200, 200};
  double luma[4];
  CHECK_OK(datamunge_cv_to_double_luma(rgb, 2, 2, DATAMUNGE_IMAGE_RGB, luma));
  CHECK(luma[0] == 255 && luma[1] == 0 && luma[2] == 10 && luma[3] == 200);
  const uint8_t ga[] = {7, 0, 9, 255};
  CHECK_OK(datamunge_cv_to_double_luma(ga, 2, 1, DATAMUNGE_IMAGE_GRAYSCALE_ALPHA, luma));
  CHECK(luma[0] == 7 && luma[1] == 9);
  CHECK_STATUS(datamunge_cv_to_double_luma(ga, 1, 1, 9, luma), DATAMUNGE_LOGIC_ERROR);

  /* A constant image stays constant (clamp-to-edge borders). */
  double c[12], out[13];
  for (int i = 0; i < 12; ++i) c[i] = -3.5;
  CHECK_OK(datamunge_cv_smooth_doubles(c, 12, 4, 3, 1.3, out));
  for (int i = 0; i < 12; ++i) CHECK_NEAR(out[i], -3.5, 1e-12);

  /* A centred impulse spreads symmetrically and keeps its mass away from the border. */
  double d[81] = {0};
  d[40] = 1.0;
  double big[81];
  CHECK_OK(datamunge_cv_smooth_doubles(d, 81, 9, 9, 1.0, big));
  double sum = 0;
  for (int i = 0; i < 81; ++i) sum += big[i];
  CHECK_NEAR(sum, 1.0, 1e-12);
  CHECK(big[39] == big[41] && big[31] == big[49] && big[40] > big[39]);

  /* Entries past width * height are zero; a short buffer is rejected. */
  double e[5] = {1, 2, 3, 4, 99}, f[5];
  CHECK_OK(datamunge_cv_smooth_doubles(e, 5, 2, 2, 0.5, f));
  CHECK(f[4] == 0.0);
  CHECK_STATUS(datamunge_cv_smooth_doubles(e, 3, 2, 2, 0.5, f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "smooth_doubles: buffer smaller than width * height");
  /* Empty dimensions leave zeros; NaN sigma uses radius 1. */
  CHECK_OK(datamunge_cv_smooth_doubles(e, 5, 0, 2, 1.0, f));
  CHECK(f[0] == 0.0);
  CHECK_OK(datamunge_cv_smooth_doubles(e, 4, 2, 2, NAN, f));
  CHECK(isnan(f[0]));
  CHECK_STATUS(datamunge_cv_smooth_doubles(e, 4, 2, 2, 5e8, f), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "smooth_doubles: kernel too large");
  return check_finish();
}
