/** @file pyramid_test.c
 *  @brief C tests for cv/pyramid.h: Gaussian and Laplacian pyramids, signed differences. */
#include "../check.h"

#include <datamunge/cv/pyramid.h>
#include <string.h>

int main(void) {
  static uint8_t             img[16 * 12 * 3];
  datamunge_image_ImageRef   ref = {img, 16, 12, DATAMUNGE_IMAGE_RGB};
  datamunge_cv_PyramidLevel* lv  = NULL;
  size_t                     n   = 0, i, j;
  uint8_t                    cur[2] = {10, 200}, up[2] = {20, 20}, out[2] = {0, 0};
  datamunge_image_ImageRef   c   = {cur, 2, 1, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_image_ImageRef   u   = {up, 2, 1, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_image_ImageRef   us  = {up, 1, 1, DATAMUNGE_IMAGE_GRAYSCALE};

  memset(img, 77, sizeof img);
  CHECK_OK(datamunge_cv_gaussian_pyramid(ref, 10, 1.0, &lv, &n));
  CHECK(n == 4); /* 16x12, 8x6, 4x3, 2x1 */
  CHECK(lv[1].width == 8 && lv[1].height == 6 && lv[3].width == 2 && lv[3].height == 1);
  for (i = 0; i < n; ++i)
    for (j = 0; j < (size_t)lv[i].width * (size_t)lv[i].height * 3; ++j) CHECK(lv[i].data[j] == 77);
  datamunge_cv_pyramid_free(lv, n);

  CHECK_OK(datamunge_cv_laplacian_pyramid(ref, 3, 1.0, &lv, &n));
  CHECK(n == 3);
  for (j = 0; j < 16 * 12 * 3; ++j) CHECK(lv[0].data[j] == 128); /* no detail in a solid image */
  CHECK(lv[2].width == 4 && lv[2].data[0] == 77);                  /* residual kept as is */
  datamunge_cv_pyramid_free(lv, n);

  CHECK_OK(datamunge_cv_gaussian_pyramid(ref, 1, 1.0, &lv, &n));
  CHECK(n == 1 && memcmp(lv[0].data, img, sizeof img) == 0);
  datamunge_cv_pyramid_free(lv, n);
  datamunge_cv_pyramid_free(NULL, 0);

  CHECK_OK(datamunge_cv_signed_difference_image(c, u, out));
  CHECK(out[0] == 118 && out[1] == 255);
  CHECK_STATUS(datamunge_cv_signed_difference_image(c, us, out), DATAMUNGE_OUT_OF_RANGE);

  CHECK_STATUS(datamunge_cv_gaussian_pyramid(ref, 0, 1.0, &lv, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_pyramid: levels must be at least 1");
  CHECK_STATUS(datamunge_cv_gaussian_pyramid(ref, 2, -1.0, &lv, &n), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
