/** @file filters_test.c
 *  @brief C tests for image/filters.h: kernels, convolution, edges and point operations. */
#include "../check.h"

#include <datamunge/base/status.h>
#include <datamunge/image/filters.h>
#include <string.h>

int main(void) {
  double  k[49];
  int     size = 0, i;
  uint8_t src[4 * 3 * 3], dst[4 * 3 * 3];
  datamunge_image_ImageRef ref;

  CHECK_OK(datamunge_image_box_kernel(3, k));
  CHECK_NEAR(k[0], 1.0 / 9.0, 0.0);
  CHECK_STATUS(datamunge_image_box_kernel(4, k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "box_kernel: size must be a positive odd number");
  CHECK_STATUS(datamunge_image_box_kernel(0, k), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_image_gaussian_kernel_size(0.5, &size));
  CHECK(size == 5); /* radius ceil(1.5) = 2 */
  CHECK_OK(datamunge_image_gaussian_kernel_size(0.1, &size));
  CHECK(size == 3);
  CHECK_OK(datamunge_image_gaussian_kernel(0.5, k));
  {
    double sum = 0.0;
    for (i = 0; i < 25; ++i) sum += k[i];
    CHECK_NEAR(sum, 1.0, 1e-12);
    CHECK(k[12] > k[13] && k[13] == k[11] && k[7] == k[17]);
  }
  CHECK_STATUS(datamunge_image_gaussian_kernel(0.0, k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian_kernel: sigma must be positive");

  /* 3x3 grey image with a bright centre. */
  memset(src, 0, sizeof src);
  src[4] = 90;
  ref.data = src;
  ref.width = 3;
  ref.height = 3;
  ref.mode = DATAMUNGE_IMAGE_GRAYSCALE;
  CHECK_OK(datamunge_image_box_blur(ref, 1, dst));
  for (i = 0; i < 9; ++i) CHECK(dst[i] == 10);
  CHECK_STATUS(datamunge_image_convolve(ref, k, 8, dst), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "convolve: kernel must be a square odd-sized matrix");
  CHECK_OK(datamunge_image_sharpen(ref, 0.0, dst));
  CHECK(memcmp(dst, src, 9) == 0);
  CHECK_OK(datamunge_image_sharpen(ref, 1.0, dst));
  CHECK(dst[4] == 255 && dst[1] == 0);
  CHECK_OK(datamunge_image_gaussian_blur(ref, 0.5, dst));
  CHECK(dst[4] < 90 && dst[4] > dst[0]);

  CHECK_OK(datamunge_image_sobel_edges(ref, dst));
  CHECK(dst[4] == 0);   /* symmetric neighbourhood */
  CHECK(dst[1] == 180); /* gy = 2 * 90 from the row below */
  CHECK_OK(datamunge_image_threshold(ref, 90, dst));
  CHECK(dst[4] == 255 && dst[0] == 0);

  /* RGBA brightness and contrast keep alpha. */
  for (i = 0; i < 36; ++i) src[i] = (uint8_t)(i * 7);
  ref.mode = DATAMUNGE_IMAGE_RGBA;
  CHECK_OK(datamunge_image_adjust_brightness(ref, 300, dst));
  CHECK(dst[0] == 255 && dst[3] == src[3]);
  CHECK_OK(datamunge_image_adjust_brightness(ref, -300, dst));
  CHECK(dst[4] == 0 && dst[7] == src[7]);
  CHECK_OK(datamunge_image_adjust_contrast(ref, 0.0, dst));
  CHECK(dst[0] == 128 && dst[1] == 128 && dst[3] == src[3]);
  CHECK_STATUS(datamunge_image_adjust_contrast(ref, -1.0, dst), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adjust_contrast: factor must be non-negative");

  /* Empty images. */
  ref.width = 0;
  ref.height = 0;
  CHECK_OK(datamunge_image_sobel_edges(ref, dst));
  CHECK_OK(datamunge_image_threshold(ref, 1, dst));
  return check_finish();
}
