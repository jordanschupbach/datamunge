/** @file image_test.c
 *  @brief C tests for datamunge/image/image.h. */
#include <datamunge/image/image.h>

#include "../check.h"

int main(void) {
  size_t size = 0;
  CHECK_OK(datamunge_image_buffer_size(3, 2, DATAMUNGE_IMAGE_RGB, &size));
  CHECK(size == 18);
  CHECK_STATUS(datamunge_image_buffer_size(-1, 2, DATAMUNGE_IMAGE_RGB, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Image: width and height must be non-negative");
  CHECK(datamunge_image_channel_count(DATAMUNGE_IMAGE_GRAYSCALE_ALPHA) == 2);

  uint8_t rgb[18] = {0};
  const datamunge_image_Pixel red = {200, 10, 20, 7};
  CHECK_OK(datamunge_image_fill(rgb, 3, 2, DATAMUNGE_IMAGE_RGB, red));
  CHECK(rgb[0] == 200 && rgb[1] == 10 && rgb[2] == 20 && rgb[15] == 200);
  datamunge_image_Pixel p;
  CHECK_OK(datamunge_image_get_pixel(rgb, 3, 2, DATAMUNGE_IMAGE_RGB, 2, 1, &p));
  CHECK(p.r == 200 && p.g == 10 && p.b == 20 && p.a == 255); /* alpha is not stored */
  const datamunge_image_Pixel blue = {1, 2, 3, 4};
  CHECK_OK(datamunge_image_set_pixel(rgb, 3, 2, DATAMUNGE_IMAGE_RGB, 1, 0, blue));
  CHECK(rgb[3] == 1 && rgb[4] == 2 && rgb[5] == 3);

  uint8_t ga[4] = {0};
  CHECK_OK(datamunge_image_set_pixel(ga, 2, 1, DATAMUNGE_IMAGE_GRAYSCALE_ALPHA, 1, 0, blue));
  CHECK(ga[2] == 1 && ga[3] == 4);
  CHECK_OK(datamunge_image_get_pixel(ga, 2, 1, DATAMUNGE_IMAGE_GRAYSCALE_ALPHA, 1, 0, &p));
  CHECK(p.r == 1 && p.g == 1 && p.b == 1 && p.a == 4);
  size_t offset = 0;
  CHECK_OK(datamunge_image_pixel_offset(3, 2, DATAMUNGE_IMAGE_RGBA, 1, 1, &offset));
  CHECK(offset == 16);

  CHECK_STATUS(datamunge_image_get_pixel(rgb, 3, 2, DATAMUNGE_IMAGE_RGB, 3, 0, &p), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Image: pixel coordinates out of range");
  CHECK_STATUS(datamunge_image_set_pixel(rgb, 3, 2, DATAMUNGE_IMAGE_RGB, 0, -1, blue), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_image_get_pixel(rgb, 3, 2, 5, 0, 0, &p), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "Image::get_pixel: unreachable mode");
  CHECK_STATUS(datamunge_image_fill(rgb, 3, 2, 0, blue), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "Image::set_pixel: unreachable mode");
  CHECK_OK(datamunge_image_fill(NULL, 0, 0, 0, blue)); /* empty image: nothing to set */
  return check_finish();
}
