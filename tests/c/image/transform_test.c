/* C tests for image/transform (resize, crop, flips, quarter turns and rotation). */
#include <datamunge/image/transform.h>

#include "../check.h"

#include <string.h>

int main(void) {
  /* 3 x 2 grey image: 0 1 2 / 3 4 5. */
  const uint8_t            g[6] = {0, 1, 2, 3, 4, 5};
  datamunge_image_ImageRef src  = {g, 3, 2, DATAMUNGE_IMAGE_GRAYSCALE};
  uint8_t                  out[64];
  int                      w = 0, h = 0;
  datamunge_image_Pixel    p, fill = {9, 9, 9, 255};

  CHECK(datamunge_image_detail_lerp_byte(0, 100, 0.5) == 50);
  CHECK(datamunge_image_detail_lerp_byte(0, 255, 2.0) == 255);
  CHECK_OK(datamunge_image_detail_bilinear_sample(src, 0.5, 0.5, &p));
  CHECK(p.r == 3); /* rows lround(0.5) = 1 and lround(3.5) = 4, then lround(2.5) = 3 */
  CHECK_OK(datamunge_image_resize(src, 6, 4, DATAMUNGE_IMAGE_RESAMPLE_NEAREST, out));
  CHECK(out[0] == 0 && out[1] == 0 && out[2] == 1 && out[5] == 2 && out[23] == 5);
  CHECK_STATUS(datamunge_image_resize(src, 0, 4, DATAMUNGE_IMAGE_RESAMPLE_NEAREST, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "resize: new dimensions must be positive");

  CHECK_OK(datamunge_image_crop(src, 1, 0, 2, 2, out));
  CHECK(out[0] == 1 && out[1] == 2 && out[2] == 4 && out[3] == 5);
  CHECK_STATUS(datamunge_image_crop(src, 2, 0, 2, 2, out), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "crop: rectangle extends outside the source image");

  CHECK_OK(datamunge_image_flip_horizontal(src, out));
  CHECK(memcmp(out, "\2\1\0\5\4\3", 6) == 0);
  CHECK_OK(datamunge_image_flip_vertical(src, out));
  CHECK(memcmp(out, "\3\4\5\0\1\2", 6) == 0);

  CHECK_OK(datamunge_image_rotate90_size(3, 2, -270, &w, &h));
  CHECK(w == 2 && h == 3);
  CHECK_OK(datamunge_image_rotate90(src, 90, out));
  CHECK(memcmp(out, "\3\0\4\1\5\2", 6) == 0);
  CHECK_OK(datamunge_image_rotate90(src, 180, out));
  CHECK(memcmp(out, "\5\4\3\2\1\0", 6) == 0);
  CHECK_STATUS(datamunge_image_rotate90_size(3, 2, 45, &w, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rotate90: degrees must be a multiple of 90");

  CHECK_OK(datamunge_image_rotate_size(3, 2, 90.0, &w, &h));
  CHECK(w == 2 && h == 3);
  CHECK_OK(datamunge_image_rotate(src, 0.0, fill, out));
  CHECK(memcmp(out, g, 6) == 0);
  CHECK_STATUS(datamunge_image_rotate_size(0, 2, 10.0, &w, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rotate: source image must be non-empty");
  return check_finish();
}
