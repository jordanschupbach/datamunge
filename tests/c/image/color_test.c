/* C tests for image/color (luma, HSV round trips and channel layouts). */
#include <datamunge/image/color.h>

#include "../check.h"

int main(void) {
  /* A 2 x 1 RGBA image: pure red (alpha 10) and white. */
  const uint8_t            rgba[8] = {255, 0, 0, 10, 255, 255, 255, 255};
  datamunge_image_ImageRef src     = {rgba, 2, 1, DATAMUNGE_IMAGE_RGBA};
  uint8_t                  out[8], planes[8];
  datamunge_image_HSV      hsv;
  datamunge_image_Pixel    p;
  datamunge_image_ImageRef refs[3];

  CHECK(datamunge_image_rgb_to_gray(255, 255, 255) == 255);
  CHECK(datamunge_image_rgb_to_gray(255, 0, 0) == 76); /* lround(76.245) */
  hsv = datamunge_image_rgb_to_hsv(0, 0, 255);
  CHECK(hsv.h == 240.0 && hsv.s == 1.0 && hsv.v == 1.0);
  hsv = datamunge_image_rgb_to_hsv(255, 0, 128);
  CHECK(hsv.h > 300.0 && hsv.h < 360.0);
  p = datamunge_image_hsv_to_rgb(hsv);
  CHECK(p.r == 255 && p.g == 0 && p.b == 128 && p.a == 255);
  hsv.h = 120.0;
  hsv.s = 1.0;
  hsv.v = 1.0;
  p = datamunge_image_hsv_to_rgb(hsv);
  CHECK(p.r == 0 && p.g == 255 && p.b == 0);

  CHECK_OK(datamunge_image_to_grayscale(src, out));
  CHECK(out[0] == 76 && out[1] == 255);
  CHECK_OK(datamunge_image_to_rgb(src, out));
  CHECK(out[0] == 255 && out[1] == 0 && out[2] == 0 && out[3] == 255);
  CHECK_OK(datamunge_image_to_rgba(src, out));
  CHECK(out[3] == 10 && out[7] == 255);

  datamunge_image_split_channels(src, planes);
  CHECK(planes[0] == 255 && planes[1] == 255 && planes[2] == 0 && planes[3] == 255 && planes[6] == 10);

  refs[0].data = planes;
  refs[1].data = planes + 2;
  refs[2].data = planes + 4;
  refs[0].width = refs[1].width = refs[2].width = 2;
  refs[0].height = refs[1].height = refs[2].height = 1;
  refs[0].mode = refs[1].mode = refs[2].mode = DATAMUNGE_IMAGE_GRAYSCALE;
  CHECK_OK(datamunge_image_merge_channels(refs, 3, out));
  CHECK(out[0] == 255 && out[1] == 0 && out[2] == 0 && out[3] == 255 && out[4] == 255 && out[5] == 255);
  CHECK_STATUS(datamunge_image_merge_channels(refs, 0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "merge_channels: expected 1 to 4 planes");
  refs[2].width = 1;
  CHECK_STATUS(datamunge_image_merge_channels(refs, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "merge_channels: all planes must share the same dimensions");
  return check_finish();
}
