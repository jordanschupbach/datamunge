/* C tests for image/draw (clipping, lines, rectangles, circles and polygons on a grey image). */
#include <datamunge/image/draw.h>

#include "../check.h"

#include <string.h>

#define W 8
#define H 8

static int count_set(const uint8_t* img) {
  int i, n = 0;
  for (i = 0; i < W * H; ++i) n += img[i] != 0;
  return n;
}

int main(void) {
  uint8_t                     img[W * H];
  const datamunge_image_Pixel white  = {255, 255, 255, 255};
  const int                   tri[6] = {0, 0, 6, 0, 0, 6};
  const int                   mode   = DATAMUNGE_IMAGE_GRAYSCALE;

  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_detail_set_pixel_clipped(img, W, H, mode, -1, 3, white));
  CHECK(count_set(img) == 0);
  CHECK_OK(datamunge_image_draw_line(img, W, H, mode, 0, 0, 7, 7, white, 1));
  CHECK(count_set(img) == 8 && img[0] == 255 && img[63] == 255 && img[9] == 255);

  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_draw_line(img, W, H, mode, 3, 3, 3, 3, white, 3));
  CHECK(count_set(img) == 9);

  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_draw_rectangle(img, W, H, mode, 5, 5, 1, 1, white, 0));
  CHECK(count_set(img) == 16);
  CHECK_OK(datamunge_image_draw_rectangle(img, W, H, mode, 1, 1, 5, 5, white, 1));
  CHECK(count_set(img) == 25);

  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_draw_circle(img, W, H, mode, 4, 4, 2, white, 1));
  CHECK(count_set(img) == 13); /* lattice points with x^2 + y^2 <= 4 */
  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_draw_circle(img, W, H, mode, 4, 4, -1, white, 1));
  CHECK(count_set(img) == 0);
  CHECK_OK(datamunge_image_draw_circle(img, W, H, mode, 4, 4, 0, white, 0));
  CHECK(count_set(img) == 1 && img[4 * W + 4] == 255);

  memset(img, 0, sizeof img);
  CHECK_OK(datamunge_image_draw_polygon(img, W, H, mode, tri, 3, white, 1));
  CHECK(img[0] == 255 && img[5 * W] == 255 && img[7 * W + 7] == 0);
  CHECK_OK(datamunge_image_draw_polygon(img, W, H, mode, tri, 2, white, 1));

  CHECK_STATUS(datamunge_image_draw_line(img, W, H, 9, 0, 0, 1, 1, white, 1), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "Image::set_pixel: unreachable mode");
  return check_finish();
}
