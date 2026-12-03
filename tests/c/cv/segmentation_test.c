/** @file segmentation_test.c
 *  @brief C tests for cv/segmentation.h: components, Otsu and k-means. */
#include "../check.h"

#include <datamunge/cv/segmentation.h>
#include <string.h>

int main(void) {
  uint8_t src[6 * 4], rgb[3 * 6 * 4], out[3 * 6 * 4];
  int     labels[6 * 4], count = -1, t = -1, i;
  datamunge_image_ImageRef ref = {src, 6, 4, DATAMUNGE_IMAGE_GRAYSCALE};

  /* Two blocks touching diagonally at (2,1)-(3,2). */
  memset(src, 0, sizeof src);
  src[0 * 6 + 1] = src[1 * 6 + 1] = src[1 * 6 + 2] = 255;
  src[2 * 6 + 3] = src[3 * 6 + 3] = src[3 * 6 + 4] = 200;
  CHECK_OK(datamunge_cv_connected_components(ref, 1, labels, &count));
  CHECK(count == 1 && labels[1] == 1 && labels[3 * 6 + 4] == 1 && labels[0] == 0);
  CHECK_OK(datamunge_cv_connected_components(ref, 0, labels, &count));
  CHECK(count == 2 && labels[1] == 1 && labels[2 * 6 + 3] == 2);

  /* Bimodal histogram: 12 pixels at 20, 12 at 220. */
  for (i = 0; i < 24; ++i) src[i] = (uint8_t)(i < 12 ? 20 : 220);
  CHECK_OK(datamunge_cv_otsu_threshold(ref, &t));
  CHECK(t == 21);
  ref.height = 0;
  CHECK_STATUS(datamunge_cv_otsu_threshold(ref, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "otsu_threshold: image must be non-empty");
  ref.height = 4;

  /* Two colours, k = 2: exact reconstruction. */
  for (i = 0; i < 24; ++i) {
    rgb[3 * i]     = (uint8_t)(i % 2 ? 250 : 10);
    rgb[3 * i + 1] = (uint8_t)(i % 2 ? 5 : 100);
    rgb[3 * i + 2] = 60;
  }
  ref.data = rgb;
  ref.mode = DATAMUNGE_IMAGE_RGB;
  CHECK_OK(datamunge_cv_kmeans_segment(ref, 2, 20, 42, out));
  CHECK(memcmp(out, rgb, sizeof rgb) == 0);
  CHECK_OK(datamunge_cv_kmeans_segment(ref, 1, 20, 7, out));
  CHECK(out[0] == 130 && out[1] == 53 && out[2] == 60); /* lround of the means 130, 52.5, 60 */
  CHECK_STATUS(datamunge_cv_kmeans_segment(ref, 0, 20, 42, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kmeans_segment: k must be positive");
  CHECK_STATUS(datamunge_cv_kmeans_segment(ref, 25, 20, 42, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kmeans_segment: k cannot exceed the number of pixels");
  return check_finish();
}
