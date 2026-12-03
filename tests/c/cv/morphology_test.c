/** @file morphology_test.c
 *  @brief C tests for cv/morphology.h: erosion, dilation, opening and closing. */
#include "../check.h"

#include <datamunge/cv/morphology.h>
#include <string.h>

static int count_fg(const uint8_t* d, size_t n) {
  int c = 0;
  size_t i;
  for (i = 0; i < n; ++i) c += d[i] == 255;
  return c;
}

int main(void) {
  uint8_t src[7 * 7], dst[7 * 7];
  datamunge_image_ImageRef ref = {src, 7, 7, DATAMUNGE_IMAGE_GRAYSCALE};
  int x, y;

  CHECK(datamunge_cv_in_structuring_element(DATAMUNGE_CV_SQUARE, 1, 1, 1));
  CHECK(!datamunge_cv_in_structuring_element(DATAMUNGE_CV_SQUARE, 2, 0, 1));
  CHECK(!datamunge_cv_in_structuring_element(DATAMUNGE_CV_CROSS, 1, 1, 1));
  CHECK(datamunge_cv_in_structuring_element(DATAMUNGE_CV_CROSS, 0, 1, 1));

  /* 3x3 foreground block at (2..4, 2..4) plus an isolated speck at (0, 6). */
  memset(src, 0, sizeof src);
  for (y = 2; y <= 4; ++y)
    for (x = 2; x <= 4; ++x) src[y * 7 + x] = 200;
  src[6 * 7 + 0] = 255;

  CHECK_OK(datamunge_cv_erode(ref, DATAMUNGE_CV_SQUARE, 1, dst));
  CHECK(count_fg(dst, 49) == 1 && dst[3 * 7 + 3] == 255);
  CHECK_OK(datamunge_cv_dilate(ref, DATAMUNGE_CV_SQUARE, 1, dst));
  CHECK(count_fg(dst, 49) == 25 + 4 - 1); /* the two grown regions share (1, 5) */
  CHECK_OK(datamunge_cv_dilate(ref, DATAMUNGE_CV_CROSS, 1, dst));
  CHECK(count_fg(dst, 49) == 9 + 12 + 3);
  CHECK_OK(datamunge_cv_morphological_open(ref, DATAMUNGE_CV_SQUARE, 1, dst));
  CHECK(count_fg(dst, 49) == 9 && dst[6 * 7] == 0); /* speck removed, block restored */
  CHECK_OK(datamunge_cv_morphological_close(ref, DATAMUNGE_CV_SQUARE, 1, dst));
  CHECK(dst[3 * 7 + 3] == 255);
  /* Negative radius: an empty element. */
  CHECK_OK(datamunge_cv_erode(ref, DATAMUNGE_CV_SQUARE, -1, dst));
  CHECK(count_fg(dst, 49) == 49);
  CHECK_OK(datamunge_cv_dilate(ref, DATAMUNGE_CV_SQUARE, -1, dst));
  CHECK(count_fg(dst, 49) == 0);
  /* Empty and unknown-mode images. */
  ref.width = 0;
  CHECK_OK(datamunge_cv_erode(ref, DATAMUNGE_CV_SQUARE, 1, dst));
  ref.width = 7;
  ref.mode  = 9;
  CHECK_STATUS(datamunge_cv_erode(ref, DATAMUNGE_CV_SQUARE, 1, dst), DATAMUNGE_LOGIC_ERROR);
  return check_finish();
}
