/** @file corners_test.c
 *  @brief C tests for cv/corners.h: structure tensor, Harris, Shi-Tomasi and FAST corners. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/cv/corners.h>
#include <stdlib.h>
#include <string.h>

/** @brief Whether some corner lies within 2 pixels of (x, y). */
static int has_near(const datamunge_cv_Corner* c, size_t n, int x, int y) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (abs(c[i].x - x) <= 2 && abs(c[i].y - y) <= 2) return 1;
  return 0;
}

/** @brief Whether responses are non-increasing. */
static int sorted_desc(const datamunge_cv_Corner* c, size_t n) {
  size_t i;
  for (i = 1; i < n; ++i)
    if (c[i].response > c[i - 1].response) return 0;
  return 1;
}

int main(void) {
  enum { W = 30 };
  static uint8_t           img[W * W];
  static double            sxx[W * W], syy[W * W], sxy[W * W];
  datamunge_image_ImageRef ref = {img, W, W, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_cv_Corner*     c   = NULL;
  size_t                   n   = 0, i;
  int                      x, y;
  const double             resp[9] = {1, 5, 1, 2, 3, 2, 5, 1, 0};

  /* A white square [10, 20)^2 on black: four corners. */
  memset(img, 0, sizeof img);
  for (y = 10; y < 20; ++y)
    for (x = 10; x < 20; ++x) img[y * W + x] = 255;

  CHECK_OK(datamunge_cv_structure_tensor(ref, 1.0, sxx, syy, sxy));
  CHECK(sxx[5 * W + 5] == 0.0 && syy[5 * W + 5] == 0.0); /* flat region */
  CHECK(sxx[15 * W + 10] > 0.0 && syy[10 * W + 15] > 0.0);

  CHECK_OK(datamunge_cv_harris_corners(ref, 0.04, 1.0, 0.01, 3, &c, &n));
  CHECK(n >= 4 && sorted_desc(c, n));
  CHECK(has_near(c, n, 10, 10) && has_near(c, n, 19, 10) && has_near(c, n, 10, 19) && has_near(c, n, 19, 19));
  datamunge_free(c);
  CHECK_OK(datamunge_cv_shi_tomasi_corners(ref, 1.0, 0.01, 3, &c, &n));
  CHECK(n >= 4 && sorted_desc(c, n) && has_near(c, n, 19, 19));
  datamunge_free(c);
  CHECK_OK(datamunge_cv_fast_corners(ref, 20, 9, &c, &n));
  CHECK(n >= 4 && sorted_desc(c, n) && has_near(c, n, 10, 10));
  for (i = 0; i < n; ++i) CHECK(c[i].response > 20.0);
  datamunge_free(c);

  /* Local maxima: strict window maxima above the threshold, ties keep scan order. */
  CHECK_OK(datamunge_cv_extract_local_maxima(resp, 3, 3, 0.5, 1, &c, &n));
  CHECK(n == 2);
  CHECK(c[0].x == 1 && c[0].y == 0 && c[0].response == 5.0);
  CHECK(c[1].x == 0 && c[1].y == 2 && c[1].response == 5.0);
  datamunge_free(c);

  /* Flat and empty images. */
  memset(img, 7, sizeof img);
  CHECK_OK(datamunge_cv_fast_corners(ref, 20, 9, &c, &n));
  CHECK(n == 0);
  ref.height = 0;
  CHECK_OK(datamunge_cv_harris_corners(ref, 0.04, 1.0, 0.01, 3, &c, &n));
  CHECK(n == 0);
  ref.height = W;
  ref.mode   = 0;
  CHECK_STATUS(datamunge_cv_fast_corners(ref, 20, 9, &c, &n), DATAMUNGE_LOGIC_ERROR);
  return check_finish();
}
