/** @file hough_test.c
 *  @brief C tests for cv/hough.h: line endpoints, line and circle transforms. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/cv/hough.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
  enum { W = 40 };
  static uint8_t            img[W * W];
  datamunge_image_ImageRef  ref = {img, W, W, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_cv_HoughLine*   lines = NULL;
  datamunge_cv_HoughCircle* circles = NULL;
  size_t                    n = 0, i;
  int                       p1[2] = {-1, -1}, p2[2] = {-1, -1}, x, y;
  const double              pi = 3.14159265358979323846;
  datamunge_cv_HoughLine    vertical = {12.0, 0.0, 0};
  datamunge_cv_HoughLine    outside  = {500.0, 0.0, 0};

  /* x = 12 crosses the top and bottom borders. */
  CHECK(datamunge_cv_line_endpoints(vertical, 40, 30, p1, p2) == 1);
  CHECK(p1[0] == 12 && p1[1] == 0 && p2[0] == 12 && p2[1] == 29);
  CHECK(datamunge_cv_line_endpoints(outside, 40, 30, p1, p2) == 0);
  CHECK(p1[0] == 12); /* untouched */

  /* A vertical line x = 25 gives the strongest (rho 25, theta 0) cell. */
  memset(img, 0, sizeof img);
  for (y = 0; y < W; ++y) img[y * W + 25] = 255;
  CHECK_OK(datamunge_cv_hough_lines(ref, 128, 30, 5, &lines, &n));
  CHECK(n >= 1);
  CHECK(lines[0].rho == 25.0 && lines[0].theta == 0.0 && lines[0].votes == W);
  for (i = 1; i < n; ++i) CHECK(lines[i].votes <= lines[i - 1].votes);
  datamunge_free(lines);

  /* A filled disk of radius 8 at (20, 20). */
  memset(img, 0, sizeof img);
  for (y = 0; y < W; ++y)
    for (x = 0; x < W; ++x)
      if ((x - 20) * (x - 20) + (y - 20) * (y - 20) <= 64) img[y * W + x] = 255;
  CHECK_OK(datamunge_cv_hough_circles(ref, 6, 10, 50.0, 10, 10, &circles, &n));
  CHECK(n >= 1);
  CHECK(abs(circles[0].cx - 20) <= 1 && abs(circles[0].cy - 20) <= 1 && abs(circles[0].radius - 8) <= 1);
  datamunge_free(circles);
  (void)pi;

  CHECK_STATUS(datamunge_cv_hough_circles(ref, 0, 5, 50.0, 10, 10, &circles, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hough_circles: require 0 < min_radius <= max_radius");
  CHECK_STATUS(datamunge_cv_hough_circles(ref, 5, 4, 50.0, 10, 10, &circles, &n), DATAMUNGE_INVALID_ARGUMENT);
  ref.width = 0;
  CHECK_OK(datamunge_cv_hough_lines(ref, 128, 1, 5, &lines, &n));
  CHECK(n == 0);
  return check_finish();
}
