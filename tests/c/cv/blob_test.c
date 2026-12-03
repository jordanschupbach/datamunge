/** @file blob_test.c
 *  @brief C tests for cv/blob.h: Difference-of-Gaussians blob detection. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/cv/blob.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
  enum { W = 60 };
  static uint8_t         img[W * W];
  datamunge_image_ImageRef ref = {img, W, W, DATAMUNGE_IMAGE_GRAYSCALE};
  datamunge_cv_KeyPoint* kp    = NULL;
  size_t                 n     = 7, i;
  int                    x, y, near = 0;

  /* A bright disk of radius 8 centred at (30, 30) on black. */
  memset(img, 0, sizeof img);
  for (y = 0; y < W; ++y)
    for (x = 0; x < W; ++x)
      if ((x - 30) * (x - 30) + (y - 30) * (y - 30) <= 64) img[y * W + x] = 255;
  CHECK_OK(datamunge_cv_dog_blobs(ref, 5, 1.0, 2.0, &kp, &n));
  CHECK(n > 0);
  for (i = 0; i < n; ++i) {
    CHECK(fabs(kp[i].response) >= 2.0);
    CHECK(kp[i].scale > 1.0 && kp[i].scale < 2.0); /* inner layers 1..3: 2^(1/5) .. 2^(3/5) */
    if (abs(kp[i].x - 30) <= 5 && abs(kp[i].y - 30) <= 5) near = 1;
  }
  CHECK(near);
  datamunge_free(kp);

  /* A flat image has no blobs; an empty image neither. */
  memset(img, 90, sizeof img);
  CHECK_OK(datamunge_cv_dog_blobs(ref, 4, 1.6, 0.0, &kp, &n));
  CHECK(n == 0 && kp == NULL);
  ref.width = 0;
  CHECK_OK(datamunge_cv_dog_blobs(ref, 4, 1.6, 3.0, &kp, &n));
  CHECK(n == 0);

  /* Errors. */
  CHECK_STATUS(datamunge_cv_dog_blobs(ref, 1, 1.6, 3.0, &kp, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dog_blobs: num_scales must be at least 2");
  ref.width = W;
  ref.mode  = 9;
  CHECK_STATUS(datamunge_cv_dog_blobs(ref, 4, 1.6, 3.0, &kp, &n), DATAMUNGE_LOGIC_ERROR);
  return check_finish();
}
