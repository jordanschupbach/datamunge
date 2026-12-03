/** @file morphology.c
 *  @brief Binary erosion, dilation, opening and closing (morphology.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/morphology.h>
#include <stdlib.h>

int datamunge_cv_in_structuring_element(datamunge_cv_StructuringElement se, int dx, int dy, int radius) {
  if (se == DATAMUNGE_CV_SQUARE) return abs(dx) <= radius && abs(dy) <= radius;
  return dx == 0 || dy == 0;
}

/** @brief Erosion (@p any 0) or dilation (@p any 1) of the grayscale bytes @p gray. */
static void morph_pass(const uint8_t* gray, int w, int h, datamunge_cv_StructuringElement se, int radius, int any,
                       uint8_t* dst) {
  int x, y, dx, dy;
  for (y = 0; y < h; ++y) {
    for (x = 0; x < w; ++x) {
      int hit = any ? 0 : 1;
      for (dy = -radius; dy <= radius && hit == !any; ++dy) {
        for (dx = -radius; dx <= radius; ++dx) {
          int nx, ny, inside;
          if (!datamunge_cv_in_structuring_element(se, dx, dy, radius)) continue;
          nx     = x + dx;
          ny     = y + dy;
          inside = nx >= 0 && nx < w && ny >= 0 && ny < h && gray[(size_t)ny * (size_t)w + (size_t)nx] >= 128;
          if (any ? inside : !inside) {
            hit = any;
            break;
          }
        }
      }
      dst[(size_t)y * (size_t)w + (size_t)x] = (uint8_t)(hit ? 255 : 0);
    }
  }
}

/** @brief Grayscale of @p src then one or two passes (@p first, then @p second unless < 0). */
static datamunge_status morph_run(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se, int radius,
                                  int first, int second, uint8_t* dst) {
  const size_t     n = (size_t)src.width * (size_t)src.height;
  uint8_t *        gray, *mid = NULL;
  datamunge_status s;
  if (n == 0) return DATAMUNGE_OK;
  gray = (uint8_t*)datamunge_alloc(second < 0 ? n : 2 * n);
  if (!gray) return datamunge_error(DATAMUNGE_NO_MEMORY, "morphology: out of memory");
  s = datamunge_image_to_grayscale(src, gray);
  if (s == DATAMUNGE_OK) {
    if (second < 0) {
      morph_pass(gray, src.width, src.height, se, radius, first, dst);
    } else {
      mid = gray + n;
      morph_pass(gray, src.width, src.height, se, radius, first, mid);
      morph_pass(mid, src.width, src.height, se, radius, second, dst);
    }
  }
  datamunge_free(gray);
  return s;
}

datamunge_status datamunge_cv_erode(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se, int radius,
                                   uint8_t* dst) {
  return morph_run(src, se, radius, 0, -1, dst);
}

datamunge_status datamunge_cv_dilate(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se, int radius,
                                    uint8_t* dst) {
  return morph_run(src, se, radius, 1, -1, dst);
}

datamunge_status datamunge_cv_morphological_open(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se,
                                                int radius, uint8_t* dst) {
  return morph_run(src, se, radius, 0, 1, dst);
}

datamunge_status datamunge_cv_morphological_close(datamunge_image_ImageRef src, datamunge_cv_StructuringElement se,
                                                 int radius, uint8_t* dst) {
  return morph_run(src, se, radius, 1, 0, dst);
}
