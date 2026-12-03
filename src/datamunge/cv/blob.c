/** @file blob.c
 *  @brief Difference-of-Gaussians blob detection (blob.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/blob.h>
#include <datamunge/cv/detail/gaussian_double.h>
#include <math.h>
#include <string.h>

/** @brief Appends @p k to the growable array (*items, *count, *cap). */
static datamunge_status push_keypoint(datamunge_cv_KeyPoint** items, size_t* count, size_t* cap,
                                      datamunge_cv_KeyPoint k) {
  if (*count == *cap) {
    const size_t           next = *cap ? 2 * *cap : 16;
    datamunge_cv_KeyPoint* grown;
    if (next > (size_t)-1 / sizeof(datamunge_cv_KeyPoint)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    grown = (datamunge_cv_KeyPoint*)datamunge_realloc(*items, next * sizeof(datamunge_cv_KeyPoint));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    *items = grown;
    *cap   = next;
  }
  (*items)[(*count)++] = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_dog_blobs(datamunge_image_ImageRef img, int num_scales, double sigma0,
                                        double threshold, datamunge_cv_KeyPoint** out, size_t* count) {
  const int              w = img.width, h = img.height;
  size_t                 n, layers, i, j;
  double*                base   = NULL;
  double*                gauss  = NULL; /* (num_scales + 1) * n, reused for the DoG layers */
  double*                sigmas = NULL;
  datamunge_cv_KeyPoint* items  = NULL;
  size_t                 used = 0, cap = 0;
  datamunge_status       st   = DATAMUNGE_OK;
  int                    layer, x, y;
  *out   = NULL;
  *count = 0;
  if (num_scales < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dog_blobs: num_scales must be at least 2");
  n      = (size_t)w * (size_t)h;
  layers = (size_t)num_scales + 1;
  if (n > (size_t)-1 / sizeof(double) / layers) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  base   = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  gauss  = (double*)datamunge_alloc((n ? n * layers : 1) * sizeof(double));
  sigmas = (double*)datamunge_alloc(layers * sizeof(double));
  if (!base || !gauss || !sigmas) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  st = datamunge_cv_to_double_luma(img.data, w, h, img.mode, base);
  if (st != DATAMUNGE_OK) goto done;
  for (layer = 0; layer <= num_scales; ++layer) {
    const double sigma = sigma0 * pow(2.0, (double)layer / num_scales);
    st                 = datamunge_cv_smooth_doubles(base, n, w, h, sigma, gauss + (size_t)layer * n);
    if (st != DATAMUNGE_OK) goto done;
    sigmas[layer] = sigma;
  }
  /* DoG layer i = gauss[i + 1] - gauss[i], written over gauss[i] (gauss[i] is read before). */
  for (i = 0; i < (size_t)num_scales; ++i)
    for (j = 0; j < n; ++j) gauss[i * n + j] = gauss[(i + 1) * n + j] - gauss[i * n + j];
#define DOG_AT(l, px, py) gauss[(size_t)(l) * n + (size_t)(py) * (size_t)w + (size_t)(px)]
  for (layer = 1; layer < num_scales - 1; ++layer) {
    for (y = 1; y < h - 1; ++y) {
      for (x = 1; x < w - 1; ++x) {
        const double value  = DOG_AT(layer, x, y);
        int          is_max = 1, is_min = 1, dl, dy, dx;
        if (fabs(value) < threshold) continue;
        for (dl = -1; dl <= 1 && (is_max || is_min); ++dl) {
          for (dy = -1; dy <= 1 && (is_max || is_min); ++dy) {
            for (dx = -1; dx <= 1; ++dx) {
              double neighbor;
              if (dl == 0 && dy == 0 && dx == 0) continue;
              neighbor = DOG_AT(layer + dl, x + dx, y + dy);
              if (neighbor >= value) is_max = 0;
              if (neighbor <= value) is_min = 0;
            }
          }
        }
        if (is_max || is_min) {
          datamunge_cv_KeyPoint k;
          k.x        = x;
          k.y        = y;
          k.scale    = sigmas[layer];
          k.response = value;
          st         = push_keypoint(&items, &used, &cap, k);
          if (st != DATAMUNGE_OK) goto done;
        }
      }
    }
  }
#undef DOG_AT
done:
  datamunge_free(base);
  datamunge_free(gauss);
  datamunge_free(sigmas);
  if (st != DATAMUNGE_OK) {
    datamunge_free(items);
    return st;
  }
  *out   = items;
  *count = used;
  return DATAMUNGE_OK;
}
