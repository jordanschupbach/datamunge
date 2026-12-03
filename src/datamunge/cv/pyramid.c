/** @file pyramid.c
 *  @brief Gaussian and Laplacian pyramids (pyramid.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/pyramid.h>
#include <datamunge/image/filters.h>
#include <datamunge/image/image.h>
#include <datamunge/image/transform.h>
#include <string.h>

void datamunge_cv_pyramid_free(datamunge_cv_PyramidLevel* levels, size_t count) {
  size_t i;
  if (!levels) return;
  for (i = 0; i < count; ++i) datamunge_free(levels[i].data);
  datamunge_free(levels);
}

/** @brief Allocates a width x height buffer of @p mode (NULL with OK when empty). */
static datamunge_status alloc_image(int width, int height, int mode, uint8_t** out) {
  size_t size = 0;
  *out        = NULL;
  DATAMUNGE_TRY(datamunge_image_buffer_size(width, height, mode, &size));
  if (size == 0) return DATAMUNGE_OK;
  *out = (uint8_t*)datamunge_alloc(size);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  return DATAMUNGE_OK;
}

/** @brief The ImageRef of level @p l in @p mode. */
static datamunge_image_ImageRef level_ref(const datamunge_cv_PyramidLevel* l, int mode) {
  datamunge_image_ImageRef r;
  r.data   = l->data;
  r.width  = l->width;
  r.height = l->height;
  r.mode   = mode;
  return r;
}

datamunge_status datamunge_cv_signed_difference_image(datamunge_image_ImageRef cur, datamunge_image_ImageRef upsampled,
                                                      uint8_t* dst) {
  const int channels = datamunge_image_channel_count(cur.mode);
  int       x, y, c;
  for (y = 0; y < cur.height; ++y) {
    for (x = 0; x < cur.width; ++x) {
      datamunge_image_Pixel a = {0, 0, 0, 0}, b = {0, 0, 0, 0}, result = {0, 0, 0, 255};
      int                   af[4], bf[4];
      uint8_t*              rf[4];
      DATAMUNGE_TRY(datamunge_image_get_pixel(cur.data, cur.width, cur.height, cur.mode, x, y, &a));
      DATAMUNGE_TRY(datamunge_image_get_pixel(upsampled.data, upsampled.width, upsampled.height, upsampled.mode, x, y,
                                              &b));
      af[0] = a.r, af[1] = a.g, af[2] = a.b, af[3] = a.a;
      bf[0] = b.r, bf[1] = b.g, bf[2] = b.b, bf[3] = b.a;
      rf[0] = &result.r, rf[1] = &result.g, rf[2] = &result.b, rf[3] = &result.a;
      for (c = 0; c < channels; ++c) {
        const int v = af[c] - bf[c] + 128;
        const int t = v < 0 ? 0 : v;
        *rf[c]      = (uint8_t)(255 < t ? 255 : t);
      }
      DATAMUNGE_TRY(datamunge_image_set_pixel(dst, cur.width, cur.height, cur.mode, x, y, result));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cv_gaussian_pyramid(datamunge_image_ImageRef img, int levels, double sigma,
                                               datamunge_cv_PyramidLevel** out, size_t* count) {
  datamunge_cv_PyramidLevel* items;
  size_t                     used = 0;
  uint8_t*                   blurred = NULL;
  datamunge_status           st;
  size_t                     size = 0, slots;
  int                        i;
  *out   = NULL;
  *count = 0;
  if (levels < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_pyramid: levels must be at least 1");
  /* Halving from at most INT_MAX pixels reaches 1 within 32 levels, so 40 slots always suffice. */
  slots = levels < 40 ? (size_t)levels : 40;
  items = (datamunge_cv_PyramidLevel*)datamunge_calloc(slots, sizeof *items);
  if (!items) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  st = alloc_image(img.width, img.height, img.mode, &items[0].data);
  if (st != DATAMUNGE_OK) goto fail;
  (void)datamunge_image_buffer_size(img.width, img.height, img.mode, &size); /* validated above */
  if (size) memcpy(items[0].data, img.data, size);
  items[0].width  = img.width;
  items[0].height = img.height;
  used            = 1;
  for (i = 1; i < levels && used < slots; ++i) {
    const datamunge_cv_PyramidLevel* prev = &items[used - 1];
    int                              new_w, new_h;
    if (prev->width <= 1 || prev->height <= 1) break;
    st = alloc_image(prev->width, prev->height, img.mode, &blurred);
    if (st != DATAMUNGE_OK) goto fail;
    st = datamunge_image_gaussian_blur(level_ref(prev, img.mode), sigma, blurred);
    if (st != DATAMUNGE_OK) goto fail;
    new_w = prev->width / 2 < 1 ? 1 : prev->width / 2;
    new_h = prev->height / 2 < 1 ? 1 : prev->height / 2;
    st    = alloc_image(new_w, new_h, img.mode, &items[used].data);
    if (st != DATAMUNGE_OK) goto fail;
    {
      datamunge_image_ImageRef b;
      b.data   = blurred;
      b.width  = prev->width;
      b.height = prev->height;
      b.mode   = img.mode;
      st       = datamunge_image_resize(b, new_w, new_h, DATAMUNGE_IMAGE_RESAMPLE_BILINEAR, items[used].data);
    }
    if (st != DATAMUNGE_OK) goto fail;
    items[used].width  = new_w;
    items[used].height = new_h;
    ++used;
    datamunge_free(blurred);
    blurred = NULL;
  }
  *out   = items;
  *count = used;
  return DATAMUNGE_OK;
fail:
  datamunge_free(blurred);
  datamunge_cv_pyramid_free(items, slots);
  return st;
}

datamunge_status datamunge_cv_laplacian_pyramid(datamunge_image_ImageRef img, int levels, double sigma,
                                                datamunge_cv_PyramidLevel** out, size_t* count) {
  datamunge_cv_PyramidLevel* g = NULL;
  datamunge_cv_PyramidLevel* l;
  uint8_t*                   up = NULL;
  size_t                     n = 0, i;
  datamunge_status           st;
  *out   = NULL;
  *count = 0;
  DATAMUNGE_TRY(datamunge_cv_gaussian_pyramid(img, levels, sigma, &g, &n));
  l = (datamunge_cv_PyramidLevel*)datamunge_calloc(n, sizeof *l);
  if (!l) {
    datamunge_cv_pyramid_free(g, n);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (i = 0; i + 1 < n; ++i) {
    st = alloc_image(g[i].width, g[i].height, img.mode, &up);
    if (st == DATAMUNGE_OK)
      st = datamunge_image_resize(level_ref(&g[i + 1], img.mode), g[i].width, g[i].height, DATAMUNGE_IMAGE_RESAMPLE_BILINEAR,
                                  up);
    if (st == DATAMUNGE_OK) st = alloc_image(g[i].width, g[i].height, img.mode, &l[i].data);
    if (st == DATAMUNGE_OK) {
      datamunge_image_ImageRef u;
      u.data   = up;
      u.width  = g[i].width;
      u.height = g[i].height;
      u.mode   = img.mode;
      st       = datamunge_cv_signed_difference_image(level_ref(&g[i], img.mode), u, l[i].data);
    }
    datamunge_free(up);
    up = NULL;
    if (st != DATAMUNGE_OK) {
      datamunge_cv_pyramid_free(g, n);
      datamunge_cv_pyramid_free(l, n);
      return st;
    }
    l[i].width  = g[i].width;
    l[i].height = g[i].height;
  }
  l[n - 1] = g[n - 1];
  g[n - 1].data = NULL;
  datamunge_cv_pyramid_free(g, n);
  *out   = l;
  *count = n;
  return DATAMUNGE_OK;
}
