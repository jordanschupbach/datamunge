/** @file corners.c
 *  @brief Structure tensor, Harris, Shi-Tomasi and FAST corner detection (corners.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/corners.h>
#include <datamunge/cv/detail/gaussian_double.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Growable corner list. */
typedef struct CornerList {
  datamunge_cv_Corner* items; /**< Storage. */
  size_t count;               /**< Used. */
  size_t cap;                 /**< Allocated. */
} CornerList;

/** @brief Appends (x, y, response) to @p l. */
static datamunge_status corner_push(CornerList* l, int x, int y, double response) {
  if (l->count == l->cap) {
    const size_t         next = l->cap ? 2 * l->cap : 16;
    datamunge_cv_Corner* grown;
    if (next > (size_t)-1 / sizeof(datamunge_cv_Corner)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    grown = (datamunge_cv_Corner*)datamunge_realloc(l->items, next * sizeof(datamunge_cv_Corner));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    l->items = grown;
    l->cap   = next;
  }
  l->items[l->count].x        = x;
  l->items[l->count].y        = y;
  l->items[l->count].response = response;
  ++l->count;
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of @p l by descending response (b goes first only when b > a). */
static datamunge_status corner_sort(CornerList* l) {
  datamunge_cv_Corner* tmp;
  size_t               width, n = l->count;
  if (n < 2) return DATAMUNGE_OK;
  tmp = (datamunge_cv_Corner*)datamunge_alloc(n * sizeof(datamunge_cv_Corner));
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi  = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = l->items[j].response > l->items[i].response ? l->items[j++] : l->items[i++];
      while (i < mid) tmp[k++] = l->items[i++];
      while (j < hi) tmp[k++] = l->items[j++];
    }
    memcpy(l->items, tmp, n * sizeof(datamunge_cv_Corner));
    if (width > n / 2) break;
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/** @brief Moves a finished list into (*out, *count), or frees it on failure. */
static datamunge_status corner_finish(CornerList* l, datamunge_status st, datamunge_cv_Corner** out, size_t* count) {
  if (st == DATAMUNGE_OK) st = corner_sort(l);
  if (st != DATAMUNGE_OK) {
    datamunge_free(l->items);
    return st;
  }
  *out   = l->items;
  *count = l->count;
  return DATAMUNGE_OK;
}

/** @brief libstdc++-equivalent clamp min(max(v, lo), hi). */
static int clamp_int(int v, int lo, int hi) {
  const int t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static const int kGx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
static const int kGy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};

datamunge_status datamunge_cv_structure_tensor(datamunge_image_ImageRef img, double sigma, double* sxx, double* syy,
                                               double* sxy) {
  const int        w = img.width, h = img.height;
  const size_t     n    = (size_t)w * (size_t)h;
  double*          gray = NULL;
  double*          prod = NULL;
  datamunge_status st   = DATAMUNGE_OK;
  int              x, y;
  if (n > (size_t)-1 / sizeof(double) / 3) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  gray = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  prod = (double*)datamunge_alloc((n ? 3 * n : 1) * sizeof(double));
  if (!gray || !prod) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  st = datamunge_cv_to_double_luma(img.data, w, h, img.mode, gray);
  if (st != DATAMUNGE_OK) goto done;
  for (y = 0; y < h; ++y) {
    for (x = 0; x < w; ++x) {
      double gx = 0.0, gy = 0.0;
      size_t idx;
      int    ky, kx;
      for (ky = -1; ky <= 1; ++ky) {
        const int sy = clamp_int(y + ky, 0, h - 1);
        for (kx = -1; kx <= 1; ++kx) {
          const int    sx = clamp_int(x + kx, 0, w - 1);
          const double v  = gray[(size_t)sy * (size_t)w + (size_t)sx];
          gx += kGx[ky + 1][kx + 1] * v;
          gy += kGy[ky + 1][kx + 1] * v;
        }
      }
      idx               = (size_t)y * (size_t)w + (size_t)x;
      prod[idx]         = gx * gx;
      prod[n + idx]     = gy * gy;
      prod[2 * n + idx] = gx * gy;
    }
  }
  st = datamunge_cv_smooth_doubles(prod, n, w, h, sigma, sxx);
  if (st == DATAMUNGE_OK) st = datamunge_cv_smooth_doubles(prod + n, n, w, h, sigma, syy);
  if (st == DATAMUNGE_OK) st = datamunge_cv_smooth_doubles(prod + 2 * n, n, w, h, sigma, sxy);
done:
  datamunge_free(gray);
  datamunge_free(prod);
  return st;
}

datamunge_status datamunge_cv_extract_local_maxima(const double* response, int width, int height, double threshold,
                                                   int nms_radius, datamunge_cv_Corner** out, size_t* count) {
  CornerList       l  = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  int              x, y;
  *out   = NULL;
  *count = 0;
  for (y = 0; y < height && st == DATAMUNGE_OK; ++y) {
    for (x = 0; x < width; ++x) {
      const double value  = response[(size_t)y * (size_t)width + (size_t)x];
      int          is_max = 1, dy, dx;
      if (value <= threshold) continue;
      for (dy = -nms_radius; dy <= nms_radius && is_max; ++dy) {
        const int ny = y + dy;
        if (ny < 0 || ny >= height) continue;
        for (dx = -nms_radius; dx <= nms_radius; ++dx) {
          int nx;
          if (dx == 0 && dy == 0) continue;
          nx = x + dx;
          if (nx < 0 || nx >= width) continue;
          if (response[(size_t)ny * (size_t)width + (size_t)nx] > value) {
            is_max = 0;
            break;
          }
        }
      }
      if (is_max) {
        st = corner_push(&l, x, y, value);
        if (st != DATAMUNGE_OK) break;
      }
    }
  }
  return corner_finish(&l, st, out, count);
}

/** @brief Shared Harris (@p harris nonzero) / Shi-Tomasi pipeline. */
static datamunge_status tensor_corners(datamunge_image_ImageRef img, int harris, double k, double sigma,
                                       double threshold_ratio, int nms_radius, datamunge_cv_Corner** out,
                                       size_t* count) {
  const size_t     n = (size_t)img.width * (size_t)img.height;
  double*          f;
  double           max_response;
  size_t           i;
  datamunge_status st;
  *out   = NULL;
  *count = 0;
  if (n > (size_t)-1 / sizeof(double) / 4) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  f = (double*)datamunge_alloc((n ? 4 * n : 1) * sizeof(double));
  if (!f) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  st = datamunge_cv_structure_tensor(img, sigma, f, f + n, f + 2 * n);
  if (st != DATAMUNGE_OK || n == 0) {
    datamunge_free(f);
    return st;
  }
  for (i = 0; i < n; ++i) {
    const double xx = f[i], yy = f[n + i], xy = f[2 * n + i];
    if (harris) {
      const double det   = xx * yy - xy * xy;
      const double trace = xx + yy;
      f[3 * n + i]       = det - k * trace * trace;
    } else {
      const double trace        = xx + yy;
      const double diff         = xx - yy;
      const double discriminant = sqrt(diff * diff + 4.0 * xy * xy);
      f[3 * n + i]              = (trace - discriminant) / 2.0;
    }
  }
  max_response = f[3 * n];
  for (i = 1; i < n; ++i)
    if (max_response < f[3 * n + i]) max_response = f[3 * n + i];
  st = datamunge_cv_extract_local_maxima(f + 3 * n, img.width, img.height, threshold_ratio * max_response, nms_radius,
                                         out, count);
  datamunge_free(f);
  return st;
}

datamunge_status datamunge_cv_harris_corners(datamunge_image_ImageRef img, double k, double sigma,
                                             double threshold_ratio, int nms_radius, datamunge_cv_Corner** out,
                                             size_t* count) {
  return tensor_corners(img, 1, k, sigma, threshold_ratio, nms_radius, out, count);
}

datamunge_status datamunge_cv_shi_tomasi_corners(datamunge_image_ImageRef img, double sigma, double threshold_ratio,
                                                 int nms_radius, datamunge_cv_Corner** out, size_t* count) {
  return tensor_corners(img, 0, 0.0, sigma, threshold_ratio, nms_radius, out, count);
}

datamunge_status datamunge_cv_fast_corners(datamunge_image_ImageRef img, int threshold, int min_contiguous,
                                           datamunge_cv_Corner** out, size_t* count) {
  static const int kCircleX[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
  static const int kCircleY[16] = {-3, -3, -2, -1, 0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3};
  const int        w = img.width, h = img.height;
  const size_t     n    = (size_t)w * (size_t)h;
  CornerList       l    = {NULL, 0, 0};
  double*          gray = NULL;
  datamunge_status st;
  int              x, y;
  *out   = NULL;
  *count = 0;
  if (n > (size_t)-1 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  gray = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!gray) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  st = datamunge_cv_to_double_luma(img.data, w, h, img.mode, gray);
  for (y = 3; st == DATAMUNGE_OK && y < h - 3; ++y) {
    for (x = 3; x < w - 3; ++x) {
      const double center = gray[(size_t)y * (size_t)w + (size_t)x];
      int          sign[16];
      double       circle_value[16];
      int          best_run = 0, best_start = -1, i, start;
      for (i = 0; i < 16; ++i) {
        const double v  = gray[(size_t)(y + kCircleY[i]) * (size_t)w + (size_t)(x + kCircleX[i])];
        circle_value[i] = v;
        sign[i]         = 0;
        if (v > center + threshold)
          sign[i] = 1;
        else if (v < center - threshold)
          sign[i] = -1;
      }
      for (start = 0; start < 16; ++start) {
        int dir, run = 0;
        if (sign[start] == 0) continue;
        dir = sign[start];
        for (i = 0; i < 16; ++i) {
          if (sign[(start + i) % 16] == dir)
            ++run;
          else
            break;
        }
        if (run > best_run) {
          best_run   = run;
          best_start = start;
        }
      }
      if (best_run >= min_contiguous) {
        double deviation_sum = 0.0;
        for (i = 0; i < best_run; ++i) deviation_sum += fabs(circle_value[(best_start + i) % 16] - center);
        st = corner_push(&l, x, y, deviation_sum / best_run);
        if (st != DATAMUNGE_OK) break;
      }
    }
  }
  datamunge_free(gray);
  return corner_finish(&l, st, out, count);
}
