/** @file hough.c
 *  @brief Hough line and circle transforms (hough.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/cv/detail/gaussian_double.h>
#include <datamunge/cv/hough.h>
#include <math.h>
#include <string.h>

/** @brief Grows a byte array of @p size-byte items to hold one more. */
static datamunge_status grow(void** items, size_t* count, size_t* cap, size_t size) {
  if (*count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    void*        grown;
    if (next > (size_t)-1 / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    grown = datamunge_realloc(*items, next * size);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    *items = grown;
    *cap   = next;
  }
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of @p n items of @p size bytes by descending int votes at byte
 *         offset @p off (the right item goes first only when its votes are larger). */
static datamunge_status sort_by_votes(void* items, size_t n, size_t size, size_t off) {
  unsigned char* a = (unsigned char*)items;
  unsigned char* tmp;
  size_t         width;
  if (n < 2) return DATAMUNGE_OK;
  tmp = (unsigned char*)datamunge_alloc(n * size);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi  = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        int vi, vj;
        memcpy(&vi, a + i * size + off, sizeof vi);
        memcpy(&vj, a + j * size + off, sizeof vj);
        if (vj > vi)
          memcpy(tmp + (k++) * size, a + (j++) * size, size);
        else
          memcpy(tmp + (k++) * size, a + (i++) * size, size);
      }
      if (i < mid) memcpy(tmp + k * size, a + i * size, (mid - i) * size), k += mid - i;
      if (j < hi) memcpy(tmp + k * size, a + j * size, (hi - j) * size);
    }
    memcpy(a, tmp, n * size);
    if (width > n / 2) break;
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

int datamunge_cv_line_endpoints(datamunge_cv_HoughLine line, int image_width, int image_height, int p1[2],
                                int p2[2]) {
  const double cos_t = cos(line.theta);
  const double sin_t = sin(line.theta);
  double       hx[4], hy[4];
  int          hits = 0, k;
  if (fabs(sin_t) > 1e-9) {
    const int xs[2] = {0, image_width - 1};
    for (k = 0; k < 2; ++k) {
      const int    x = xs[k];
      const double y = (line.rho - x * cos_t) / sin_t;
      if (y >= 0.0 && y <= image_height - 1) {
        hx[hits]   = x;
        hy[hits++] = y;
      }
    }
  }
  if (fabs(cos_t) > 1e-9) {
    const int ys[2] = {0, image_height - 1};
    for (k = 0; k < 2; ++k) {
      const int    y = ys[k];
      const double x = (line.rho - y * sin_t) / cos_t;
      if (x >= 0.0 && x <= image_width - 1) {
        hx[hits]   = x;
        hy[hits++] = y;
      }
    }
  }
  if (hits < 2) return 0;
  p1[0] = (int)lround(hx[0]);
  p1[1] = (int)lround(hy[0]);
  p2[0] = (int)lround(hx[hits - 1]);
  p2[1] = (int)lround(hy[hits - 1]);
  return 1;
}

/** @brief Luma of @p img into a fresh buffer (*gray, datamunge_free). */
static datamunge_status luma(datamunge_image_ImageRef img, double** gray) {
  const size_t n = (size_t)img.width * (size_t)img.height;
  if (n > (size_t)-1 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *gray = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!*gray) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  return datamunge_cv_to_double_luma(img.data, img.width, img.height, img.mode, *gray);
}

datamunge_status datamunge_cv_hough_lines(datamunge_image_ImageRef img, int edge_threshold, int min_votes,
                                          int nms_radius, datamunge_cv_HoughLine** out, size_t* count) {
  enum { kNumAngles = 180 };
  const double            kPi = 3.14159265358979323846;
  const int               w = img.width, h = img.height;
  double*                 gray = NULL;
  int*                    acc  = NULL;
  datamunge_cv_HoughLine* items = NULL;
  size_t                  used = 0, cap = 0;
  double                  cos_table[kNumAngles], sin_table[kNumAngles];
  double                  diagonal;
  int                     num_rhos, rho_offset, t, r, x, y;
  datamunge_status        st;
  *out   = NULL;
  *count = 0;
  st     = luma(img, &gray);
  if (st != DATAMUNGE_OK) goto done;
  diagonal   = sqrt((double)w * w + (double)h * h);
  num_rhos   = 2 * (int)ceil(diagonal) + 1;
  rho_offset = num_rhos / 2;
  for (t = 0; t < kNumAngles; ++t) {
    const double theta = t * kPi / kNumAngles;
    cos_table[t]       = cos(theta);
    sin_table[t]       = sin(theta);
  }
  acc = (int*)datamunge_calloc((size_t)kNumAngles * (size_t)num_rhos, sizeof(int));
  if (!acc) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  for (y = 0; y < h; ++y) {
    for (x = 0; x < w; ++x) {
      if (gray[(size_t)y * (size_t)w + (size_t)x] < edge_threshold) continue;
      for (t = 0; t < kNumAngles; ++t) {
        const double rho     = x * cos_table[t] + y * sin_table[t];
        const int    rho_idx = (int)lround(rho) + rho_offset;
        if (rho_idx >= 0 && rho_idx < num_rhos) ++acc[(size_t)t * (size_t)num_rhos + (size_t)rho_idx];
      }
    }
  }
  for (t = 0; t < kNumAngles; ++t) {
    for (r = 0; r < num_rhos; ++r) {
      const int votes  = acc[(size_t)t * (size_t)num_rhos + (size_t)r];
      int       is_max = 1, dt, dr;
      if (votes < min_votes) continue;
      for (dt = -nms_radius; dt <= nms_radius && is_max; ++dt) {
        const int nt = t + dt;
        if (nt < 0 || nt >= kNumAngles) continue;
        for (dr = -nms_radius; dr <= nms_radius; ++dr) {
          int nr;
          if (dt == 0 && dr == 0) continue;
          nr = r + dr;
          if (nr < 0 || nr >= num_rhos) continue;
          if (acc[(size_t)nt * (size_t)num_rhos + (size_t)nr] > votes) {
            is_max = 0;
            break;
          }
        }
      }
      if (is_max) {
        {
          void* grown = items;
          st = grow(&grown, &used, &cap, sizeof *items);
          items = grown;
        }
        if (st != DATAMUNGE_OK) goto done;
        items[used].rho     = (double)(r - rho_offset);
        items[used].theta   = t * kPi / kNumAngles;
        items[used++].votes = votes;
      }
    }
  }
  st = sort_by_votes(items, used, sizeof *items, offsetof(datamunge_cv_HoughLine, votes));
done:
  datamunge_free(gray);
  datamunge_free(acc);
  if (st != DATAMUNGE_OK) {
    datamunge_free(items);
    return st;
  }
  *out   = items;
  *count = used;
  return DATAMUNGE_OK;
}

/** @brief An edge pixel and its gradient angle. */
typedef struct EdgePoint {
  int x;        /**< Column. */
  int y;        /**< Row. */
  double angle; /**< atan2(gy, gx). */
} EdgePoint;

datamunge_status datamunge_cv_hough_circles(datamunge_image_ImageRef img, int min_radius, int max_radius,
                                            double gradient_threshold, int min_votes, int nms_radius,
                                            datamunge_cv_HoughCircle** out, size_t* count) {
  static const int          kGx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
  static const int          kGy[3][3] = {{-1, -2, -1}, {0, 0, 0}, {1, 2, 1}};
  const int                 w = img.width, h = img.height;
  const size_t              n     = (size_t)w * (size_t)h;
  double*                   gray  = NULL;
  int*                      acc   = NULL;
  EdgePoint*                edges = NULL;
  size_t                    edge_count = 0, edge_cap = 0, used = 0, cap = 0, e;
  datamunge_cv_HoughCircle* items = NULL;
  datamunge_status          st;
  int                       x, y, radius;
  *out   = NULL;
  *count = 0;
  if (min_radius <= 0 || max_radius < min_radius)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hough_circles: require 0 < min_radius <= max_radius");
  st = luma(img, &gray);
  if (st != DATAMUNGE_OK) goto done;
  for (y = 1; y < h - 1; ++y) {
    for (x = 1; x < w - 1; ++x) {
      double gx = 0.0, gy = 0.0, magnitude;
      int    ky, kx;
      for (ky = -1; ky <= 1; ++ky) {
        for (kx = -1; kx <= 1; ++kx) {
          const double v = gray[(size_t)(y + ky) * (size_t)w + (size_t)(x + kx)];
          gx += kGx[ky + 1][kx + 1] * v;
          gy += kGy[ky + 1][kx + 1] * v;
        }
      }
      magnitude = sqrt(gx * gx + gy * gy);
      if (magnitude >= gradient_threshold) {
        {
          void* grown = edges;
          st = grow(&grown, &edge_count, &edge_cap, sizeof *edges);
          edges = grown;
        }
        if (st != DATAMUNGE_OK) goto done;
        edges[edge_count].x       = x;
        edges[edge_count].y       = y;
        edges[edge_count++].angle = atan2(gy, gx);
      }
    }
  }
  acc = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!acc || n > (size_t)-1 / sizeof(int)) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  for (radius = min_radius; radius <= max_radius; ++radius) {
    memset(acc, 0, n * sizeof(int));
    for (e = 0; e < edge_count; ++e) {
      const double dx = radius * cos(edges[e].angle);
      const double dy = radius * sin(edges[e].angle);
      const int    c1x = (int)lround(edges[e].x - dx), c1y = (int)lround(edges[e].y - dy);
      const int    c2x = (int)lround(edges[e].x + dx), c2y = (int)lround(edges[e].y + dy);
      if (c1x >= 0 && c1x < w && c1y >= 0 && c1y < h) ++acc[(size_t)c1y * (size_t)w + (size_t)c1x];
      if (c2x >= 0 && c2x < w && c2y >= 0 && c2y < h) ++acc[(size_t)c2y * (size_t)w + (size_t)c2x];
    }
    for (y = 0; y < h; ++y) {
      for (x = 0; x < w; ++x) {
        const int votes  = acc[(size_t)y * (size_t)w + (size_t)x];
        int       is_max = 1, dy, dx;
        if (votes < min_votes) continue;
        for (dy = -nms_radius; dy <= nms_radius && is_max; ++dy) {
          const int ny = y + dy;
          if (ny < 0 || ny >= h) continue;
          for (dx = -nms_radius; dx <= nms_radius; ++dx) {
            int nx;
            if (dx == 0 && dy == 0) continue;
            nx = x + dx;
            if (nx < 0 || nx >= w) continue;
            if (acc[(size_t)ny * (size_t)w + (size_t)nx] > votes) {
              is_max = 0;
              break;
            }
          }
        }
        if (is_max) {
          {
          void* grown = items;
          st = grow(&grown, &used, &cap, sizeof *items);
          items = grown;
        }
          if (st != DATAMUNGE_OK) goto done;
          items[used].cx       = x;
          items[used].cy       = y;
          items[used].radius   = radius;
          items[used++].votes  = votes;
        }
      }
    }
    if (radius == max_radius) break; /* avoid ++ overflow at INT_MAX */
  }
  st = sort_by_votes(items, used, sizeof *items, offsetof(datamunge_cv_HoughCircle, votes));
done:
  datamunge_free(gray);
  datamunge_free(acc);
  datamunge_free(edges);
  if (st != DATAMUNGE_OK) {
    datamunge_free(items);
    return st;
  }
  *out   = items;
  *count = used;
  return DATAMUNGE_OK;
}
