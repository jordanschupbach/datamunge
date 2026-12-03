/** @file xiaolin_wu_line.c
 *  @brief Validated two-pixel line filtering, viewport mapping and accumulated-ink plots. */
#include <datamunge/algorithms/xiaolin_wu_line.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Growable contribution list. */
typedef struct PixelList {
  datamunge_algorithms_WuPixel* data; /**< Storage. */
  size_t size;                        /**< Used entries. */
  size_t capacity;                    /**< Allocated entries. */
} PixelList;

/** @brief Appends one contribution. */
static datamunge_status push(PixelList* l, int x, int y, double b) {
  if (l->size == l->capacity) {
    size_t cap = l->capacity ? l->capacity * 2 : 16;
    if (cap > SIZE_MAX / sizeof *l->data) return DATAMUNGE_NO_MEMORY;
    datamunge_algorithms_WuPixel* d =
        (datamunge_algorithms_WuPixel*)datamunge_realloc(l->data, cap * sizeof *l->data);
    if (!d) return DATAMUNGE_NO_MEMORY;
    l->data = d;
    l->capacity = cap;
  }
  l->data[l->size].x = x;
  l->data[l->size].y = y;
  l->data[l->size].brightness = b;
  ++l->size;
  return DATAMUNGE_OK;
}

/** @brief Rejects unknown policies. */
static datamunge_status check_policy(int policy) {
  if (policy != DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS && policy != DATAMUNGE_ALGORITHMS_WU_CLIPPED_COLUMNS)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: unknown endpoint policy");
  return DATAMUNGE_OK;
}

/** @brief Rejects coordinates that cannot be rounded to an int pixel with a neighbour. */
static datamunge_status check_coordinate(double value) {
  if (!isfinite(value) || value < (double)INT_MIN + 2 || value > (double)INT_MAX - 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: coordinate is non-finite or outside the safe int range");
  return DATAMUNGE_OK;
}

/** @brief Appends one segment's contributions. */
static datamunge_status line_into(PixelList* l, double x0, double y0, double x1, double y1, int policy) {
  DATAMUNGE_TRY(check_policy(policy));
  DATAMUNGE_TRY(check_coordinate(x0));
  DATAMUNGE_TRY(check_coordinate(y0));
  DATAMUNGE_TRY(check_coordinate(x1));
  DATAMUNGE_TRY(check_coordinate(y1));
  const bool steep = fabs(y1 - y0) > fabs(x1 - x0);
  double t;
  if (steep) {
    t = x0, x0 = y0, y0 = t;
    t = x1, x1 = y1, y1 = t;
  }
  if (x0 > x1) {
    t = x0, x0 = x1, x1 = t;
    t = y0, y0 = y1, y1 = t;
  }
  const double dx = x1 - x0, gradient = dx == 0 ? 0 : (y1 - y0) / dx;
  const int start = (int)lround(x0), end = (int)lround(x1);
  for (int x = start; x <= end; ++x) {
    double weight = 1.0;
    if (!(policy == DATAMUNGE_ALGORITHMS_WU_FULL_COLUMNS || dx == 0)) {
      const double hi = x + 0.5 < x1 ? x + 0.5 : x1;
      const double lo = x0 < x - 0.5 ? x - 0.5 : x0;
      const double w = hi - lo;
      weight = 0.0 < w ? w : 0.0;
    }
    if (weight == 0) continue;
    const double minor = y0 + gradient * ((double)x - x0);
    const int lower = (int)floor(minor);
    const double fraction = minor - lower;
    if (steep) {
      DATAMUNGE_TRY(push(l, lower, x, weight * (1 - fraction)));
      DATAMUNGE_TRY(push(l, lower + 1, x, weight * fraction));
    } else {
      DATAMUNGE_TRY(push(l, x, lower, weight * (1 - fraction)));
      DATAMUNGE_TRY(push(l, x, lower + 1, weight * fraction));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Hands a list to the caller, or frees it on failure. */
static datamunge_status finish(PixelList* l, datamunge_status st, datamunge_algorithms_WuPixel** out, size_t* count) {
  if (st != DATAMUNGE_OK) {
    datamunge_free(l->data);
    return st;
  }
  *out = l->data;
  *count = l->size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_xiaolin_wu_line(double x0, double y0, double x1, double y1, int policy,
                                                      datamunge_algorithms_WuPixel** out, size_t* count) {
  PixelList l = {NULL, 0, 0};
  *out = NULL;
  *count = 0;
  return finish(&l, line_into(&l, x0, y0, x1, y1, policy), out, count);
}

datamunge_status datamunge_algorithms_wu_check_viewport(int policy, int width, int height) {
  DATAMUNGE_TRY(check_policy(policy));
  if (width < 4 || height < 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: viewport dimensions must be at least four");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_wu_scale_coordinates(double* values, size_t n, int extent) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: coordinates must be finite numeric cells");
  if (n == 0) return DATAMUNGE_OK;
  double lo = values[0], hi = values[0];
  for (size_t i = 1; i < n; ++i) {
    if (values[i] < lo) lo = values[i];
    if (!(values[i] < hi)) hi = values[i];
  }
  const double span = hi - lo;
  for (size_t i = 0; i < n; ++i) {
    const double value = values[i];
    const double fraction = hi == lo         ? 0.5
                            : isfinite(span) ? (value - lo) / span
                                             : (value * 0.5 - lo * 0.5) / (hi * 0.5 - lo * 0.5);
    values[i] = 1 + fraction * (extent - 3);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_wu_polyline_scaled(const double* x, const double* y, size_t n, int policy,
                                                         datamunge_algorithms_WuPixel** out, size_t* count) {
  PixelList l = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  *out = NULL;
  *count = 0;
  if (n == 1) return finish(&l, line_into(&l, x[0], y[0], x[0], y[0], policy), out, count);
  for (size_t i = 1; i < n && st == DATAMUNGE_OK; ++i) st = line_into(&l, x[i - 1], y[i - 1], x[i], y[i], policy);
  return finish(&l, st, out, count);
}

datamunge_status datamunge_algorithms_wu_polyline(const double* x, const double* y, size_t n, int width, int height,
                                                  int policy, datamunge_algorithms_WuPixel** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_wu_check_viewport(policy, width, height));
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / (2 * sizeof(double))) return DATAMUNGE_NO_MEMORY;
  double* xs = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!xs) return DATAMUNGE_NO_MEMORY;
  double* ys = xs + n;
  memcpy(xs, x, n * sizeof(double));
  memcpy(ys, y, n * sizeof(double));
  datamunge_status st = datamunge_algorithms_wu_scale_coordinates(xs, n, width);
  if (st == DATAMUNGE_OK) st = datamunge_algorithms_wu_scale_coordinates(ys, n, height);
  if (st == DATAMUNGE_OK) st = datamunge_algorithms_wu_polyline_scaled(xs, ys, n, policy, out, count);
  datamunge_free(xs);
  return st;
}

/** @brief (x, y) order of two contributions. */
static int key_less(const datamunge_algorithms_WuPixel* a, const datamunge_algorithms_WuPixel* b) {
  return a->x < b->x || (a->x == b->x && a->y < b->y);
}

/** @brief Stable merge sort of indices by (x, y). */
static void merge_sort(size_t* idx, size_t* tmp, size_t n, const datamunge_algorithms_WuPixel* p) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(idx, tmp, h, p);
  merge_sort(idx + h, tmp, n - h, p);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = key_less(&p[idx[j]], &p[idx[i]]) ? idx[j++] : idx[i++];
  while (i < h) tmp[k++] = idx[i++];
  while (j < n) tmp[k++] = idx[j++];
  memcpy(idx, tmp, n * sizeof *idx);
}

void datamunge_algorithms_WuPixelTable_free(datamunge_algorithms_WuPixelTable* t) {
  if (!t) return;
  datamunge_free(t->x);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_wu_pixel_table(const datamunge_algorithms_WuPixel* pixels, size_t n,
                                                     datamunge_algorithms_WuPixelTable* out) {
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i < n; ++i) {
    const double b = pixels[i].brightness;
    if (!isfinite(b) || b < 0 || b > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: contribution brightness must be finite and in [0,1]");
  }
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / (3 * sizeof(double)) || n > SIZE_MAX / (2 * sizeof(size_t))) return DATAMUNGE_NO_MEMORY;
  size_t* idx = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  double* block = (double*)datamunge_alloc(3 * n * sizeof(double));
  if (!idx || !block) {
    datamunge_free(idx);
    datamunge_free(block);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  merge_sort(idx, idx + n, n, pixels);
  size_t rows = 0;
  for (size_t k = 0; k < n; ++k) {
    const datamunge_algorithms_WuPixel* p = &pixels[idx[k]];
    if (rows == 0 || block[rows - 1] != p->x || block[n + rows - 1] != p->y) {
      block[rows] = p->x;
      block[n + rows] = p->y;
      block[2 * n + rows] = 0.0;
      ++rows;
    }
    block[2 * n + rows - 1] += p->brightness;
  }
  datamunge_free(idx);
  /* Compact the three columns to rows entries each. */
  memmove(block + rows, block + n, rows * sizeof(double));
  memmove(block + 2 * rows, block + 2 * n, rows * sizeof(double));
  out->x = block;
  out->y = block + rows;
  out->weight = block + 2 * rows;
  out->rows = rows;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_wu_pixel_plot(datamunge_plot_PlotBuilder* p,
                                                    const datamunge_algorithms_WuPixel* pixels, size_t n) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Wu: cannot plot an empty pixel set");
  datamunge_algorithms_WuPixelTable t;
  DATAMUNGE_TRY(datamunge_algorithms_wu_pixel_table(pixels, n, &t));
  double xmin = t.x[0], xmax = t.x[0], ymin = t.y[0], ymax = t.y[0];
  for (size_t i = 1; i < t.rows; ++i) {
    if (t.x[i] < xmin) xmin = t.x[i];
    if (xmax < t.x[i]) xmax = t.x[i];
    if (t.y[i] < ymin) ymin = t.y[i];
    if (ymax < t.y[i]) ymax = t.y[i];
  }
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  datamunge_status s = datamunge_plot_PlotSettings_set_x_limits(st, xmin - 0.5, xmax + 0.5);
  if (s == DATAMUNGE_OK) s = datamunge_plot_PlotSettings_set_y_limits(st, ymin - 0.5, ymax + 0.5);
  if (s == DATAMUNGE_OK) {
    st->show_grid = false;
    s = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("pixel x"));
  }
  if (s == DATAMUNGE_OK) s = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("pixel y"));
  for (size_t i = 0; i < t.rows && s == DATAMUNGE_OK; ++i) {
    const double w = t.weight[i] < 1.0 ? t.weight[i] : 1.0;
    const int grey = (unsigned char)lround(255 * (1 - w));
    const datamunge_plot_RGB c = {grey, grey, grey, 1.0};
    const double px[4] = {t.x[i] - 0.5, t.x[i] + 0.5, t.x[i] + 0.5, t.x[i] - 0.5};
    const double py[4] = {t.y[i] - 0.5, t.y[i] - 0.5, t.y[i] + 0.5, t.y[i] + 0.5};
    s = datamunge_plot_polygon(p, px, 4, py, 4, c, true);
  }
  datamunge_algorithms_WuPixelTable_free(&t);
  return s;
}
