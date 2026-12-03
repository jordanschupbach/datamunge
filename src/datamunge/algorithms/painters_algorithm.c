/** @file painters_algorithm.c
 *  @brief Stable depth ordering (merge sort) and clipped overdraw renderer (see painters_algorithm.h). */
#include <datamunge/algorithms/painters_algorithm.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Stable merge sort of indices by descending depth (tmp holds n entries). */
static void pa_merge_sort(int* a, int* tmp, size_t n, const double* depths) {
  if (n < 2) return;
  const size_t mid = n / 2;
  pa_merge_sort(a, tmp, mid, depths);
  pa_merge_sort(a + mid, tmp, n - mid, depths);
  size_t i = 0, j = mid, k = 0;
  while (i < mid && j < n) {
    if (depths[a[j]] > depths[a[i]]) tmp[k++] = a[j++];
    else tmp[k++] = a[i++];
  }
  while (i < mid) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Validates and orders the depths. */
static datamunge_status pa_order(const double* depths, size_t n, int* order) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "painter index range");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(depths[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "painter nonfinite depth");
  for (size_t i = 0; i < n; ++i) order[i] = (int)i;
  if (n < 2) return DATAMUNGE_OK;
  int* tmp = (int*)datamunge_alloc(n * sizeof *tmp);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "painter: out of memory");
  pa_merge_sort(order, tmp, n, depths);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_painter_order(const double* depths, size_t n, int* order) {
  return pa_order(depths, n, order);
}

void datamunge_algorithms_PainterTrace_free(datamunge_algorithms_PainterTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->order);
  datamunge_free(trace->raster);
  datamunge_free(trace->writes);
  memset(trace, 0, sizeof *trace);
}

/** @brief Shared renderer; optionally records each assignment. */
static datamunge_status pa_render(const datamunge_algorithms_DepthRect* rects, size_t n, int width, int height,
                                  bool capture, size_t cap, datamunge_algorithms_PainterTrace* t) {
  if (width < 0 || height < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "painter negative dimensions");
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "painter index range");
  double* depths = (double*)datamunge_alloc(n * sizeof *depths);
  t->order = (int*)datamunge_alloc(n * sizeof *t->order);
  if (!depths || !t->order) {
    datamunge_free(depths);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "painter: out of memory");
  }
  for (size_t i = 0; i < n; ++i) depths[i] = rects[i].depth;
  t->order_size = n;
  datamunge_status s = pa_order(depths, n, t->order);
  datamunge_free(depths);
  if (s != DATAMUNGE_OK) return s;
  const size_t max_ints = (size_t)PTRDIFF_MAX / sizeof(int);
  if (width && (size_t)height > max_ints / (size_t)width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "painter raster size");
  const size_t cells = (size_t)height * (size_t)width;
  t->raster = (int*)datamunge_calloc(cells ? cells : 1, sizeof(int));
  if (!t->raster) return datamunge_error(DATAMUNGE_NO_MEMORY, "painter: out of memory");
  t->width = width;
  t->height = height;
  size_t capacity = 0;
  for (size_t k = 0; k < n; ++k) {
    const int idx = t->order[k];
    const datamunge_algorithms_DepthRect* r = &rects[idx];
    const int ylo = r->y0 > 0 ? r->y0 : 0, yhi = r->y1 < height - 1 ? r->y1 : height - 1;
    const int xlo = r->x0 > 0 ? r->x0 : 0, xhi = r->x1 < width - 1 ? r->x1 : width - 1;
    for (int y = ylo; y <= yhi; ++y)
      for (int x = xlo; x <= xhi; ++x) {
        int* cell = &t->raster[(size_t)y * (size_t)width + (size_t)x];
        if (capture) {
          if (cap && t->write_count >= cap)
            return datamunge_error(DATAMUNGE_LENGTH_ERROR, "painter write history cap");
          if (t->write_count == capacity) {
            const size_t grow = capacity ? capacity * 2 : 16;
            if (grow > SIZE_MAX / sizeof *t->writes) return datamunge_error(DATAMUNGE_NO_MEMORY, "painter: out of memory");
            datamunge_algorithms_PainterWrite* w =
                (datamunge_algorithms_PainterWrite*)datamunge_realloc(t->writes, grow * sizeof *w);
            if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, "painter: out of memory");
            t->writes = w;
            capacity = grow;
          }
          const datamunge_algorithms_PainterWrite pw = {(size_t)idx, x, y, *cell, r->color};
          t->writes[t->write_count++] = pw;
        }
        *cell = r->color;
      }
  }
  return DATAMUNGE_OK;
}

/** @brief Runs the renderer into @p out, zeroing it on failure. */
static datamunge_status pa_run(const datamunge_algorithms_DepthRect* rects, size_t n, int width, int height,
                               bool capture, size_t cap, datamunge_algorithms_PainterTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s = pa_render(rects, n, width, height, capture, cap, out);
  if (s != DATAMUNGE_OK) datamunge_algorithms_PainterTrace_free(out);
  return s;
}

datamunge_status datamunge_algorithms_painter_render(const datamunge_algorithms_DepthRect* rects, size_t n, int width,
                                                     int height, datamunge_algorithms_PainterTrace* out) {
  return pa_run(rects, n, width, height, false, 0, out);
}

datamunge_status datamunge_algorithms_painter_trace(const datamunge_algorithms_DepthRect* rects, size_t n, int width,
                                                    int height, size_t max_writes,
                                                    datamunge_algorithms_PainterTrace* out) {
  return pa_run(rects, n, width, height, true, max_writes, out);
}
