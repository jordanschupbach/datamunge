/** @file scanline_fill.c
 *  @brief Single checked rasterizer with optional row capture. */
#include <datamunge/algorithms/scanline_fill.h>

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_ScanlineOptions datamunge_algorithms_ScanlineOptions_default(void) {
  datamunge_algorithms_ScanlineOptions o;
  o.min_x = INT_MIN;
  o.max_x = INT_MAX;
  o.min_y = INT_MIN;
  o.max_y = INT_MAX;
  o.max_vertices = 100000;
  o.max_scanlines = 1000000;
  o.max_edge_tests = 10000000;
  o.max_pixels = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

static void sl_row_free(datamunge_algorithms_ScanlineRow* r) {
  datamunge_free(r->crossings);
  datamunge_free(r->paired);
  datamunge_free(r->merged);
}

void datamunge_algorithms_ScanlineRun_free(datamunge_algorithms_ScanlineRun* run) {
  if (!run) return;
  datamunge_free(run->pixels);
  for (size_t i = 0; i < run->row_count; ++i) sl_row_free(&run->rows[i]);
  datamunge_free(run->rows);
  memset(run, 0, sizeof *run);
}

/* Incremental size admission without overflow. */
static datamunge_status sl_admit(size_t used, size_t count, size_t cap) {
  if (count > SIZE_MAX - used || (cap && (used > cap || count > cap - used)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "scanline: capacity/policy");
  return DATAMUNGE_OK;
}

/* std::lerp for long double, per the P0811R3 reference algorithm. */
static long double sl_lerp(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/* Stable insertion/merge sort of crossings (ascending). */
static void sl_sort(long double* v, long double* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const long double x = v[i];
      size_t j = i;
      while (j > 0 && x < v[j - 1]) {
        v[j] = v[j - 1];
        --j;
      }
      v[j] = x;
    }
    return;
  }
  const size_t h = n / 2;
  sl_sort(v, tmp, h);
  sl_sort(v + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

static void* sl_dup(const void* p, size_t bytes) {
  void* q = datamunge_alloc(bytes ? bytes : 1);
  if (q && bytes) memcpy(q, p, bytes);
  return q;
}

datamunge_status datamunge_algorithms_scanline_fill_run(const datamunge_algorithms_Point2D* p, size_t n,
                                                        const datamunge_algorithms_ScanlineOptions* options,
                                                        int capture, datamunge_algorithms_ScanlineRun* out) {
  memset(out, 0, sizeof *out);
  const datamunge_algorithms_ScanlineOptions o =
      options ? *options : datamunge_algorithms_ScanlineOptions_default();
  if (o.min_x > o.max_x || o.min_y > o.max_y)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scanline: reversed clip");
  DATAMUNGE_TRY(sl_admit(0, n, o.max_vertices));
  long double low = 0, high = 0;
  int first = 1;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(p[i].x) || !isfinite(p[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scanline: finite vertices required");
    if (first) {
      low = high = p[i].y;
      first = 0;
    } else {
      const long double y = p[i].y;
      low = y < low ? y : low;
      high = high < y ? y : high;
    }
  }
  if (n < 3) return DATAMUNGE_OK;
  const long double cb = ceill(low - 0.5L), mb = (long double)o.min_y;
  const long double begin = cb < mb ? mb : cb;
  const long double ce = ceill(high - 0.5L), me = (long double)o.max_y + 1;
  const long double end = me < ce ? me : ce;
  if (begin >= end) return DATAMUNGE_OK;
  const uint64_t row_count = (uint64_t)(end - begin);
  if (row_count > SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "scanline: row capacity");
  DATAMUNGE_TRY(sl_admit(0, (size_t)row_count, o.max_scanlines));

  datamunge_status st = DATAMUNGE_OK;
  long double* crossings = (long double*)datamunge_calloc(n, sizeof(long double));
  long double* tmp = (long double*)datamunge_calloc(n, sizeof(long double));
  datamunge_algorithms_ScanlineSpan* paired =
      (datamunge_algorithms_ScanlineSpan*)datamunge_calloc(n, sizeof(datamunge_algorithms_ScanlineSpan));
  datamunge_algorithms_ScanlineSpan* merged =
      (datamunge_algorithms_ScanlineSpan*)datamunge_calloc(n, sizeof(datamunge_algorithms_ScanlineSpan));
  size_t pixel_cap = 0, row_cap = 0, retained = 0;
  if (!crossings || !tmp || !paired || !merged) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "scanline: out of memory");
    goto done;
  }
  for (int64_t y = (int64_t)begin; y < (int64_t)end; ++y) {
    const int row_y = (int)y;
    const long double center = (long double)y + 0.5L;
    size_t nc = 0, np = 0, nm = 0;
    ++out->scanlines;
    for (size_t i = 0; i < n; ++i) {
      st = sl_admit(out->edge_tests, 1, o.max_edge_tests);
      if (st != DATAMUNGE_OK) goto done;
      ++out->edge_tests;
      const datamunge_algorithms_Point2D a = p[i];
      const datamunge_algorithms_Point2D b = p[(i + 1) % n];
      const long double ya = a.y, yb = b.y, ys = center;
      if ((ya <= ys && ys < yb) || (yb <= ys && ys < ya)) {
        long double numerator = ys - ya, denominator = yb - ya, t;
        if (isfinite(numerator) && isfinite(denominator))
          t = numerator / denominator;
        else {
          const long double fa = fabsl(ya), fb = fabsl(yb), fs = fabsl(ys);
          long double scale = fa;
          if (scale < fb) scale = fb;
          if (scale < fs) scale = fs;
          t = (ys / scale - ya / scale) / (yb / scale - ya / scale);
        }
        const long double weighted = (long double)a.x * (yb - ys) + (long double)b.x * (ys - ya);
        const long double x = isfinite(weighted) && isfinite(denominator)
                                  ? weighted / denominator
                                  : sl_lerp((long double)a.x, (long double)b.x, t);
        crossings[nc++] = x;
        ++out->intersections;
      }
    }
    sl_sort(crossings, tmp, nc);
    if (nc % 2) {
      st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "scanline: crossing parity");
      goto done;
    }
    for (size_t k = 0; k < nc; k += 2) {
      const long double ca = ceill(crossings[k] - 0.5L), la = (long double)o.min_x;
      const long double a = ca < la ? la : ca;
      const long double fb = floorl(crossings[k + 1] - 0.5L), lb = (long double)o.max_x;
      const long double b = lb < fb ? lb : fb;
      if (a <= b) {
        paired[np].first = (int)a;
        paired[np].last = (int)b;
        ++np;
      }
    }
    for (size_t k = 0; k < np; ++k) {
      if (nm == 0 || (int64_t)paired[k].first > (int64_t)merged[nm - 1].last + 1)
        merged[nm++] = paired[k];
      else if (merged[nm - 1].last < paired[k].last)
        merged[nm - 1].last = paired[k].last;
    }
    size_t count = 0;
    for (size_t k = 0; k < nm; ++k) {
      const uint64_t c = (uint64_t)((int64_t)merged[k].last - merged[k].first) + 1;
      if (c > SIZE_MAX) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "scanline: span capacity");
        goto done;
      }
      st = sl_admit(count, (size_t)c, 0);
      if (st != DATAMUNGE_OK) goto done;
      count += (size_t)c;
    }
    st = sl_admit(out->pixel_count, count, o.max_pixels);
    if (st != DATAMUNGE_OK) goto done;
    if (capture) {
      st = sl_admit(retained, 1, o.max_trace_entries);
      if (st != DATAMUNGE_OK) goto done;
      ++retained;
      const size_t sizes[3] = {nc, np, nm};
      for (int s = 0; s < 3; ++s) {
        st = sl_admit(retained, sizes[s], o.max_trace_entries);
        if (st != DATAMUNGE_OK) goto done;
        retained += sizes[s];
      }
    }
    if (count > pixel_cap - out->pixel_count) {
      const size_t needed = out->pixel_count + count;
      size_t cap = pixel_cap > SIZE_MAX / 2 ? SIZE_MAX : pixel_cap * 2;
      if (cap < needed) cap = needed;
      if (cap < 64) cap = 64;
      datamunge_algorithms_Pixel* grown =
          cap > SIZE_MAX / sizeof(datamunge_algorithms_Pixel)
              ? NULL
              : (datamunge_algorithms_Pixel*)datamunge_realloc(out->pixels, cap * sizeof(datamunge_algorithms_Pixel));
      if (!grown) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "scanline: out of memory");
        goto done;
      }
      out->pixels = grown;
      pixel_cap = cap;
    }
    for (size_t k = 0; k < nm; ++k)
      for (int64_t x = merged[k].first; x <= (int64_t)merged[k].last; ++x) {
        out->pixels[out->pixel_count].x = (int)x;
        out->pixels[out->pixel_count].y = row_y;
        ++out->pixel_count;
      }
    if (capture) {
      if (out->row_count == row_cap) {
        const size_t cap = row_cap ? row_cap * 2 : 16;
        datamunge_algorithms_ScanlineRow* grown =
            (datamunge_algorithms_ScanlineRow*)datamunge_realloc(out->rows, cap * sizeof *grown);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "scanline: out of memory");
          goto done;
        }
        out->rows = grown;
        row_cap = cap;
      }
      datamunge_algorithms_ScanlineRow row;
      row.y = row_y;
      row.center = center;
      row.crossing_count = nc;
      row.paired_count = np;
      row.merged_count = nm;
      row.crossings = (long double*)sl_dup(crossings, nc * sizeof *crossings);
      row.paired = (datamunge_algorithms_ScanlineSpan*)sl_dup(paired, np * sizeof *paired);
      row.merged = (datamunge_algorithms_ScanlineSpan*)sl_dup(merged, nm * sizeof *merged);
      if (!row.crossings || !row.paired || !row.merged) {
        sl_row_free(&row);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "scanline: out of memory");
        goto done;
      }
      out->rows[out->row_count++] = row;
    }
  }
done:
  datamunge_free(crossings);
  datamunge_free(tmp);
  datamunge_free(paired);
  datamunge_free(merged);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ScanlineRun_free(out);
  return st;
}
