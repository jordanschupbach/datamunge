/** @file dda_line.c
 *  @brief Widened DDA loop, sample diagnostics and overflow-free rational quantization (see dda_line.h). */
#include <datamunge/algorithms/dda_line.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief |v| for a widened difference. */
static uint64_t dda_magnitude(int64_t v) { return (uint64_t)(v < 0 ? -v : v); }

/** @brief Integer and signed fractional pieces of one exact sample. */
typedef struct dda_part {
  int64_t base;
  uint64_t remainder;
  int sign;
} dda_part;

/** @brief start + i*delta/n split into quotient and remainder. */
static dda_part dda_split(int start, int64_t delta, uint64_t i, uint64_t n) {
  dda_part p = {start, 0, 1};
  if (!n) return p;
  const uint64_t product = dda_magnitude(delta) * i;
  p.sign = delta < 0 ? -1 : 1;
  p.base = (int64_t)start + p.sign * (int64_t)(product / n);
  p.remainder = product % n;
  return p;
}

/** @brief Nearest integer with signed ties away from zero. */
static int dda_quantize(dda_part p, uint64_t n) {
  int64_t value = p.base;
  if (p.remainder &&
      (2 * p.remainder > n || (2 * p.remainder == n && ((p.sign > 0 && p.base >= 0) || (p.sign < 0 && p.base <= 0)))))
    value += p.sign;
  return (int)value;
}

/** @brief value minus the split rational sample. */
static double dda_difference(double value, dda_part p, uint64_t n) {
  return (value - (double)p.base) - (n ? p.sign * ((double)p.remainder / (double)n) : 0);
}

/** @brief Checked rounding to int. */
static datamunge_status dda_rounded(double v, int* out) {
  const double r = round(v);
  if (!isfinite(r) || r < INT_MIN || r > INT_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "DDA rounded coordinate outside int");
  *out = (int)r;
  return DATAMUNGE_OK;
}

/** @brief Optional cap and std::vector capacity of elements of @p size bytes. */
static datamunge_status dda_capacity(uint64_t count, size_t limit, size_t size) {
  if ((limit && count > limit) || count > (uint64_t)(PTRDIFF_MAX / size))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DDA complete output exceeds point limit or capacity");
  return DATAMUNGE_OK;
}

/** @brief |a| if larger than m. */
static double dda_maxabs(double m, double a) {
  const double v = fabs(a);
  return m < v ? v : m;
}

/** @brief The accumulating recurrence; @p record captures samples and diagnostics. */
static datamunge_status dda_raster(int x0, int y0, int x1, int y1, size_t limit, int record, datamunge_algorithms_DdaTrace* t) {
  memset(t, 0, sizeof *t);
  t->dx = (int64_t)x1 - x0;
  t->dy = (int64_t)y1 - y0;
  const uint64_t mx = dda_magnitude(t->dx), my = dda_magnitude(t->dy);
  t->steps = mx < my ? my : mx;
  const uint64_t count = t->steps + 1;
  DATAMUNGE_TRY(dda_capacity(count, limit, 2 * sizeof(int)));
  if (record) DATAMUNGE_TRY(dda_capacity(count, limit, sizeof(datamunge_algorithms_DdaSample)));
  t->points = datamunge_alloc((size_t)count * sizeof *t->points);
  if (!t->points) return DATAMUNGE_NO_MEMORY;
  if (record) {
    t->samples = datamunge_alloc((size_t)count * sizeof *t->samples);
    if (!t->samples) {
      datamunge_algorithms_DdaTrace_free(t);
      return DATAMUNGE_NO_MEMORY;
    }
  }
  if (t->steps) {
    t->x_increment = (double)t->dx / (double)t->steps;
    t->y_increment = (double)t->dy / (double)t->steps;
  }
  double x = x0, y = y0;
  for (uint64_t i = 0;; ++i) {
    datamunge_algorithms_DdaPoint p;
    datamunge_status s = dda_rounded(x, &p.x);
    if (s == DATAMUNGE_OK) s = dda_rounded(y, &p.y);
    if (s != DATAMUNGE_OK) {
      datamunge_algorithms_DdaTrace_free(t);
      return s;
    }
    t->points[t->point_count++] = p;
    if (record) {
      const dda_part a = dda_split(x0, t->dx, i, t->steps), b = dda_split(y0, t->dy, i, t->steps);
      datamunge_algorithms_DdaSample q;
      q.index = i;
      q.x = x;
      q.y = y;
      q.point = p;
      q.exact_point.x = dda_quantize(a, t->steps);
      q.exact_point.y = dda_quantize(b, t->steps);
      q.x_drift = dda_difference(x, a, t->steps);
      q.y_drift = dda_difference(y, b, t->steps);
      q.x_error = dda_difference(p.x, a, t->steps);
      q.y_error = dda_difference(p.y, b, t->steps);
      t->differing_samples += p.x != q.exact_point.x || p.y != q.exact_point.y;
      t->roundings += 2;
      t->max_coordinate_error = dda_maxabs(dda_maxabs(t->max_coordinate_error, q.x_error), q.y_error);
      t->max_accumulator_drift = dda_maxabs(dda_maxabs(t->max_accumulator_drift, q.x_drift), q.y_drift);
      t->samples[t->sample_count++] = q;
    }
    if (i == t->steps) break;
    x += t->x_increment;
    y += t->y_increment;
    if (record) t->coordinate_additions += 2;
  }
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_dda_point_count(int x0, int y0, int x1, int y1) {
  const uint64_t a = dda_magnitude((int64_t)x1 - x0), b = dda_magnitude((int64_t)y1 - y0);
  return (a < b ? b : a) + 1;
}

datamunge_status datamunge_algorithms_dda_exact_sample(int x0, int y0, int x1, int y1, uint64_t index,
                                                       datamunge_algorithms_DdaPoint* out) {
  const uint64_t n = datamunge_algorithms_dda_point_count(x0, y0, x1, y1) - 1;
  if (index > n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DDA sample index exceeds steps");
  out->x = dda_quantize(dda_split(x0, (int64_t)x1 - x0, index, n), n);
  out->y = dda_quantize(dda_split(y0, (int64_t)y1 - y0, index, n), n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dda_line(int x0, int y0, int x1, int y1, datamunge_algorithms_DdaPoint** out,
                                               size_t* count) {
  *out = NULL;
  *count = 0;
  datamunge_algorithms_DdaTrace t;
  DATAMUNGE_TRY(dda_raster(x0, y0, x1, y1, 0, 0, &t));
  *out = t.points;
  *count = t.point_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dda_line_trace(int x0, int y0, int x1, int y1, size_t max_points,
                                                     datamunge_algorithms_DdaTrace* out) {
  return dda_raster(x0, y0, x1, y1, max_points, 1, out);
}

void datamunge_algorithms_DdaTrace_free(datamunge_algorithms_DdaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->points);
  datamunge_free(trace->samples);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_dda_line_exact(int x0, int y0, int x1, int y1, size_t max_points,
                                                     datamunge_algorithms_DdaPoint** out, size_t* count) {
  *out = NULL;
  *count = 0;
  const uint64_t total = datamunge_algorithms_dda_point_count(x0, y0, x1, y1), n = total - 1;
  DATAMUNGE_TRY(dda_capacity(total, max_points, 2 * sizeof(int)));
  datamunge_algorithms_DdaPoint* points = datamunge_alloc((size_t)total * sizeof *points);
  if (!points) return DATAMUNGE_NO_MEMORY;
  const int64_t dx = (int64_t)x1 - x0, dy = (int64_t)y1 - y0;
  for (uint64_t i = 0; i < total; ++i) {
    points[i].x = dda_quantize(dda_split(x0, dx, i, n), n);
    points[i].y = dda_quantize(dda_split(y0, dy, i, n), n);
  }
  *out = points;
  *count = (size_t)total;
  return DATAMUNGE_OK;
}
