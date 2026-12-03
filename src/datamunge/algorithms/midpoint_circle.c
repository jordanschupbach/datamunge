/* Canonical midpoint circle producer with optional step capture and a residual study. */
#include <datamunge/algorithms/midpoint_circle.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_CirclePoint Point;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status validate(int cx, int cy, int r) {
  if (r < 0) return DATAMUNGE_OK;
  const int centres[2] = {cx, cy};
  for (int k = 0; k < 2; ++k)
    if ((int64_t)centres[k] - r < INT_MIN || (int64_t)centres[k] + r > INT_MAX)
      return datamunge_error(DATAMUNGE_OVERFLOW, "midpoint circle coordinate range");
  return DATAMUNGE_OK;
}

static datamunge_status produce(int cx, int cy, int r, datamunge_algorithms_MidpointCircleTrace* trace, size_t limit,
                                datamunge_algorithms_MidpointCircleAnalysis* out) {
  DATAMUNGE_TRY(validate(cx, cy, r));
  if (trace) {
    if (limit && limit < 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "midpoint circle capture inputs");
    trace->cx = cx;
    trace->cy = cy;
    trace->radius = r;
    trace->captured_entries = 3;
  }
  if (r < 0) return DATAMUNGE_OK;
  size_t point_cap = 0, step_cap = 0;
  int x = r, y = 0;
  int64_t d = 1 - (int64_t)r;
  while (x >= y) {
    if ((size_t)PTRDIFF_MAX / sizeof(Point) - out->point_count < 8)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "midpoint circle output geometry");
    if (trace) {
      if (trace->captured_entries > SIZE_MAX - 9 ||
          (limit && (trace->captured_entries > limit || limit - trace->captured_entries < 9)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "midpoint circle complete capture");
      trace->captured_entries += 9;
    }
    const int oldx = x, oldy = y;
    const int64_t oldd = d;
    const size_t first = out->point_count;
    const bool east = d < 0;
    const Point points[8] = {{cx + x, cy + y}, {cx - x, cy + y}, {cx + x, cy - y}, {cx - x, cy - y},
                             {cx + y, cy + x}, {cx - y, cy + x}, {cx + y, cy - x}, {cx - y, cy - x}};
    DATAMUNGE_TRY(reserve((void**)&out->points, &point_cap, out->point_count + 8, sizeof(Point)));
    memcpy(out->points + out->point_count, points, sizeof points);
    out->point_count += 8;
    ++out->iterations;
    ++y;
    if (east) {
      d += 2 * (int64_t)y + 1;
      ++out->east_steps;
    } else {
      --x;
      d += 2 * ((int64_t)y - x) + 1;
      ++out->southeast_steps;
    }
    if (trace) {
      DATAMUNGE_TRY(reserve((void**)&trace->steps, &step_cap, trace->step_count + 1, sizeof *trace->steps));
      datamunge_algorithms_MidpointCircleStep s = {oldx, oldy, oldd, east, x, y, d, first};
      trace->steps[trace->step_count++] = s;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MidpointCircleAnalysis_free(datamunge_algorithms_MidpointCircleAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->points);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_MidpointCircleTrace_free(datamunge_algorithms_MidpointCircleTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_MidpointCircleAnalysis_free(&trace->analysis);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_MidpointCircleStudy_free(datamunge_algorithms_MidpointCircleStudy* study) {
  if (!study) return;
  datamunge_algorithms_MidpointCircleAnalysis_free(&study->analysis);
  datamunge_free(study->unique_points);
  datamunge_free(study->radial_errors);
  memset(study, 0, sizeof *study);
}

datamunge_status datamunge_algorithms_midpoint_circle_analyze(int cx, int cy, int r,
                                                              datamunge_algorithms_MidpointCircleAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(cx, cy, r, NULL, 0, out);
  if (st) datamunge_algorithms_MidpointCircleAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_midpoint_circle_trace(int cx, int cy, int r, size_t max_entries,
                                                            datamunge_algorithms_MidpointCircleTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(cx, cy, r, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_MidpointCircleTrace_free(out);
  return st;
}

static int compare_points(const void* pa, const void* pb) {
  const Point* a = (const Point*)pa;
  const Point* b = (const Point*)pb;
  if (a->first != b->first) return a->first < b->first ? -1 : 1;
  if (a->second != b->second) return a->second < b->second ? -1 : 1;
  return 0;
}

datamunge_status datamunge_algorithms_midpoint_circle_study(int cx, int cy, int r,
                                                            datamunge_algorithms_MidpointCircleStudy* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = datamunge_algorithms_midpoint_circle_analyze(cx, cy, r, &out->analysis);
  if (st) return st;
  const size_t n = out->analysis.point_count;
  out->unique_points = (Point*)datamunge_alloc(n * sizeof(Point));
  if (!out->unique_points) {
    datamunge_algorithms_MidpointCircleStudy_free(out);
    return no_memory();
  }
  if (n) memcpy(out->unique_points, out->analysis.points, n * sizeof(Point));
  /* Equal points are identical, so the unique sorted result does not depend on the sort. */
  qsort(out->unique_points, n, sizeof(Point), compare_points);
  size_t u = 0;
  for (size_t i = 0; i < n; ++i)
    if (!u || compare_points(&out->unique_points[u - 1], &out->unique_points[i]) != 0)
      out->unique_points[u++] = out->unique_points[i];
  out->unique_count = u;
  out->duplicate_emissions = n - u;
  out->radial_errors = (double*)datamunge_alloc(u * sizeof(double));
  if (!out->radial_errors) {
    datamunge_algorithms_MidpointCircleStudy_free(out);
    return no_memory();
  }
  for (size_t i = 0; i < u; ++i) {
    const double error =
        fabs(hypot((double)out->unique_points[i].first - cx, (double)out->unique_points[i].second - cy) - r);
    out->radial_errors[i] = error;
    out->maximum_radial_error = out->maximum_radial_error < error ? error : out->maximum_radial_error;
  }
  return DATAMUNGE_OK;
}

int datamunge_algorithms_midpoint_circle_demo_radius(void) { return 12; }
