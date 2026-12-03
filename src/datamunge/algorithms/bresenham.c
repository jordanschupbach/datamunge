/** @file bresenham.c
 *  @brief All-octant integer Bresenham recurrence with optional decision records. */
#include <datamunge/algorithms/bresenham.h>
#include <datamunge/base/alloc.h>

#include <string.h>

static int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

uint64_t datamunge_algorithms_bresenham_point_count(int x0, int y0, int x1, int y1) {
  const int64_t ax = abs64((int64_t)x1 - x0), ay = abs64((int64_t)y1 - y0);
  return (uint64_t)(ax < ay ? ay : ax) + 1;
}

void datamunge_algorithms_BresenhamTrace_free(datamunge_algorithms_BresenhamTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->points);
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

/* Capacity limits of the C++ vectors the results are copied into (element sizes 8 and 32). */
#define POINT_LIMIT ((uint64_t)PTRDIFF_MAX / 8u)
#define STEP_LIMIT ((uint64_t)PTRDIFF_MAX / 32u)

static datamunge_status raster(int x0, int y0, int x1, int y1, size_t max_points, bool record,
                               datamunge_algorithms_BresenhamTrace* trace) {
  memset(trace, 0, sizeof *trace);
  trace->dx = abs64((int64_t)x1 - x0);
  trace->dy = abs64((int64_t)y1 - y0);
  const uint64_t count = datamunge_algorithms_bresenham_point_count(x0, y0, x1, y1);
  if ((max_points && count > max_points) || count > POINT_LIMIT || count > SIZE_MAX / sizeof(datamunge_algorithms_GridPoint))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Bresenham output exceeds point limit or vector capacity");
  if (record && (count > STEP_LIMIT || count > SIZE_MAX / sizeof(datamunge_algorithms_BresenhamStep)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Bresenham trace exceeds vector capacity");
  if (record) {
    trace->steps = (datamunge_algorithms_BresenhamStep*)datamunge_alloc((size_t)count * sizeof *trace->steps);
    if (!trace->steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Bresenham: out of memory");
  }
  trace->points = (datamunge_algorithms_GridPoint*)datamunge_alloc((size_t)count * sizeof *trace->points);
  if (!trace->points) {
    datamunge_algorithms_BresenhamTrace_free(trace);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Bresenham: out of memory");
  }
  const int sx = x0 < x1 ? 1 : -1, sy = y0 < y1 ? 1 : -1;
  int64_t error = trace->dx - trace->dy;
  for (;;) {
    datamunge_algorithms_GridPoint p = {x0, y0};
    trace->points[trace->point_count++] = p;
    const bool terminal = x0 == x1 && y0 == y1;
    const int64_t doubled = 2 * error;
    const bool step_x = !terminal && doubled >= -trace->dy;
    const bool step_y = !terminal && doubled <= trace->dx;
    if (record) {
      datamunge_algorithms_BresenhamStep* s = &trace->steps[trace->step_count++];
      s->point = p;
      s->error = error;
      s->doubled_error = doubled;
      s->step_x = step_x;
      s->step_y = step_y;
      s->terminal = terminal;
      trace->x_moves += step_x;
      trace->y_moves += step_y;
      trace->diagonal_moves += step_x && step_y;
    }
    if (terminal) break;
    if (step_x) {
      error -= trace->dy;
      x0 += sx;
    }
    if (step_y) {
      error += trace->dx;
      y0 += sy;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bresenham_line(int x0, int y0, int x1, int y1, datamunge_algorithms_GridPoint** points,
                                                     size_t* count) {
  datamunge_algorithms_BresenhamTrace trace;
  *points = NULL;
  *count = 0;
  DATAMUNGE_TRY(raster(x0, y0, x1, y1, 0, false, &trace));
  *points = trace.points;
  *count = trace.point_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bresenham_line_trace(int x0, int y0, int x1, int y1, size_t max_points,
                                                           datamunge_algorithms_BresenhamTrace* out) {
  return raster(x0, y0, x1, y1, max_points, true, out);
}
