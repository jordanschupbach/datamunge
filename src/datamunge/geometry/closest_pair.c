/** @file closest_pair.c
 *  @brief Shared checked pair scan, trace collection and original rectangle generator. */
#include <datamunge/geometry/closest_pair.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <float.h>
#include <stdbool.h>
#include <string.h>

/** @brief Load a point from the leading bytes of a record without aliasing its type. */
static datamunge_geometry_Point2D point_at(datamunge_geometry_ClosestPairPoints points, size_t i) {
  datamunge_geometry_Point2D p;
  memcpy(&p, (const unsigned char*)points.data + i * points.stride, sizeof p);
  return p;
}

/** @brief Validate the view and every coordinate before checking the complete pair-work cap. */
static datamunge_status validate_points(
    datamunge_geometry_ClosestPairPoints points, size_t max_visits) {
  const size_t n = points.count;
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: need at least 2 points");
  if (!points.data || points.stride < sizeof(datamunge_geometry_Point2D))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: invalid point view");
  if (n - 1 > (SIZE_MAX - sizeof(datamunge_geometry_Point2D)) / points.stride)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closest_pair: point view extent overflow");
  for (size_t i = 0; i < n; ++i) {
    const datamunge_geometry_Point2D p = point_at(points, i);
    if (!isfinite(p.x) || !isfinite(p.y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: nonfinite coordinate");
  }
  size_t a = n, b = n - 1;
  if (a % 2 == 0) a /= 2;
  else b /= 2;
  if (a > SIZE_MAX / b)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closest_pair: complete pair count overflow");
  if (max_visits && a * b > max_visits)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closest_pair: complete pair-work cap exceeded");
  return DATAMUNGE_OK;
}

/** @brief Reserve trace storage on demand and add the current incumbent. */
static datamunge_status record_improvement(
    datamunge_geometry_ClosestPairTrace* trace, size_t* capacity, size_t max_records) {
  const size_t index = trace->work.improvements - 1;
  if (max_records && index >= max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closest_pair: actual improvement-record cap exceeded");
  if (index == *capacity) {
    const size_t max_capacity = SIZE_MAX / sizeof *trace->improvements;
    if (*capacity == max_capacity)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "closest_pair: improvement storage capacity exceeded");
    size_t next = *capacity > max_capacity / 2 ? max_capacity : *capacity * 2;
    if (!next) next = 8;
    if (next > max_capacity) next = max_capacity;
    if (max_records && next > max_records) next = max_records;
    datamunge_geometry_ClosestPairImprovement* records =
        datamunge_realloc(trace->improvements, next * sizeof *records);
    if (!records)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "closest_pair: cannot allocate improvement records");
    trace->improvements = records;
    *capacity = next;
  }
  trace->improvements[index] = (datamunge_geometry_ClosestPairImprovement){
      trace->work.pair_visits, trace->result.first, trace->result.second, trace->result.distance};
  return DATAMUNGE_OK;
}

/** @brief Visit all original pairs once. The checked pair count bounds every work counter. */
static datamunge_status scan_points(
    datamunge_geometry_ClosestPairPoints points, datamunge_geometry_ClosestPairOptions options,
    bool record, datamunge_geometry_ClosestPairTrace* trace) {
  DATAMUNGE_TRY(validate_points(points, options.max_pair_visits));
  trace->work.validated_points = points.count;
  size_t capacity = 0;
  for (size_t i = 0; i < points.count; ++i) {
    const datamunge_geometry_Point2D a = point_at(points, i);
    for (size_t j = i + 1; j < points.count; ++j) {
      const datamunge_geometry_Point2D b = point_at(points, j);
      const long double dx = (long double)a.x - b.x;
      const long double dy = (long double)a.y - b.y;
      if (!isfinite(dx) || !isfinite(dy))
        return datamunge_error(DATAMUNGE_OVERFLOW, "closest_pair: nonfinite widened arithmetic");
      const long double distance = hypotl(dx, dy);
      if (!isfinite(distance))
        return datamunge_error(DATAMUNGE_OVERFLOW, "closest_pair: nonfinite widened arithmetic");
      ++trace->work.pair_visits;
      ++trace->work.distance_evaluations;
      if (distance == 0) ++trace->work.zero_pairs;
      if (trace->work.pair_visits == 1 || distance < trace->result.distance) {
        trace->result = (datamunge_geometry_ClosestPairSelection){i, j, a, b, distance};
        ++trace->work.improvements;
        if (record) DATAMUNGE_TRY(record_improvement(trace, &capacity, options.max_improvements));
      } else if (distance == trace->result.distance) {
        ++trace->work.ties;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_closest_pair_indexed(
    datamunge_geometry_ClosestPairPoints points, const datamunge_geometry_ClosestPairOptions* options,
    datamunge_geometry_ClosestPairSelection* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: missing result");
  datamunge_geometry_ClosestPairTrace trace = {0};
  DATAMUNGE_TRY(scan_points(points, options ? *options : (datamunge_geometry_ClosestPairOptions){0}, false, &trace));
  *out = trace.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_closest_pair(
    datamunge_geometry_ClosestPairPoints points, datamunge_geometry_ClosestPairResult* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: missing result");
  datamunge_geometry_ClosestPairSelection selected;
  DATAMUNGE_TRY(datamunge_geometry_closest_pair_indexed(points, NULL, &selected));
  if (selected.distance > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "closest_pair: selected distance exceeds double range");
  *out = (datamunge_geometry_ClosestPairResult){selected.a, selected.b, (double)selected.distance};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_closest_pair_trace(
    datamunge_geometry_ClosestPairPoints points, const datamunge_geometry_ClosestPairOptions* options,
    datamunge_geometry_ClosestPairTrace* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closest_pair: missing trace");
  datamunge_geometry_ClosestPairTrace trace = {0};
  datamunge_status status = scan_points(
      points, options ? *options : (datamunge_geometry_ClosestPairOptions){0}, true, &trace);
  if (status == DATAMUNGE_OK) *out = trace;
  else datamunge_geometry_ClosestPairTrace_free(&trace);
  return status;
}

void datamunge_geometry_ClosestPairTrace_free(datamunge_geometry_ClosestPairTrace* out) {
  if (out) {
    datamunge_free(out->improvements);
    memset(out, 0, sizeof *out);
  }
}

/** @brief Check that a half-open interval has an ordered finite double-width span. */
static bool valid_interval(double low, double high) {
  return isfinite(low) && isfinite(high) && low < high && (long double)high - low <= DBL_MAX;
}

/** @brief Map two MT19937 words to one coordinate using the original accumulation order. */
static datamunge_status draw_interval(
    datamunge_random_MersenneTwister32* engine, double low, double high, double* out) {
  const double first = datamunge_random_MersenneTwister32_next(engine);
  const double second = datamunge_random_MersenneTwister32_next(engine);
  const double radix = 0x1p32;
  double unit = (first + second * radix) / (radix * radix);
  if (unit >= 1.0) unit = nextafter(1.0, 0.0);
  const double value = unit * (high - low) + low;
  if (!isfinite(value))
    return datamunge_error(DATAMUNGE_OVERFLOW, "rectangle points: nonfinite draw");
  const double interior = nextafter(high, low);
  *out = value < low ? low : value > interior ? interior : value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_uniform_rectangle_points(
    size_t count, uint32_t seed, double x_min, double x_max, double y_min, double y_max,
    datamunge_geometry_Point2D** out) {
  if (!out || !valid_interval(x_min, x_max) || !valid_interval(y_min, y_max))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rectangle points: invalid finite interval");
  if (count > (size_t)PTRDIFF_MAX / sizeof(datamunge_geometry_Point2D))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rectangle points: count exceeds capacity");
  if (!count) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  datamunge_geometry_Point2D* points = datamunge_alloc(count * sizeof *points);
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "rectangle points: cannot allocate points");
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  for (size_t i = 0; i < count; ++i) {
    datamunge_status status = draw_interval(&engine, x_min, x_max, &points[i].x);
    if (status == DATAMUNGE_OK) status = draw_interval(&engine, y_min, y_max, &points[i].y);
    if (status != DATAMUNGE_OK) {
      datamunge_free(points);
      return status;
    }
  }
  *out = points;
  return DATAMUNGE_OK;
}
