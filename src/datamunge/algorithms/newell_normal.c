/** @file newell_normal.c
 *  @brief Translated wide cyclic Newell producer and centroid-plane diagnostics.
 */
#include <datamunge/algorithms/newell_normal.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status nw_narrow(long double value, double* out) {
  double result = (double)value;
  if (!isfinite(value) || !isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "Newell: nonfinite output");
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Euclidean length of three long doubles, scaled by the largest magnitude. */
static long double nw_length3(long double x, long double y, long double z) {
  x = fabsl(x);
  y = fabsl(y);
  z = fabsl(z);
  long double m = x < y ? y : x;
  if (m < z) m = z;
  if (m == 0) return 0;
  const long double a = x / m, b = y / m, c = z / m;
  return m * sqrtl(a * a + b * b + c * c);
}

datamunge_status datamunge_algorithms_newell_analyze(const double* poly, size_t n, size_t cap,
                                                     datamunge_algorithms_NewellEdge* edges, double* distances,
                                                     long double origin_out[3], size_t* captured,
                                                     datamunge_algorithms_NewellAnalysis* a) {
  for (size_t i = 0; i < 3 * n; ++i)
    if (!isfinite(poly[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newell: finite complete coordinates required");
  if (n > (SIZE_MAX - 3) / 5) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newell: complete history geometry");
  long double origin[3] = {0, 0, 0};
  if (n)
    for (int k = 0; k < 3; ++k) origin[k] = poly[k];
  if (edges) {
    if (cap && 3 + 5 * n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newell: complete capture policy");
    if (captured) *captured = 3 + 5 * n;
  }
  if (origin_out)
    for (int k = 0; k < 3; ++k) origin_out[k] = origin[k];
  memset(a, 0, sizeof *a);
  long double sum[3] = {0, 0, 0}, centroid[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    datamunge_algorithms_NewellEdge e;
    e.index = i;
    e.next = (i + 1) % n;
    for (int k = 0; k < 3; ++k) {
      e.from[k] = (long double)poly[3 * i + k] - origin[k];
      e.to[k] = (long double)poly[3 * e.next + k] - origin[k];
      centroid[k] += e.from[k];
      if (!isfinite(e.from[k]) || !isfinite(e.to[k]) || !isfinite(centroid[k]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "Newell: wide translation/centroid overflow");
    }
    for (int k = 0; k < 3; ++k) {
      e.cross[k] = e.from[(k + 1) % 3] * e.to[(k + 2) % 3] - e.from[(k + 2) % 3] * e.to[(k + 1) % 3];
      sum[k] += e.cross[k];
      if (!isfinite(e.cross[k]) || !isfinite(sum[k]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "Newell: wide edge/sum overflow");
    }
    for (int k = 0; k < 3; ++k) e.sum_after[k] = sum[k];
    ++a->edges;
    if (edges) edges[i] = e;
  }
  const long double length = nw_length3(sum[0], sum[1], sum[2]);
  if (!isfinite(length)) return datamunge_error(DATAMUNGE_OVERFLOW, "Newell: wide norm overflow");
  a->has_direction = length > 0;
  DATAMUNGE_TRY(nw_narrow(length / 2, &a->vector_area));
  for (int k = 0; k < 3; ++k) {
    DATAMUNGE_TRY(nw_narrow(sum[k], &a->raw[k]));
    if (length != 0) DATAMUNGE_TRY(nw_narrow(sum[k] / length, &a->unit[k]));
    else a->unit[k] = 0;
    a->plane_origin[k] = origin[k] + (n ? centroid[k] / n : 0);
    if (!isfinite(a->plane_origin[k])) return datamunge_error(DATAMUNGE_OVERFLOW, "Newell: plane origin overflow");
  }
  if (distances) {
    for (size_t i = 0; i < n; ++i) {
      long double distance = 0;
      if (a->has_direction)
        for (int k = 0; k < 3; ++k) distance += ((long double)poly[3 * i + k] - a->plane_origin[k]) * a->unit[k];
      double value = 0;
      DATAMUNGE_TRY(nw_narrow(distance, &value));
      distances[i] = value;
      const double mag = fabs(value);
      a->max_plane_distance = a->max_plane_distance < mag ? mag : a->max_plane_distance;
    }
  }
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_newell_demo_count(void) { return 4; }

datamunge_status datamunge_algorithms_newell_demo_polygon(size_t index, const char** name, double coords[12],
                                                          size_t* n) {
  static const char* names[4] = {"original square", "original triangle", "original tilted quad",
                                 "actual warped quad"};
  static const size_t counts[4] = {4, 3, 4, 4};
  static const double data[4][12] = {{0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 0},
                                     {0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0},
                                     {0, 0, 0, 2, 0, .1, 2, 2, 0, 0, 2, -.1},
                                     {0, 0, 0, 2, 0, .1, 2, 2, 0, 0, 2, .3}};
  if (index >= 4) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "newell_demo_polygon: index out of range");
  *name = names[index];
  *n = counts[index];
  memcpy(coords, data[index], 12 * sizeof(double));
  return DATAMUNGE_OK;
}
