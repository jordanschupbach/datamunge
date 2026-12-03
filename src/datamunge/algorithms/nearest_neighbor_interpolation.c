/** @file nearest_neighbor_interpolation.c
 *  @brief Validated binary nearest-sample producer and the demonstration study.
 */
#include <datamunge/algorithms/nearest_neighbor_interpolation.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_NearestNeighborTrace nn_trace;

datamunge_status datamunge_algorithms_nearest_neighbor_validate(const double* xs, size_t n, const double* ys,
                                                                size_t y_count, size_t cap) {
  if (n != y_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest neighbor: node shapes differ");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(xs[i]) || !isfinite(ys[i]) || (i && !(xs[i] > xs[i - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest neighbor: finite strictly ordered nodes required");
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest neighbor: node cap exceeded");
  return DATAMUNGE_OK;
}

static datamunge_status nn_run(const double* xs, const double* ys, size_t n, double x, nn_trace* out, size_t cap,
                               double* value) {
  if (!n) {
    *value = 0;
    return DATAMUNGE_OK;
  }
  if (out) {
    out->endpoint_tests = 1;
    out->route = 1;
  }
  if (x <= xs[0]) {
    *value = ys[0];
    return DATAMUNGE_OK;
  }
  if (out) {
    out->endpoint_tests = 2;
    out->route = 2;
    out->selected = n - 1;
  }
  if (x >= xs[n - 1]) {
    *value = ys[n - 1];
    return DATAMUNGE_OK;
  }
  size_t lo = 0, hi = n - 1;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const bool right = xs[mid] < x;
    if (out) {
      if (out->captured_entries == SIZE_MAX || (cap && out->captured_entries >= cap))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest neighbor: search capture quota exceeded");
      ++out->captured_entries;
      datamunge_algorithms_NearestNeighborStep* s = &out->steps[out->step_count++];
      s->lo = lo;
      s->hi = hi;
      s->mid = mid;
      s->abscissa = xs[mid];
      s->go_right = right;
    }
    if (right) lo = mid + 1;
    else hi = mid;
  }
  const long double left = (long double)x - xs[lo - 1], right = (long double)xs[lo] - x;
  const size_t selected = right < left ? lo : lo - 1;
  if (out) {
    out->route = 3;
    out->left_distance = left;
    out->right_distance = right;
    out->selected = selected;
  }
  *value = ys[selected];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nearest_neighbor_evaluate(const double* xs, const double* ys, size_t n, double x,
                                                                double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest neighbor: finite query required");
  return nn_run(xs, ys, n, x, NULL, 0, out);
}

datamunge_status datamunge_algorithms_nearest_neighbor_trace(const double* xs, const double* ys, size_t n, double x,
                                                             size_t cap, nn_trace* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nearest neighbor: finite query required");
  if (n > (SIZE_MAX - 2) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest neighbor: capture geometry overflow");
  const size_t base = 2 * n + 2;
  if (cap && base > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest neighbor: capture quota exceeded");
  memset(out, 0, sizeof *out);
  out->captured_entries = base;
  out->query = x;
  return nn_run(xs, ys, n, x, out, cap, &out->value);
}

datamunge_status datamunge_algorithms_nearest_neighbor_interpolate(const double* xs, size_t x_count, const double* ys,
                                                                   size_t y_count, double x, double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_nearest_neighbor_validate(xs, x_count, ys, y_count, 0));
  return datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, x_count, x, out);
}

void datamunge_algorithms_nearest_neighbor_demo(double xs[9], double ys[9]) {
  for (int i = 0; i <= 8; ++i) {
    const double x = i * .8;
    xs[i] = x;
    ys[i] = sin(x) + .3 * x;
  }
}

datamunge_status datamunge_algorithms_nearest_neighbor_demo_study_check(size_t nodes, size_t intervals) {
  if (nodes < 2 || !intervals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "nearest_neighbor_demo_study: at least two nodes and one interval required");
  if (nodes > 1000000 || intervals > 1000000)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nearest_neighbor_demo_study: count cap exceeded");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nearest_neighbor_demo_study(size_t nodes, size_t intervals, double* xs,
                                                                  double* ys, double* queries, double* truth,
                                                                  double* values, double* absolute_error,
                                                                  double* max_grid_error, double* error_reference) {
  DATAMUNGE_TRY(datamunge_algorithms_nearest_neighbor_demo_study_check(nodes, intervals));
  for (size_t i = 0; i < nodes; ++i) {
    double x = 6.4 * i / (nodes - 1);
    xs[i] = x;
    ys[i] = sin(x) + .3 * x;
  }
  DATAMUNGE_TRY(datamunge_algorithms_nearest_neighbor_validate(xs, nodes, ys, nodes, 1000000));
  *error_reference = 1.3 * (6.4 / (nodes - 1)) / 2;
  double max_error = 0;
  for (size_t i = 0; i <= intervals; ++i) {
    double x = 6.4 * i / intervals, t = sin(x) + .3 * x, value;
    DATAMUNGE_TRY(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, nodes, x, &value));
    double error = fabs(value - t);
    queries[i] = x;
    truth[i] = t;
    values[i] = value;
    absolute_error[i] = error;
    max_error = max_error < error ? error : max_error;
  }
  *max_grid_error = max_error;
  return DATAMUNGE_OK;
}
