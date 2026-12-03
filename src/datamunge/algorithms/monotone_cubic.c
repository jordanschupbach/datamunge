/** @file monotone_cubic.c
 *  @brief Prepared cubic with sequential, sign-correct slope limiting.
 */
#include <datamunge/algorithms/monotone_cubic.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

datamunge_status datamunge_algorithms_monotone_cubic_prepare(const double* xs, size_t n, const double* ys,
                                                             size_t y_count, size_t cap, double* tangents,
                                                             datamunge_algorithms_MonotoneCubicDecision* decisions) {
  if (n < 2 || y_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MonotoneCubic: need equal arrays with at least two nodes");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(xs[i]) || !isfinite(ys[i]) || (i && !(xs[i] > xs[i - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MonotoneCubic: finite, strictly ordered nodes required");
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MonotoneCubic: node cap exceeded");
  double* delta = (double*)datamunge_alloc((n - 1) * sizeof(double));
  if (!delta) return datamunge_error(DATAMUNGE_NO_MEMORY, "MonotoneCubic: out of memory");
  for (size_t i = 0; i + 1 < n; ++i) {
    double h = xs[i + 1] - xs[i];
    delta[i] = (ys[i + 1] - ys[i]) / h;
    if (!isfinite(h) || !isfinite(delta[i])) {
      datamunge_free(delta);
      return datamunge_error(DATAMUNGE_OVERFLOW, "MonotoneCubic: unrepresentable width or secant");
    }
  }
  tangents[0] = delta[0];
  tangents[n - 1] = delta[n - 2];
  for (size_t i = 1; i + 1 < n; ++i) tangents[i] = .5 * delta[i - 1] + .5 * delta[i];
  for (size_t i = 0; i + 1 < n; ++i) {
    datamunge_algorithms_MonotoneCubicDecision r;
    memset(&r, 0, sizeof r);
    r.interval = i;
    r.secant = delta[i];
    r.left_before = tangents[i];
    r.right_before = tangents[i + 1];
    if (delta[i] == 0) {
      r.flat = true;
      tangents[i] = tangents[i + 1] = 0;
    } else {
      if (tangents[i] != 0 && (signbit(tangents[i]) != 0) != (signbit(delta[i]) != 0)) {
        r.left_clamped = true;
        tangents[i] = 0;
      }
      if (tangents[i + 1] != 0 && (signbit(tangents[i + 1]) != 0) != (signbit(delta[i]) != 0)) {
        r.right_clamped = true;
        tangents[i + 1] = 0;
      }
      const long double alpha = (long double)tangents[i] / delta[i], beta = (long double)tangents[i + 1] / delta[i];
      const long double norm = hypotl(alpha, beta);
      if (norm > 3) {
        r.scaled = true;
        const long double scale = 3 / norm;
        tangents[i] = (double)(scale * tangents[i]);
        tangents[i + 1] = (double)(scale * tangents[i + 1]);
      }
    }
    r.left_after = tangents[i];
    r.right_after = tangents[i + 1];
    if (decisions) decisions[i] = r;
  }
  datamunge_free(delta);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_monotone_cubic_evaluate(const double* xs, const double* ys,
                                                              const double* tangents, size_t n, double x,
                                                              double* out) {
  if (!isfinite(x))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MonotoneCubic::evaluate: finite query required");
  if (x <= xs[0]) {
    *out = ys[0];
    return DATAMUNGE_OK;
  }
  if (x >= xs[n - 1]) {
    *out = ys[n - 1];
    return DATAMUNGE_OK;
  }
  size_t lo = 0, hi = n; /* lower_bound */
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (xs[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  const size_t upper = lo;
  if (xs[upper] == x) {
    *out = ys[upper];
    return DATAMUNGE_OK;
  }
  const size_t k = upper - 1;
  const long double h = (long double)xs[k + 1] - xs[k], t = ((long double)x - xs[k]) / h, t2 = t * t, t3 = t2 * t;
  const long double value = (2 * t3 - 3 * t2 + 1) * ys[k] + (t3 - 2 * t2 + t) * h * tangents[k] +
                            (-2 * t3 + 3 * t2) * ys[k + 1] + (t3 - t2) * h * tangents[k + 1];
  const double result = (double)value;
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "MonotoneCubic: result overflow");
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_monotone_cubic_interpolate(const double* xs, size_t x_count, const double* ys,
                                                                 size_t y_count, double x, double* out) {
  if (x_count < 2 || y_count != x_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MonotoneCubic: need equal arrays with at least two nodes");
  double* tangents = (double*)datamunge_alloc(x_count * sizeof(double));
  if (!tangents) return datamunge_error(DATAMUNGE_NO_MEMORY, "MonotoneCubic: out of memory");
  datamunge_status st = datamunge_algorithms_monotone_cubic_prepare(xs, x_count, ys, y_count, 0, tangents, NULL);
  if (st == DATAMUNGE_OK) st = datamunge_algorithms_monotone_cubic_evaluate(xs, ys, tangents, x_count, x, out);
  datamunge_free(tangents);
  return st;
}
