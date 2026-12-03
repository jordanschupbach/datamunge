/** @file ternary_search.c
 *  @brief Finite bracket narrowing with explicit callback order (C port of ternary_search.cpp). */
#include <datamunge/algorithms/ternary_search.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* std::lerp for double, per the P0811R3 reference algorithm (matches the C++ library results). */
static double lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/* std::midpoint for double, per the P0811R3 reference algorithm. */
static double midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

datamunge_algorithms_TernaryOptions datamunge_algorithms_TernaryOptions_default(void) {
  datamunge_algorithms_TernaryOptions o = {1e-9, 200, 1000000};
  return o;
}

void datamunge_algorithms_TernaryRun_free(datamunge_algorithms_TernaryRun* run) {
  if (!run) return;
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

static datamunge_status value(datamunge_algorithms_TernaryObjective f, void* user, datamunge_algorithms_TernaryRun* r,
                              double x, double* out) {
  double v = 0;
  if (r->evaluations == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ternary evaluations");
  ++r->evaluations;
  DATAMUNGE_TRY(f(x, &v, user));
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "ternary finite objective");
  *out = v;
  return DATAMUNGE_OK;
}

static datamunge_status execute(datamunge_algorithms_TernaryObjective f, void* user, double lo, double hi,
                                const datamunge_algorithms_TernaryOptions* options, int maximum, int capture,
                                datamunge_algorithms_TernaryRun* out) {
  datamunge_algorithms_TernaryOptions o = options ? *options : datamunge_algorithms_TernaryOptions_default();
  datamunge_algorithms_TernaryRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t cap = 0;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (!f || !isfinite(lo) || !isfinite(hi) || lo > hi || !isfinite(o.tolerance) || o.tolerance < 0 ||
      o.max_iterations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ternary controls");
  while (r.result.iterations < o.max_iterations && (long double)hi - (long double)lo > o.tolerance) {
    double width = hi - lo;
    double m1 = isfinite(width) ? lo + width / 3 : lerp(lo, hi, 1. / 3);
    double m2 = isfinite(width) ? hi - width / 3 : lerp(lo, hi, 2. / 3);
    double v1 = 0, v2 = 0;
    datamunge_algorithms_TernaryStep step;
    int left;
    if (!(m1 > lo && m2 < hi && m1 <= m2)) {
      r.precision_limited = true;
      break;
    }
    if ((st = value(f, user, &r, m1, &v1)) != DATAMUNGE_OK) goto fail;
    if ((st = value(f, user, &r, m2, &v2)) != DATAMUNGE_OK) goto fail;
    left = maximum ? v1 >= v2 : v1 <= v2;
    step.lo_before = lo;
    step.hi_before = hi;
    step.first = m1;
    step.second = m2;
    step.first_value = v1;
    step.second_value = v2;
    step.kept_left = left != 0;
    step.lo_after = left ? lo : m1;
    step.hi_after = left ? m2 : hi;
    lo = step.lo_after;
    hi = step.hi_after;
    ++r.result.iterations;
    if (capture) {
      if (o.max_records && r.step_count >= o.max_records) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "ternary history");
        goto fail;
      }
      if (r.step_count == cap) {
        size_t c = cap ? 2 * cap : 64;
        datamunge_algorithms_TernaryStep* g =
            (datamunge_algorithms_TernaryStep*)datamunge_realloc(r.steps, c * sizeof *g);
        if (!g) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "ternary: out of memory");
          goto fail;
        }
        r.steps = g;
        cap = c;
      }
      r.steps[r.step_count++] = step;
    }
  }
  r.lo = lo;
  r.hi = hi;
  r.converged = (long double)hi - (long double)lo <= o.tolerance;
  r.result.x = midpoint(lo, hi);
  if ((st = value(f, user, &r, r.result.x, &r.result.value)) != DATAMUNGE_OK) goto fail;
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_TernaryRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_ternary_search_max_run(datamunge_algorithms_TernaryObjective f, void* user,
                                                             double lo, double hi,
                                                             const datamunge_algorithms_TernaryOptions* options,
                                                             datamunge_algorithms_TernaryRun* out) {
  return execute(f, user, lo, hi, options, 1, 0, out);
}

datamunge_status datamunge_algorithms_ternary_search_max_trace(datamunge_algorithms_TernaryObjective f, void* user,
                                                               double lo, double hi,
                                                               const datamunge_algorithms_TernaryOptions* options,
                                                               datamunge_algorithms_TernaryRun* out) {
  return execute(f, user, lo, hi, options, 1, 1, out);
}

datamunge_status datamunge_algorithms_ternary_search_min_run(datamunge_algorithms_TernaryObjective f, void* user,
                                                             double lo, double hi,
                                                             const datamunge_algorithms_TernaryOptions* options,
                                                             datamunge_algorithms_TernaryRun* out) {
  return execute(f, user, lo, hi, options, 0, 0, out);
}

datamunge_status datamunge_algorithms_ternary_search_min_trace(datamunge_algorithms_TernaryObjective f, void* user,
                                                               double lo, double hi,
                                                               const datamunge_algorithms_TernaryOptions* options,
                                                               datamunge_algorithms_TernaryRun* out) {
  return execute(f, user, lo, hi, options, 0, 1, out);
}
