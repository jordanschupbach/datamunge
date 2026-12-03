/** @file nth_root.c
 *  @brief Checked positive-root Newton producer with bounded small-degree powers and a
 *         logarithmic large-degree route.
 */
#include <datamunge/algorithms/nth_root.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_NthRootOptions datamunge_algorithms_nth_root_default_options(void) {
  datamunge_algorithms_NthRootOptions o = {100, 1e-15, 1000000};
  return o;
}

static datamunge_status nr_run(double a, int n, datamunge_algorithms_NthRootOptions options,
                               datamunge_algorithms_NthRootTrace* out, datamunge_algorithms_NthRootRun* r) {
  if (!isfinite(a) || a < 0 || n < 1 || options.max_iterations < 0 || options.max_iterations == INT_MAX ||
      !isfinite(options.relative_tolerance) || options.relative_tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nth root: complete finite nonnegative/positive controls required");
  size_t step_cap = 0;
  if (out) {
    if (options.max_trace_entries && options.max_trace_entries < 4)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nth root: capture base");
    out->captured_entries = 4;
  }
  memset(r, 0, sizeof *r);
  if (n == 1) {
    r->value = r->initial = a;
    r->identity_shortcut = r->converged = true;
    return DATAMUNGE_OK;
  }
  if (a == 0) {
    r->zero_shortcut = r->converged = true;
    return DATAMUNGE_OK;
  }
  r->mantissa = frexp(a, &r->exponent);
  const long double log_a = logl((long double)a);
  r->log_seed = n > 64;
  if (r->log_seed) {
    r->initial = (double)expl(log_a / n);
  } else {
    int exponent = r->exponent / n;
    if (r->exponent > 0 && r->exponent % n) ++exponent;
    r->initial = ldexp(1., exponent);
  }
  if (!isfinite(r->initial) || r->initial <= 0) return datamunge_error(DATAMUNGE_OVERFLOW, "nth root: invalid seed");
  double x = r->initial;
  for (int i = 0; i < options.max_iterations; ++i) {
    if (out) {
      if (out->captured_entries == SIZE_MAX ||
          (options.max_trace_entries && out->captured_entries == options.max_trace_entries))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nth root: capture quota");
      ++out->captured_entries;
    }
    datamunge_algorithms_NthRootStep s;
    memset(&s, 0, sizeof s);
    s.before = x;
    s.log_ratio = r->log_seed;
    if (s.log_ratio) {
      s.ratio = expl(log_a - (long double)(n - 1) * logl((long double)x));
      s.after = (double)(((long double)(n - 1) * x + s.ratio) / n);
      ++r->log_ratio_updates;
    } else {
      double power = 1;
      for (int k = 0; k < n - 1; ++k) {
        power *= x;
        ++s.power_multiplications;
      }
      s.power_available = isfinite(power) && power > 0;
      if (s.power_available) {
        s.power = power;
        double ratio = a / power;
        s.ratio = ratio;
        s.after = ((n - 1) * x + ratio) / n;
        s.widened = power < DBL_MIN || !isfinite(ratio) || !isfinite(s.after) || s.after <= 0;
      } else
        s.widened = true;
      if (s.widened) {
        long double power_wide = 1;
        for (int k = 0; k < n - 1; ++k) {
          power_wide *= (long double)x;
          ++s.power_multiplications;
        }
        s.ratio = (long double)a / power_wide;
        s.after = (double)(((long double)(n - 1) * x + s.ratio) / n);
        ++r->widened_updates;
      }
    }
    if (!isfinite(s.ratio) || s.ratio <= 0 || !isfinite(s.after) || s.after <= 0)
      return datamunge_error(DATAMUNGE_OVERFLOW, "nth root: nonfinite/zero ratio or state");
    s.relative_change = fabs(s.after - x) / fabs(s.after);
    if (s.power_multiplications > SIZE_MAX - r->power_multiplications)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nth root: multiplication count geometry");
    r->power_multiplications += s.power_multiplications;
    ++r->updates;
    if (out) {
      if (r->updates > step_cap) {
        size_t nc = step_cap ? step_cap * 2 : 16;
        datamunge_algorithms_NthRootStep* p =
            (datamunge_algorithms_NthRootStep*)datamunge_realloc(out->steps, nc * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "nth root: out of memory");
        out->steps = p;
        step_cap = nc;
      }
      out->steps[r->updates - 1] = s;
    }
    x = s.after;
    if (options.relative_tolerance > 0 && s.relative_change <= options.relative_tolerance) {
      r->converged = true;
      break;
    }
  }
  r->value = x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nth_root_run(double a, int n, datamunge_algorithms_NthRootOptions options,
                                                   datamunge_algorithms_NthRootRun* out) {
  return nr_run(a, n, options, NULL, out);
}

void datamunge_algorithms_NthRootTrace_free(datamunge_algorithms_NthRootTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_nth_root_trace(double a, int n, datamunge_algorithms_NthRootOptions options,
                                                     datamunge_algorithms_NthRootTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = nr_run(a, n, options, out, &out->run);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NthRootTrace_free(out);
  return st;
}
