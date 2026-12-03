/** @file gauss_legendre_pi.c
 *  @brief Shared fixed-count AGM kernel and pi reference comparison.
 */
#include <datamunge/algorithms/gauss_legendre_pi.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <string.h>

#if FLT_RADIX != 2
#error "AGM doubling model requires radix-two double"
#endif

typedef datamunge_algorithms_GaussLegendreState gl_state;

static datamunge_status gl_count(int n) {
  if (n < 0 || n > DBL_MAX_EXP) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gauss-Legendre stage count");
  return DATAMUNGE_OK;
}

#define GL_FINITE(x)                                                                                 \
  do {                                                                                               \
    if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "Gauss-Legendre used arithmetic"); \
  } while (0)

#define GL_WIDE(x)                                                                              \
  do {                                                                                          \
    if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "Pi reference arithmetic"); \
  } while (0)

static datamunge_status gl_estimate(const gl_state* s, datamunge_algorithms_GaussLegendreWork* w, double* out) {
  ++w->estimate_evaluations;
  const double value = (s->a + s->b) * (s->a + s->b) / (4.0 * s->t);
  GL_FINITE(value);
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status gl_run(int n, bool analyse, datamunge_algorithms_GaussLegendreStep* steps,
                               datamunge_algorithms_GaussLegendreRun* result) {
  datamunge_algorithms_GaussLegendreRun out;
  memset(&out, 0, sizeof out);
  out.first_unchanged_estimate = -1;
  out.first_unchanged_mean_state = -1;
  out.iterations = n;
  out.initial.a = 1.0;
  out.initial.b = 1.0 / sqrt(2.0);
  out.initial.t = 0.25;
  out.initial.p = 1.0;
  out.work.square_roots = 1;
  gl_state state = out.initial;
  double previous = 0;
  if (analyse) DATAMUNGE_TRY(gl_estimate(&state, &out.work, &previous));
  for (int i = 0; i < n; ++i) {
    const gl_state before = state;
    GL_FINITE(state.p);
    const double a_next = 0.5 * (state.a + state.b);
    ++out.work.arithmetic_means;
    const double b_next = sqrt(state.a * state.b);
    ++out.work.geometric_means;
    ++out.work.square_roots;
    const double correction = state.p * (state.a - a_next) * (state.a - a_next);
    GL_FINITE(correction);
    state.t -= correction;
    ++out.work.correction_updates;
    state.a = a_next;
    state.b = b_next;
    state.p *= 2.0;
    ++out.work.power_updates;
    GL_FINITE(state.a);
    GL_FINITE(state.b);
    GL_FINITE(state.t);
    if (analyse) {
      double value = 0;
      DATAMUNGE_TRY(gl_estimate(&state, &out.work, &value));
      const bool changed = value != previous;
      const bool means_changed = state.a != before.a || state.b != before.b || state.t != before.t;
      if (!changed && out.first_unchanged_estimate == -1) out.first_unchanged_estimate = i + 1;
      if (!means_changed && out.first_unchanged_mean_state == -1) out.first_unchanged_mean_state = i + 1;
      if (steps) {
        datamunge_algorithms_GaussLegendreStep* s = &steps[i];
        s->iteration = i + 1;
        s->before = before;
        s->after = state;
        s->correction = correction;
        s->estimate = value;
        s->estimate_changed = changed;
        s->mean_state_changed = means_changed;
      }
      previous = value;
    }
  }
  out.final = state;
  if (analyse) out.value = previous;
  else
    DATAMUNGE_TRY(gl_estimate(&state, &out.work, &out.value));
  *result = out;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GaussLegendreTrace_free(datamunge_algorithms_GaussLegendreTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

int datamunge_algorithms_gauss_legendre_pi_limit(void) { return DBL_MAX_EXP; }

datamunge_status datamunge_algorithms_gauss_legendre_pi_trace_records(int iterations, size_t* out) {
  DATAMUNGE_TRY(gl_count(iterations));
  *out = (size_t)iterations + 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gauss_legendre_pi_run(int iterations,
                                                            datamunge_algorithms_GaussLegendreRun* out) {
  DATAMUNGE_TRY(gl_count(iterations));
  return gl_run(iterations, true, NULL, out);
}

datamunge_status datamunge_algorithms_gauss_legendre_pi_trace(int iterations, size_t max_records,
                                                              datamunge_algorithms_GaussLegendreTrace* out) {
  size_t bound = 0;
  DATAMUNGE_TRY(datamunge_algorithms_gauss_legendre_pi_trace_records(iterations, &bound));
  if (max_records && bound > max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gauss-Legendre whole record quota");
  datamunge_algorithms_GaussLegendreTrace t;
  memset(&t, 0, sizeof t);
  t.steps = (datamunge_algorithms_GaussLegendreStep*)datamunge_alloc((bound - 1) * sizeof *t.steps);
  if (!t.steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Gauss-Legendre: out of memory");
  const datamunge_status st = gl_run(iterations, true, t.steps, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GaussLegendreTrace_free(&t);
    return st;
  }
  t.step_count = (size_t)iterations;
  t.captured_records = bound;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gauss_legendre_pi(int iterations, double* out) {
  const int n = iterations < 0 ? 0 : iterations;
  DATAMUNGE_TRY(gl_count(n));
  datamunge_algorithms_GaussLegendreRun r;
  DATAMUNGE_TRY(gl_run(n, false, NULL, &r));
  *out = r.value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pi_reference_accuracy(double value,
                                                            datamunge_algorithms_PiReferenceAccuracy* result) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Pi reference finite candidate");
  datamunge_algorithms_PiReferenceAccuracy out;
  memset(&out, 0, sizeof out);
  out.rounded_reference = 3.141592653589793238462643383279502884;
  out.wider_reference = 3.141592653589793238462643383279502884L;
  out.rounded_absolute_error = fabs(value - out.rounded_reference);
  GL_FINITE(out.rounded_absolute_error);
  const long double diff = (long double)value - out.wider_reference;
  GL_WIDE(diff);
  out.wider_absolute_error = fabsl(diff);
  const double spacing = nextafter(out.rounded_reference, (double)INFINITY) - out.rounded_reference;
  out.rounded_ulp_offset = ((long double)value - out.rounded_reference) / spacing;
  GL_WIDE(out.rounded_ulp_offset);
  out.has_rounded_log_error = out.rounded_absolute_error > 0;
  out.has_wider_log_error = out.wider_absolute_error > 0;
  if (out.has_rounded_log_error) out.rounded_log10_error = log10(out.rounded_absolute_error);
  if (out.has_wider_log_error) {
    out.wider_log10_error = log10l(out.wider_absolute_error);
    GL_WIDE(out.wider_log10_error);
  }
  out.wider_has_more_bits = LDBL_MANT_DIG > DBL_MANT_DIG;
  *result = out;
  return DATAMUNGE_OK;
}
