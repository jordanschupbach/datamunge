/** @file exponential_backoff.c
 *  @brief Finite constant-operation capped windows and shared explicit/seeded idle-wait emission.
 */
#include <datamunge/algorithms/exponential_backoff.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <string.h>

/** @brief Validated finite window parameters and their base-two decomposition. */
typedef struct backoff_plan {
  double base, cap, base_fraction, cap_fraction;
  long long exponent_gap;
} backoff_plan;

static datamunge_status backoff_make_plan(double base, double cap, backoff_plan* p) {
  if (!isfinite(base) || !isfinite(cap) || base < 0 || cap < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backoff: finite nonnegative base and cap required");
  int base_exp = 0, cap_exp = 0;
  p->base = base;
  p->cap = cap;
  p->base_fraction = frexp(base, &base_exp);
  p->cap_fraction = frexp(cap, &cap_exp);
  p->exponent_gap = (long long)cap_exp - base_exp;
  return DATAMUNGE_OK;
}

static datamunge_status backoff_nonnegative(int value) {
  if (value < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backoff: nonnegative attempt/count required");
  return DATAMUNGE_OK;
}

static datamunge_status backoff_unit(double u) {
  if (!isfinite(u) || u < 0 || u > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backoff: finite u in [0,1] required");
  return DATAMUNGE_OK;
}

static datamunge_algorithms_BackoffStep backoff_window(int k, const backoff_plan* p) {
  datamunge_algorithms_BackoffStep out = {0, 0.0, 1.0, 0.0, false, false};
  out.attempt = k;
  if (p->base >= p->cap) {
    out.window = p->cap;
    out.capped = true;
  } else if (p->base == 0 || k == 0) {
    out.window = p->base;
  } else if ((long long)k > p->exponent_gap ||
             ((long long)k == p->exponent_gap && p->base_fraction >= p->cap_fraction)) {
    out.window = p->cap;
    out.capped = true;
  } else {
    out.window = ldexp(p->base, k);
    out.scaled = true;
  }
  return out;
}

static datamunge_algorithms_BackoffStep backoff_step(int k, const backoff_plan* p, double u) {
  datamunge_algorithms_BackoffStep out = backoff_window(k, p);
  out.u = u;
  out.delay = u * out.window;
  return out;
}

static double backoff_draw(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return (double)(*state >> 11) * 0x1p-53;
}

static datamunge_status backoff_emit(int n, const backoff_plan* p, const double* uniforms, uint64_t* state,
                                     datamunge_algorithms_BackoffSchedule* out) {
  datamunge_algorithms_BackoffSchedule s;
  memset(&s, 0, sizeof s);
  s.jittered = uniforms != NULL || state != NULL;
  if (n > 0) {
    s.steps = (datamunge_algorithms_BackoffStep*)datamunge_alloc((size_t)n * sizeof *s.steps);
    s.retry_times = (double*)datamunge_alloc((size_t)n * sizeof *s.retry_times);
    if (!s.steps || !s.retry_times) {
      datamunge_algorithms_BackoffSchedule_free(&s);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "backoff: out of memory");
    }
  }
  for (int k = 0; k < n; ++k) {
    const double u = state ? backoff_draw(state) : uniforms ? uniforms[k] : 1.;
    const datamunge_algorithms_BackoffStep actual = backoff_step(k, p, u);
    if (actual.delay > DBL_MAX - s.total_delay) {
      datamunge_algorithms_BackoffSchedule_free(&s);
      return datamunge_error(DATAMUNGE_OVERFLOW, "backoff: cumulative idle wait exceeds finite capacity");
    }
    s.total_delay += actual.delay;
    s.steps[s.count] = actual;
    s.retry_times[s.count] = s.total_delay;
    ++s.count;
  }
  *out = s;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BackoffSchedule_free(datamunge_algorithms_BackoffSchedule* schedule) {
  if (!schedule) return;
  datamunge_free(schedule->steps);
  datamunge_free(schedule->retry_times);
  memset(schedule, 0, sizeof *schedule);
}

datamunge_status datamunge_algorithms_exponential_backoff_step(int k, double base, double cap, double u,
                                                               datamunge_algorithms_BackoffStep* out) {
  backoff_plan p = {0};
  DATAMUNGE_TRY(backoff_nonnegative(k));
  DATAMUNGE_TRY(backoff_make_plan(base, cap, &p));
  DATAMUNGE_TRY(backoff_unit(u));
  *out = backoff_step(k, &p, u);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exponential_backoff_windows(int n, double base, double cap, double** out,
                                                                  size_t* count) {
  backoff_plan p = {0};
  DATAMUNGE_TRY(backoff_nonnegative(n));
  DATAMUNGE_TRY(backoff_make_plan(base, cap, &p));
  double* w = NULL;
  if (n > 0) {
    w = (double*)datamunge_alloc((size_t)n * sizeof *w);
    if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, "backoff: out of memory");
  }
  for (int k = 0; k < n; ++k) w[k] = backoff_window(k, &p).window;
  *out = w;
  *count = (size_t)n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exponential_backoff_schedule(int n, double base, double cap,
                                                                   const double* uniforms, size_t uniform_count,
                                                                   datamunge_algorithms_BackoffSchedule* out) {
  backoff_plan p;
  DATAMUNGE_TRY(backoff_nonnegative(n));
  DATAMUNGE_TRY(backoff_make_plan(base, cap, &p));
  if (uniform_count != 0 && uniform_count != (size_t)n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backoff: explicit uniforms must match N");
  for (size_t i = 0; i < uniform_count; ++i) DATAMUNGE_TRY(backoff_unit(uniforms[i]));
  return backoff_emit(n, &p, uniform_count ? uniforms : NULL, NULL, out);
}

datamunge_status datamunge_algorithms_exponential_backoff_seeded(int n, double base, double cap, uint64_t seed,
                                                                 datamunge_algorithms_BackoffSchedule* out) {
  backoff_plan p;
  DATAMUNGE_TRY(backoff_nonnegative(n));
  DATAMUNGE_TRY(backoff_make_plan(base, cap, &p));
  if (!seed) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backoff: nonzero xorshift seed required");
  return backoff_emit(n, &p, NULL, &seed, out);
}
