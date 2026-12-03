/** @file odds_algorithm.c
 *  @brief Checked odds-threshold producer and fixed-threshold probability study.
 */
#include <datamunge/algorithms/odds_algorithm.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status od_validate(const double* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(p[i]) || p[i] < 0 || p[i] > 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "odds: finite probabilities in[0,1] required");
  return DATAMUNGE_OK;
}

static datamunge_status od_run(const double* p, size_t n, datamunge_algorithms_OddsTrace* out, size_t cap,
                               datamunge_algorithms_OddsRun* r) {
  DATAMUNGE_TRY(od_validate(p, n));
  memset(r, 0, sizeof *r);
  r->no_success = 1;
  size_t step_cap = 0;
  if (out) {
    if (n > SIZE_MAX - 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odds: input geometry");
    const size_t base = n + 2;
    if (cap && base > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odds: capture base");
    out->captured_entries = base;
  }
  for (size_t i = n; i-- > 0;) {
    if (out) {
      if (out->captured_entries == SIZE_MAX || (cap && out->captured_entries == cap))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odds: capture quota");
      ++out->captured_entries;
    }
    datamunge_algorithms_OddsStep s;
    memset(&s, 0, sizeof s);
    s.event = i + 1;
    s.probability = p[i];
    s.failure = 1 - (long double)p[i];
    s.certain = p[i] == 1;
    s.odds = s.certain ? 0 : (long double)p[i] / s.failure;
    s.sum_before = r->odds_sum;
    s.none_before = r->no_success;
    s.one_before = r->exactly_one;
    r->odds_sum += s.odds;
    r->exactly_one = (long double)p[i] * r->no_success + s.failure * r->exactly_one;
    r->no_success *= s.failure;
    r->certain = s.certain;
    ++r->visits;
    r->result.threshold = i + 1;
    s.sum_after = r->odds_sum;
    s.none_after = r->no_success;
    s.one_after = r->exactly_one;
    s.reached = s.certain || r->odds_sum >= 1;
    if (out) {
      if (r->visits > step_cap) {
        size_t nc = step_cap ? step_cap * 2 : 16;
        datamunge_algorithms_OddsStep* q = (datamunge_algorithms_OddsStep*)datamunge_realloc(out->steps, nc * sizeof *q);
        if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "odds: out of memory");
        out->steps = q;
        step_cap = nc;
      }
      out->steps[r->visits - 1] = s;
    }
    if (s.reached) break;
  }
  r->result.win_probability = (double)r->exactly_one;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_odds_algorithm_run(const double* p, size_t n, datamunge_algorithms_OddsRun* out) {
  return od_run(p, n, NULL, 0, out);
}

void datamunge_algorithms_OddsTrace_free(datamunge_algorithms_OddsTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_odds_algorithm_trace(const double* p, size_t n, size_t max_entries,
                                                           datamunge_algorithms_OddsTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = od_run(p, n, out, max_entries, &out->run);
  if (st != DATAMUNGE_OK) datamunge_algorithms_OddsTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_odds_threshold_curve(const double* p, size_t n, size_t max_points,
                                                           datamunge_algorithms_OddsThresholdPoint* rows) {
  DATAMUNGE_TRY(od_validate(p, n));
  /* the C++ original also bounded n + 1 by std::vector<OddsThresholdPoint>::max_size() */
  if (n == SIZE_MAX || n + 1 > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_OddsThresholdPoint) ||
      (max_points && n + 1 > max_points))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odds: complete curve geometry");
  if (!rows) return DATAMUNGE_OK;
  rows[n].threshold = n + 1;
  rows[n].win_probability = 0;
  rows[n].no_success_probability = 1;
  long double none = 1, one = 0;
  for (size_t i = n; i-- > 0;) {
    const long double q = 1 - (long double)p[i];
    one = (long double)p[i] * none + q * one;
    none *= q;
    rows[i].threshold = i + 1;
    rows[i].win_probability = (double)one;
    rows[i].no_success_probability = (double)none;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_odds_algorithm_demo_probabilities(double p[10]) {
  static const double demo[10] = {.10, .15, .05, .30, .20, .40, .25, .35, .12, .28};
  memcpy(p, demo, sizeof demo);
}

datamunge_status datamunge_algorithms_odds_secretary_probabilities(size_t n, size_t max_values, double* p) {
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) || (max_values && n > max_values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "odds: complete secretary output geometry");
  if (!p) return DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) p[i] = 1. / (double)(i + 1);
  return DATAMUNGE_OK;
}
