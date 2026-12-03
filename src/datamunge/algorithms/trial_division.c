/** @file trial_division.c
 *  @brief Trial division with counted remainder tests. */
#include <datamunge/algorithms/trial_division.h>
#include <string.h>

datamunge_status datamunge_algorithms_trial_division_work(uint64_t n, size_t cap,
                                                          datamunge_algorithms_TrialDivisionWork* out) {
  memset(out, 0, sizeof *out);
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trial division: zero");
  datamunge_algorithms_TrialDivisionWork r;
  memset(&r, 0, sizeof r);
  for (;;) {
    if (!(n > 1)) break;
    if (r.tests == cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trial division: work limit");
    ++r.tests;
    if (n % 2 != 0) break;
    r.factors[r.factor_count++] = 2;
    n /= 2;
  }
  for (uint64_t d = 3; d <= n / d; d += 2) {
    ++r.odd_candidates;
    for (;;) {
      if (r.tests == cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trial division: work limit");
      ++r.tests;
      if (n % d != 0) break;
      r.factors[r.factor_count++] = d;
      n /= d;
    }
  }
  if (n > 1) r.factors[r.factor_count++] = n;
  *out = r;
  return DATAMUNGE_OK;
}
