/** @file lenstra_ecm_test.c
 *  @brief C tests for Lenstra ECM factoring. */
#include <datamunge/algorithms/lenstra_ecm.h>
#include "../check.h"

int main(void) {
  const datamunge_algorithms_ECMOptions o = {300, 3000};
  datamunge_algorithms_ECMAnalysis a;
  CHECK_OK(datamunge_algorithms_lenstra_ecm_analyze(91, 1, o, &a));
  CHECK(a.factor == 7 && a.proper && a.work.trial_divisions == 4);
  const uint64_t n = 1000003ULL * 999983ULL;
  CHECK_OK(datamunge_algorithms_lenstra_ecm_analyze(n, 0x243F6A8885A308D3ULL, o, &a));
  CHECK(a.proper && n % a.factor == 0 && a.factor > 1 && a.factor < n);
  CHECK(a.work.curves >= 1 && a.work.trial_divisions == 15);
  CHECK_OK(datamunge_algorithms_lenstra_ecm_analyze(1, 0, o, &a));
  CHECK(a.factor == 1 && !a.proper && a.work.trial_divisions == 0);
  CHECK_OK(datamunge_algorithms_lenstra_ecm_analyze(53, 0, o, &a)); /* prime: no proper factor */
  CHECK(a.factor == 53 && !a.proper);
  const datamunge_algorithms_ECMOptions bad = {1, 10};
  CHECK_STATUS(datamunge_algorithms_lenstra_ecm_analyze(91, 0, bad, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ECM explicit search limits");

  datamunge_algorithms_ECMTrace t;
  const datamunge_algorithms_ECMOptions small = {10, 5};
  CHECK_OK(datamunge_algorithms_lenstra_ecm_trace(n, 7, small, 0, &t));
  CHECK(t.prime_power_count == 4 && t.prime_powers[0] == 8 && t.prime_powers[1] == 9 && t.prime_powers[3] == 7);
  CHECK(t.curve_count >= 1 && t.denominator_count == t.analysis.work.denominator_gcds);
  CHECK(t.captured_entries == t.prime_power_count + t.curve_count + t.denominator_count);
  datamunge_algorithms_ECMTrace_free(&t);
  CHECK(t.curves == NULL);
  CHECK_STATUS(datamunge_algorithms_lenstra_ecm_trace(n, 7, small, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "ECM actual capture quota");
  CHECK(t.prime_powers == NULL);

  /* y^2 = x^3 + 2x + 3 mod 97: (3, 6) is on the curve; doubling and adding the inverse */
  const datamunge_algorithms_ECMPoint p = {3, 6, false}, minus = {3, 91, false}, inf = {0, 0, true};
  datamunge_algorithms_ECMAddition e;
  CHECK_OK(datamunge_algorithms_ecm_add(97, 2, 3, p, p, &e));
  CHECK(e.evaluated && e.inverted && e.gcd == 1 && !e.result.infinity && e.result.x == 80 && e.result.y == 10);
  CHECK_OK(datamunge_algorithms_ecm_add(97, 2, 3, p, minus, &e));
  CHECK(!e.evaluated && e.result.infinity);
  CHECK_OK(datamunge_algorithms_ecm_add(97, 2, 3, inf, p, &e));
  CHECK(e.result.x == 3 && e.result.y == 6 && !e.result.infinity);
  const datamunge_algorithms_ECMPoint off = {3, 7, false};
  CHECK_STATUS(datamunge_algorithms_ecm_add(97, 2, 3, off, p, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ECM normalized on-curve point required");
  CHECK_STATUS(datamunge_algorithms_ecm_add(1, 0, 0, inf, inf, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ECM modulus/coefficient range");

  datamunge_algorithms_ECMHasseStudy h;
  CHECK_OK(datamunge_algorithms_ecm_hasse_smoothness(101, 5, &h));
  CHECK(h.lower == 82 && h.upper == 122 && h.total == 41 && h.smooth <= h.total);
  CHECK_STATUS(datamunge_algorithms_ecm_hasse_smoothness(100, 5, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ECM Hasse prime required");
  datamunge_algorithms_ECMTrace_free(NULL);
  return check_finish();
}
