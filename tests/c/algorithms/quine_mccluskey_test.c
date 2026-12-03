/** @file quine_mccluskey_test.c
 *  @brief C tests for quine_mccluskey.h. */
#include "../check.h"
#include <datamunge/algorithms/quine_mccluskey.h>

int main(void) {
  /* f = m(4,8,10,11,12,15) + d(9,14): classic example with primes 10-- 1--0 1-1- -100 */
  const uint32_t m[] = {4, 8, 10, 11, 12, 15};
  const uint32_t d[] = {9, 14};
  /* cyclic chart: m(0,1,2,5,6,7) over three variables has no essential primes */
  const uint32_t cyc[] = {0, 1, 2, 5, 6, 7};
  const uint32_t bad[] = {8};
  char s[33];
  datamunge_algorithms_QuineMcCluskeyRun r;
  datamunge_algorithms_QuineMcCluskeyOptions o = datamunge_algorithms_quine_mccluskey_default_options();
  datamunge_algorithms_Implicant imp;
  CHECK_OK(datamunge_algorithms_quine_mccluskey_run(4, m, 6, d, 2, NULL, 1, &r));
  CHECK(r.prime_implicants.count == 4 && r.minimal_cover.count == 3 && r.minterm_count == 6);
  CHECK(r.essential.count == 2 && r.round_count == 3);
  CHECK(r.chart.count == 6 && r.chart.offsets[6] >= 6);
  CHECK(r.covering.minimal_covers.count >= 1);
  CHECK_OK(datamunge_algorithms_implicant_to_string(r.minimal_cover.items[0], 4, s));
  datamunge_algorithms_QuineMcCluskeyRun_free(&r);

  CHECK_OK(datamunge_algorithms_quine_mccluskey_run(3, cyc, 6, NULL, 0, NULL, 0, &r));
  CHECK(r.prime_implicants.count == 6 && r.essential.count == 0 && r.minimal_cover.count == 3);
  CHECK(r.covering.minimal_covers.count == 2 && r.round_count == 0);
  datamunge_algorithms_QuineMcCluskeyRun_free(&r);

  imp.bits = 4;
  imp.mask = 3;
  CHECK_OK(datamunge_algorithms_implicant_to_string(imp, 4, s));
  CHECK_STR(s, "01--");
  CHECK_STATUS(datamunge_algorithms_implicant_to_string(imp, 2, s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "implicant_to_string: bits outside domain");
  CHECK_STATUS(datamunge_algorithms_quine_mccluskey_run(3, bad, 1, NULL, 0, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quine_mccluskey: required minterm outside domain");
  CHECK_STATUS(datamunge_algorithms_quine_mccluskey_run(33, bad, 1, NULL, 0, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_quine_mccluskey_run(17, bad, 1, NULL, 0, NULL, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quine_mccluskey: variable policy");
  o.max_pair_tests = 3;
  CHECK_STATUS(datamunge_algorithms_quine_mccluskey_run(4, m, 6, d, 2, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quine_mccluskey: pair policy");
  CHECK_OK(datamunge_algorithms_quine_mccluskey_run(0, NULL, 0, NULL, 0, NULL, 0, &r));
  CHECK(r.prime_implicants.count == 0 && r.minimal_cover.count == 0);
  datamunge_algorithms_QuineMcCluskeyRun_free(&r);
  return check_finish();
}
