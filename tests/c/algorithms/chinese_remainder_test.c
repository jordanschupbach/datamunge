/* C tests for datamunge/algorithms/chinese_remainder.h. */
#include "../../../src/datamunge/base/platform/wide_integer.h"
#include "../check.h"

#include <datamunge/algorithms/chinese_remainder.h>

int main(void) {
  const datamunge_algorithms_CrtOptions none = {0, 0};
  datamunge_algorithms_CrtSolution s;
  const int64_t r1[3] = {2, 3, 2}, m1[3] = {3, 5, 7};
  CHECK_OK(datamunge_algorithms_chinese_remainder(r1, 3, m1, 3, none, &s));
  CHECK(s.solvable && s.remainder == 23 && s.modulus == 105);
  bool ok = false;
  CHECK_OK(datamunge_algorithms_crt_residue_satisfies(23 + 105 * 4, r1, 3, m1, 3, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_crt_residue_satisfies(24, r1, 3, m1, 3, &ok));
  CHECK(!ok);

  /* Non-coprime compatible and incompatible systems. */
  const int64_t r2[2] = {3, 5}, m2[2] = {4, 6};
  CHECK_OK(datamunge_algorithms_chinese_remainder(r2, 2, m2, 2, none, &s));
  CHECK(s.solvable && s.remainder == 11 && s.modulus == 12);
  const int64_t r3[2] = {1, 2};
  CHECK_OK(datamunge_algorithms_chinese_remainder(r3, 2, m2, 2, none, &s));
  CHECK(!s.solvable && s.remainder == 0 && s.modulus == 0);

  CHECK_OK(datamunge_algorithms_chinese_remainder(NULL, 0, NULL, 0, none, &s));
  CHECK(s.solvable && s.remainder == 0 && s.modulus == 1);

  int64_t v = 0;
  CHECK_OK(datamunge_algorithms_crt_normalize(-7, 5, &v));
  CHECK(v == 3);
  CHECK_STATUS(datamunge_algorithms_crt_normalize(1, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CRT: normalization modulus must be positive");
  const int64_t bad[2] = {3, 0};
  CHECK_STATUS(datamunge_algorithms_chinese_remainder(r2, 2, bad, 2, none, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chinese_remainder: every modulus must be strictly positive");
  CHECK_STATUS(datamunge_algorithms_chinese_remainder(r2, 1, m2, 2, none, &s), DATAMUNGE_INVALID_ARGUMENT);

  const int64_t rbig[2] = {0, 0}, mbig[2] = {INT64_MAX, INT64_MAX - 1};
  CHECK_STATUS(datamunge_algorithms_chinese_remainder(rbig, 2, mbig, 2, none, &s), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "chinese_remainder: compatible prefix period exceeds int64");
  datamunge_algorithms_CrtTrace t;
  CHECK_OK(datamunge_algorithms_chinese_remainder_trace(rbig, 2, mbig, 2, none, &t));
  CHECK(t.status == DATAMUNGE_ALGORITHMS_CRT_OVERFLOW && !t.has_solution && t.step_count == 2);
  CHECK(t.prefix.modulus == INT64_MAX && dm_i128_cmp(t.steps[1].candidate_modulus, dm_i128_word(INT64_MAX)) > 0);
  datamunge_algorithms_CrtTrace_free(&t);

  CHECK_OK(datamunge_algorithms_chinese_remainder_trace(r1, 3, m1, 3, none, &t));
  CHECK(t.status == DATAMUNGE_ALGORITHMS_CRT_COMPLETE && t.has_solution && t.solution.remainder == 23);
  CHECK(t.step_count == 3 && t.work.attempted_merges == 3 && t.work.completed_merges == 3 && t.work.validated_moduli == 3);
  CHECK(t.steps[2].before.modulus == 15 && t.steps[2].gcd == 1);
  datamunge_algorithms_CrtTrace_free(&t);

  const datamunge_algorithms_CrtOptions one = {1, 0};
  CHECK_STATUS(datamunge_algorithms_chinese_remainder_trace(r1, 3, m1, 3, one, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CRT: attempted merge budget exhausted");
  CHECK(t.steps == NULL);
  const datamunge_algorithms_CrtOptions div = {0, 1};
  CHECK_STATUS(datamunge_algorithms_chinese_remainder(r1, 3, m1, 3, div, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "CRT: Euclidean division budget exhausted");
  return check_finish();
}
