/** @file cipolla_test.c
 *  @brief C tests for datamunge/algorithms/cipolla.h.
 */
#include "../check.h"

#include <datamunge/algorithms/cipolla.h>

int main(void) {
  long long root = 0;
  CHECK_OK(datamunge_algorithms_cipolla_sqrt(10, 13, &root));
  CHECK(root == 6 || root == 7);
  CHECK((root * root) % 13 == 10);
  CHECK_OK(datamunge_algorithms_cipolla_sqrt(5, 13, &root)); /* 5 is a nonresidue mod 13 */
  CHECK(root == -1);
  CHECK_OK(datamunge_algorithms_cipolla_sqrt(0, 13, &root));
  CHECK(root == 0);
  CHECK_OK(datamunge_algorithms_cipolla_sqrt(3, 2, &root));
  CHECK(root == 1);
  CHECK_STATUS(datamunge_algorithms_cipolla_sqrt(4, 15, &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cipolla: modulus must be prime");
  CHECK_STATUS(datamunge_algorithms_cipolla_sqrt(4, 1, &root), DATAMUNGE_INVALID_ARGUMENT);

  const datamunge_algorithms_CipollaOptions none = {0, 0};
  datamunge_algorithms_CipollaResult r;
  const uint64_t big = 18446744073709551557ull; /* largest 64-bit prime */
  CHECK_OK(datamunge_algorithms_cipolla_sqrt_result(4, big, none, &r));
  CHECK(r.exists && (r.root == 2 || r.root == big - 2) && r.root + r.other_root == big);
  CHECK(r.legacy_root == 2);
  bool ok = false;
  CHECK_OK(datamunge_algorithms_cipolla_root_satisfies(4, big, r.other_root, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_cipolla_root_satisfies(4, big, 3, &ok));
  CHECK(!ok);
  CHECK_STATUS(datamunge_algorithms_cipolla_root_satisfies(4, 21, 2, &ok), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_cipolla_sqrt_result(5, 13, none, &r));
  CHECK(!r.exists && r.legacy_root == -1);

  datamunge_algorithms_CipollaTrace t;
  CHECK_OK(datamunge_algorithms_cipolla_sqrt_trace(10, 13, none, &t));
  CHECK(t.path == DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_EXTENSION);
  CHECK(t.prime == 13 && t.normalized_n == 10 && t.residue_euler == 1);
  CHECK(t.candidate_count == t.work.candidate_tests && t.candidate_count >= 1);
  CHECK(t.candidates[t.candidate_count - 1].euler_value == 12 && t.candidates[t.candidate_count - 1].a == t.a);
  CHECK(t.step_count == 3); /* exponent 7 = 0b111 */
  CHECK(t.final_element.y == 0 && (t.final_element.x * t.final_element.x) % 13 == 10);
  CHECK(t.work.verification_products == 1 && t.work.primality_checks == 1);
  CHECK(t.work.extension_scalar_products == 5 * (t.work.extension_result_products + t.work.extension_base_squares));
  datamunge_algorithms_CipollaTrace_free(&t);
  CHECK(t.steps == NULL && t.candidates == NULL);
  datamunge_algorithms_CipollaTrace_free(NULL);

  CHECK_OK(datamunge_algorithms_cipolla_sqrt_trace(26, 13, none, &t));
  CHECK(t.path == DATAMUNGE_ALGORITHMS_CIPOLLA_PATH_ZERO && t.result.root == 0 && t.step_count == 0);
  datamunge_algorithms_CipollaTrace_free(&t);

  const datamunge_algorithms_CipollaOptions tight = {0, 1};
  CHECK_STATUS(datamunge_algorithms_cipolla_sqrt_trace(10, 13, tight, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cipolla: extension-product cap exhausted");
  /* 10 mod 13: a=1 gives w=4 (a residue), so a one-candidate cap fails. */
  const datamunge_algorithms_CipollaOptions one = {1, 0};
  CHECK_STATUS(datamunge_algorithms_cipolla_sqrt_result(10, 13, one, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cipolla: candidate cap exhausted");
  return check_finish();
}
