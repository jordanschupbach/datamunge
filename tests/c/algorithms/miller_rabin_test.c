/** @file miller_rabin_test.c
 *  @brief C tests for miller_rabin.h. */
#include "../check.h"
#include <datamunge/algorithms/miller_rabin.h>

int main(void) {
  datamunge_algorithms_MillerRabinRoundTrace t;
  CHECK(!datamunge_algorithms_is_probable_prime(0));
  CHECK(!datamunge_algorithms_is_probable_prime(1));
  CHECK(datamunge_algorithms_is_probable_prime(2));
  CHECK(datamunge_algorithms_is_probable_prime(37));
  CHECK(!datamunge_algorithms_is_probable_prime(2047));
  CHECK(datamunge_algorithms_is_probable_prime(65537));
  CHECK(datamunge_algorithms_is_probable_prime(18446744073709551557ull));
  CHECK(!datamunge_algorithms_is_probable_prime(3215031751ull));
  CHECK(datamunge_algorithms_is_strong_probable_prime_base(2047, 2));
  CHECK(!datamunge_algorithms_is_strong_probable_prime_base(2047, 3));
  CHECK(datamunge_algorithms_is_strong_probable_prime_base(9, 18));

  CHECK_OK(datamunge_algorithms_miller_rabin_round_trace(17, 3, 128, &t));
  CHECK(t.d == 1 && t.s == 4 && t.passed && t.powered && t.reduced_base == 3);
  CHECK(t.residue_count >= 1 && t.residues[0] == 3);
  CHECK_OK(datamunge_algorithms_miller_rabin_round_trace(561, 2, 0, &t));
  CHECK(t.d == 35 && t.s == 4 && !t.passed && t.residue_count == 4);
  CHECK(t.powering.result == t.residues[0]);
  CHECK_OK(datamunge_algorithms_miller_rabin_round_trace(10, 3, 1, &t));
  CHECK(!t.passed && !t.powered && t.residue_count == 0);
  CHECK_STATUS(datamunge_algorithms_miller_rabin_round_trace(561, 2, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "miller_rabin_round_trace: record bound exceeded");
  return check_finish();
}
