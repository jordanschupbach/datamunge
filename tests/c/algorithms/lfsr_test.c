/** @file lfsr_test.c
 *  @brief C tests for the LFSR helpers. */
#include <datamunge/algorithms/lfsr.h>
#include <math.h>
#include <string.h>
#include "../check.h"

int main(void) {
  const int conn[] = {1, 0, 1, 1}; /* x^3 + x^2 + 1: primitive, period 7 */
  const int seed[] = {1, 0, 0};
  int s[14];
  CHECK_OK(datamunge_algorithms_lfsr_sequence(conn, 4, seed, 3, 14, s));
  CHECK(s[0] == 1 && s[1] == 0 && s[2] == 0);
  for (int i = 0; i < 7; ++i) CHECK(s[i] == s[i + 7]);
  CHECK_STATUS(datamunge_algorithms_lfsr_sequence(conn, 4, seed, 2, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lfsr_sequence: the seed must hold one bit per register stage");
  long long period;
  CHECK_OK(datamunge_algorithms_lfsr_period(conn, 4, seed, 3, 100, &period));
  CHECK(period == 7);
  CHECK_OK(datamunge_algorithms_lfsr_period(conn, 4, seed, 3, 3, &period));
  CHECK(period == 0);
  const int zero[] = {0, 0, 0};
  CHECK_STATUS(datamunge_algorithms_lfsr_period(conn, 4, zero, 3, 100, &period), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lfsr_period: the all-zero seed never moves");

  int code[5];
  datamunge_algorithms_lfsr_seed(5, 5, code);
  CHECK(code[0] == 1 && code[1] == 0 && code[2] == 1 && code[4] == 0);
  int score[8];
  CHECK_OK(datamunge_algorithms_lfsr_correlation_scan(conn, 4, s, 14, score));
  CHECK(score[1] == 14); /* seed 1,0,0 packs to code 1 */
  const int none[] = {1};
  CHECK_STATUS(datamunge_algorithms_lfsr_correlation_scan(none, 1, s, 14, score), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lfsr_correlation_scan: need 1 to 30 stages");

  int profile[14];
  CHECK_OK(datamunge_algorithms_linear_complexity_profile(s, 14, profile));
  CHECK(profile[0] == 1 && profile[13] == 3);
  CHECK(datamunge_algorithms_expected_linear_complexity(0) == 0.0);
  CHECK(fabs(datamunge_algorithms_expected_linear_complexity(1000) - (500.0 + 4.0 / 18.0)) < 1e-12);

  const int a[] = {1, 1, 0, 0}, b[] = {1, 0, 1}, c[] = {0, 0, 1, 1};
  int z[4];
  datamunge_algorithms_geffe_sequence(a, 4, b, 3, c, 4, z);
  CHECK(z[0] == 1 && z[1] == 0 && z[2] == 0);
  datamunge_algorithms_xor_bits(a, 4, c, 4, z);
  CHECK(z[0] == 1 && z[1] == 1 && z[2] == 1);
  int bits[16];
  datamunge_text t = {"A\xff", 2};
  datamunge_algorithms_bytes_to_bits(t, bits);
  CHECK(bits[1] == 1 && bits[7] == 1 && bits[0] == 0 && bits[8] == 1);
  char back[2];
  datamunge_algorithms_bits_to_bytes(bits, 10, back);
  CHECK(back[0] == 'A' && (unsigned char)back[1] == 0xC0);
  return check_finish();
}
