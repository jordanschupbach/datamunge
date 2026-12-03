/** @file pi_and_cordic_test.c
 *  @brief C tests for pi_and_cordic.h. */
#include "../check.h"
#include <datamunge/algorithms/pi_and_cordic.h>
#include <datamunge/base/alloc.h>
#include <string.h>

int main(void) {
  /* pi = 3.243F6A8885A308D313198A2E... */
  const char* expect = "243F6A8885A308D313198A2E03707344";
  char d[13];
  char* s = NULL;
  double f;
  int i;
  for (i = 0; i < 32; ++i) {
    const char c = expect[i];
    CHECK(datamunge_algorithms_bbp_pi_hex_digit(i) == (c <= '9' ? c - '0' : c - 'A' + 10));
  }
  CHECK_OK(datamunge_algorithms_bbp_pi_fraction(0, &f));
  CHECK(f > 0.14159 && f < 0.1416);
  CHECK_OK(datamunge_algorithms_bbp_pi_hex_digits(0, 8, d));
  CHECK_STR(d, "243F6A88");
  CHECK_OK(datamunge_algorithms_bbp_pi_hex_digits(10, 4, d));
  CHECK_STR(d, "A308");
  CHECK_OK(datamunge_algorithms_pi_hex_digits(32, &s));
  CHECK_STR(s, expect);
  datamunge_free(s);
  CHECK_OK(datamunge_algorithms_pi_hex_digits(1, &s));
  CHECK_STR(s, "2");
  datamunge_free(s);
  CHECK_STATUS(datamunge_algorithms_bbp_pi_fraction(-1, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bbp_pi_fraction: n must be non-negative");
  CHECK_STATUS(datamunge_algorithms_bbp_pi_hex_digits(0, 13, d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_pi_hex_digits(0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pi_hex_digits: count must be in [1, 1000000]");
  CHECK(s == NULL);
  return check_finish();
}
