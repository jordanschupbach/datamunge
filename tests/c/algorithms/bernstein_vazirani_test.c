/** @file bernstein_vazirani_test.c
 *  @brief C tests for datamunge/algorithms/bernstein_vazirani.h.
 */
#include "../check.h"

#include <datamunge/algorithms/bernstein_vazirani.h>

int main(void) {
  size_t out = 99;
  for (int n = 0; n <= 8; ++n)
    for (size_t s = 0; s < ((size_t)1 << n); s += 3) {
      CHECK_OK(datamunge_algorithms_bernstein_vazirani(n, s, &out));
      CHECK(out == s);
    }
  CHECK_OK(datamunge_algorithms_bernstein_vazirani(3, 13, &out)); /* bits above n are ignored */
  CHECK(out == 5);
  CHECK_STATUS(datamunge_algorithms_bernstein_vazirani(-1, 0, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_bernstein_vazirani(64, 0, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_bernstein_vazirani(63, 0, &out), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
