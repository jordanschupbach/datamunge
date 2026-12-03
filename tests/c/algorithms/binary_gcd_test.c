/* C tests for datamunge/algorithms/binary_gcd.h. */
#include <datamunge/algorithms/binary_gcd.h>

#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_binary_gcd(1071, 462) == 21);
  CHECK(datamunge_algorithms_binary_gcd(0, 9) == 9 && datamunge_algorithms_binary_gcd(9, 0) == 9);
  CHECK(datamunge_algorithms_binary_gcd(0, 0) == 0);
  CHECK(datamunge_algorithms_binary_gcd(UINT64_MAX, UINT64_MAX - 1) == 1);
  CHECK(datamunge_algorithms_binary_gcd((uint64_t)1 << 63, (uint64_t)3 << 40) == (uint64_t)1 << 40);
  datamunge_algorithms_BinaryGcdTrace t;
  datamunge_algorithms_binary_gcd_trace(54, 24, &t);
  CHECK(t.gcd == 6 && t.common_twos == 1 && t.initial_odd_a == 27);
  CHECK(t.step_count >= 1 && t.steps[0].smaller_odd == 3 && t.steps[0].difference == 24);
  CHECK(t.steps[t.step_count - 1].difference == 0);
  datamunge_algorithms_binary_gcd_trace(1071, 462, &t);
  CHECK(t.gcd == 21 && t.step_count == 5);
  datamunge_algorithms_binary_gcd_trace(0, 5, &t);
  CHECK(t.gcd == 5 && t.step_count == 0 && t.common_twos == 0 && t.initial_odd_a == 0);
  datamunge_algorithms_binary_gcd_trace(1, UINT64_MAX, &t);
  CHECK(t.gcd == 1 && t.step_count == 64);
  return check_finish();
}
