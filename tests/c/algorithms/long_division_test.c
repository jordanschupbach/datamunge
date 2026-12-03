/* C tests for datamunge/algorithms/long_division.h. */
#include "../check.h"

#include <datamunge/algorithms/long_division.h>

int main(void) {
  datamunge_algorithms_DivResult r;
  CHECK_OK(datamunge_algorithms_long_division(100, 7, &r));
  CHECK(r.quotient == 14 && r.remainder == 2 && r.iterations == 64);
  CHECK_OK(datamunge_algorithms_long_division(UINT64_MAX, 1, &r));
  CHECK(r.quotient == UINT64_MAX && r.remainder == 0);
  CHECK_OK(datamunge_algorithms_long_division(UINT64_MAX, UINT64_MAX - 1, &r));
  CHECK(r.quotient == 1 && r.remainder == 1);
  CHECK_OK(datamunge_algorithms_long_division(3, 10, &r));
  CHECK(r.quotient == 0 && r.remainder == 3);
  CHECK_STATUS(datamunge_algorithms_long_division(5, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "long division: zero divisor");

  datamunge_algorithms_LongDivisionStep steps[64];
  CHECK_OK(datamunge_algorithms_long_division_trace(220, 13, 0, &r, steps));
  CHECK(r.quotient == 16 && r.remainder == 12);
  CHECK(steps[0].bit == 63 && steps[63].bit == 0 && steps[63].remainder == 12 && steps[63].quotient == 16);
  int ok = 1;
  for (int i = 0; i < 64; ++i) ok &= steps[i].remainder < 13 && (steps[i].subtracted == (steps[i].trial >= 13));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_long_division_trace(220, 13, 66, &r, steps));
  CHECK_STATUS(datamunge_algorithms_long_division_trace(220, 13, 65, &r, steps), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "long division: trace quota");
  CHECK_STATUS(datamunge_algorithms_long_division_trace(220, 0, 65, &r, steps), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
