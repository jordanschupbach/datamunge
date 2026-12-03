/** @file grover_analysis_test.c
 *  @brief C tests for Grover theory and state mass. */
#include <datamunge/algorithms/grover_analysis.h>
#include "../check.h"

int main(void) {
  double p = 0;
  CHECK_OK(datamunge_algorithms_grover_ideal_probability(0, 3, &p));
  CHECK(p == 1.0);
  CHECK_OK(datamunge_algorithms_grover_ideal_probability(1, 3, &p));
  CHECK(p == 0.5);
  CHECK_OK(datamunge_algorithms_grover_ideal_probability(2, 1, &p));
  CHECK_NEAR(p, 1.0, 1e-15);
  CHECK_OK(datamunge_algorithms_grover_ideal_probability(2, 0, &p));
  CHECK_NEAR(p, 0.25, 1e-15);
  CHECK_OK(datamunge_algorithms_grover_ideal_probability(8, 12, &p));
  CHECK(p > 0.99);
  CHECK_STATUS(datamunge_algorithms_grover_ideal_probability(3, -1, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Grover theory needs nonnegative steps");
  CHECK_STATUS(datamunge_algorithms_grover_ideal_probability(-1, 0, &p), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_c128 s[3] = {{0.6, 0}, {0, 0.8}, {0, 0}};
  double m = -1;
  CHECK_OK(datamunge_algorithms_grover_state_mass(s, 3, &m));
  CHECK_NEAR(m, 1.0, 1e-15);
  CHECK_OK(datamunge_algorithms_grover_state_mass(NULL, 0, &m));
  CHECK(m == 0.0);
  s[2].im = NAN;
  CHECK_STATUS(datamunge_algorithms_grover_state_mass(s, 3, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "state mass needs finite input");
  s[2].im = 1e200;
  CHECK_STATUS(datamunge_algorithms_grover_state_mass(s, 3, &m), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "state mass overflow");
  return check_finish();
}
