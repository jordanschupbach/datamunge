/** @file rule_learners_test.c
 *  @brief C tests of ZeroR (datamunge/algorithms/rule_learners.h).
 */
#include <datamunge/algorithms/rule_learners.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ZeroRModel m;
  const int labels[5] = {2, 1, 2, 1, 7};
  CHECK_OK(datamunge_algorithms_zero_r_train(labels, 5, &m));
  CHECK(m.prediction == 1 && m.majority_count == 2 && m.total == 5);
  CHECK_NEAR(datamunge_algorithms_ZeroRModel_accuracy(&m), 0.4, 1e-15);
  CHECK(datamunge_algorithms_zero_r_predict(&m) == 1);
  const int skewed[4] = {-3, 9, -3, -3};
  CHECK_OK(datamunge_algorithms_zero_r_train(skewed, 4, &m));
  CHECK(m.prediction == -3 && m.majority_count == 3);
  CHECK_OK(datamunge_algorithms_zero_r_train(NULL, 0, &m));
  CHECK(m.prediction == 0 && m.majority_count == 0 && m.total == 0);
  CHECK(datamunge_algorithms_ZeroRModel_accuracy(&m) == 0.0);
  return check_finish();
}
