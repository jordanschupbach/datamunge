/** @file karn_test.c
 *  @brief C tests for the Karn RTO estimator. */
#include <datamunge/algorithms/karn.h>
#include <math.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_KarnEstimator k;
  datamunge_algorithms_KarnEvent e;
  CHECK_STATUS(datamunge_algorithms_KarnEstimator_init(&k, 0.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Karn positive finite initial RTO");
  CHECK_STATUS(datamunge_algorithms_KarnEstimator_init(&k, NAN), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_KarnEstimator_init(&k, 1.0));
  CHECK(k.state.rto == 1.0 && !k.state.initialized);

  CHECK_OK(datamunge_algorithms_KarnEstimator_ack(&k, 5.0, true, &e));
  CHECK(e.action == DATAMUNGE_ALGORITHMS_KARN_IGNORED_ACK && !k.state.initialized && k.state.rto == 1.0);
  CHECK_OK(datamunge_algorithms_KarnEstimator_ack(&k, NAN, true, NULL));

  CHECK_OK(datamunge_algorithms_KarnEstimator_ack(&k, 2.0, false, &e));
  CHECK(e.action == DATAMUNGE_ALGORITHMS_KARN_FIRST_SAMPLE);
  CHECK(k.state.srtt == 2.0 && k.state.rttvar == 1.0 && k.state.rto == 6.0 && k.state.initialized);
  CHECK(e.before.rto == 1.0 && e.after.rto == 6.0);

  CHECK_OK(datamunge_algorithms_KarnEstimator_ack(&k, 4.0, false, &e));
  CHECK(e.action == DATAMUNGE_ALGORITHMS_KARN_CLEAN_SAMPLE);
  CHECK(k.state.rttvar == 1.25 && k.state.srtt == 2.25 && k.state.rto == 7.25);

  CHECK_OK(datamunge_algorithms_KarnEstimator_timeout(&k, &e));
  CHECK(e.action == DATAMUNGE_ALGORITHMS_KARN_TIMEOUT && k.state.rto == 14.5 && k.state.srtt == 2.25);

  CHECK_STATUS(datamunge_algorithms_KarnEstimator_ack(&k, -1.0, false, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Karn clean sample");
  CHECK(k.state.rto == 14.5);

  datamunge_algorithms_KarnEstimator big;
  CHECK_OK(datamunge_algorithms_KarnEstimator_init(&big, 1e308));
  CHECK_STATUS(datamunge_algorithms_KarnEstimator_timeout(&big, NULL), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Karn timeout overflow");
  CHECK(big.state.rto == 1e308);
  CHECK_STATUS(datamunge_algorithms_KarnEstimator_ack(&big, 1e308, false, NULL), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Karn estimate overflow");
  CHECK(!big.state.initialized);
  return check_finish();
}
