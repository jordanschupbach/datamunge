/** @file cristian_test.c
 *  @brief The C Cristian synchronization: estimates, bounds, intervals, exchanges, selection, errors. */
#include <datamunge/algorithms/cristian.h>
#include <math.h>

#include "../check.h"

int main(void) {
  double v = 0;
  CHECK_OK(datamunge_algorithms_cristian_estimate(10, 4, &v));
  CHECK(v == 12);
  CHECK_STATUS(datamunge_algorithms_cristian_estimate(10, -1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cristian: invalid timestamp or RTT");
  CHECK_STATUS(datamunge_algorithms_cristian_estimate(1.7e308, 1.7e308, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Cristian: timestamp overflow");
  CHECK_OK(datamunge_algorithms_cristian_error_bound(4, 1, &v));
  CHECK(v == 1);
  CHECK_STATUS(datamunge_algorithms_cristian_error_bound(4, 3, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cristian: infeasible minimum latency");

  datamunge_algorithms_CristianProbe p = {100, 10, 2, 2};
  datamunge_algorithms_CristianAnalysis a;
  CHECK_OK(datamunge_algorithms_cristian_analyze(&p, &a));
  CHECK(a.network_round_trip == 8 && a.estimate_delay == 4 && a.error_bound == 2);
  CHECK(a.lower_time == 102 && a.estimate == 104 && a.upper_time == 106);
  p.server_processing = 11;
  CHECK_STATUS(datamunge_algorithms_cristian_analyze(&p, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cristian: invalid observation");

  datamunge_algorithms_CristianExchange e;
  CHECK_OK(datamunge_algorithms_cristian_exchange(50, 3, 1, 1, 0.5, &e));
  CHECK(e.analysis.probe.round_trip_time == 5 && e.receipt_time == 51 && e.model_error == 1);
  CHECK(e.analysis.estimate - e.receipt_time == e.model_error);
  CHECK_STATUS(datamunge_algorithms_cristian_exchange(50, 0.25, 1, 1, 0.5, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cristian: invalid controlled exchange");

  const datamunge_algorithms_CristianProbe probes[] = {{0, 6, 0, 0}, {0, 2, 0, 0}, {0, 2, 0, 0}, {0, 4, 0, 0}};
  datamunge_algorithms_CristianSelection s;
  CHECK_OK(datamunge_algorithms_cristian_select(probes, 4, 0, &s));
  CHECK(s.has_probe && s.index == 1 && s.probe_count == 4 && s.probes[3].error_bound == 2);
  datamunge_algorithms_CristianSelection_free(&s);
  CHECK(s.probes == NULL);
  CHECK_OK(datamunge_algorithms_cristian_select(NULL, 0, 0, &s));
  CHECK(!s.has_probe && s.probe_count == 0);
  CHECK_STATUS(datamunge_algorithms_cristian_select(probes, 4, 3, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cristian: complete probe cap exceeded");
  return check_finish();
}
