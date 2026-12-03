/** @file clock_synchronization_test.c
 *  @brief C tests for Berkeley synchronization (datamunge/algorithms/clock_synchronization.h). */
#include <datamunge/algorithms/clock_synchronization.h>

#include "../check.h"

int main(void) {
  const double clocks[4] = {10.0, 12.0, 14.0, 100.0};
  double avg = -1.0, adj[4];
  int inc[4];
  CHECK_OK(datamunge_algorithms_berkeley_sync(clocks, 4, 0.0, 0, &avg, adj, inc));
  CHECK_NEAR(avg, 34.0, 0.0);
  CHECK(inc[0] == 1 && inc[3] == 1);
  CHECK_NEAR(adj[3], -66.0, 0.0);
  CHECK_OK(datamunge_algorithms_berkeley_sync(clocks, 4, 5.0, 0, &avg, adj, inc));
  CHECK_NEAR(avg, 12.0, 0.0);
  CHECK(inc[3] == 0 && inc[2] == 1);
  CHECK_NEAR(adj[0], 2.0, 0.0);
  CHECK_STATUS(datamunge_algorithms_berkeley_sync(clocks, 4, 5.0, 9, &avg, adj, inc), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "berkeley_sync: master out of range");
  CHECK_OK(datamunge_algorithms_berkeley_sync(NULL, 0, 5.0, 9, &avg, NULL, NULL));
  CHECK(avg == 0.0);

  /* Fault-tolerant average: {10,12,14} fit in width 4; 100 is rejected. */
  CHECK_OK(datamunge_algorithms_berkeley_sync_window(clocks, 4, 4.0, &avg, adj, inc));
  CHECK_NEAR(avg, 12.0, 0.0);
  CHECK(inc[0] && inc[1] && inc[2] && !inc[3]);
  CHECK_OK(datamunge_algorithms_berkeley_sync_window(clocks, 4, 0.0, &avg, adj, inc));
  CHECK_NEAR(avg, 34.0, 0.0);
  /* Ties of group size go to the smaller spread. */
  const double tie[4] = {0.0, 1.0, 5.0, 5.5};
  CHECK_OK(datamunge_algorithms_berkeley_sync_window(tie, 4, 1.0, &avg, adj, inc));
  CHECK(!inc[0] && !inc[1] && inc[2] && inc[3]);

  CHECK_NEAR(datamunge_algorithms_crystal_drift_ppm(25.0, 25.0, 0.034), 0.0, 0.0);
  CHECK_NEAR(datamunge_algorithms_crystal_drift_ppm(35.0, 25.0, 0.034), -3.4, 1e-12);

  /* Simulation: two clocks, one day, hourly rounds. */
  const double fast[1] = {10.0}, slow[1] = {-10.0};
  const double* rows[2] = {fast, slow};
  size_t lengths[2] = {1, 1};
  datamunge_algorithms_BerkeleyNetworkOptions o = datamunge_algorithms_berkeley_network_options_default();
  datamunge_algorithms_BerkeleyNetworkTrace t;
  CHECK_OK(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 2, &o, &t));
  CHECK(t.nodes == 2 && t.rounds == 24);
  CHECK_NEAR(t.time_days[23], 1.0, 1e-12);
  CHECK_NEAR(t.before[0], 0.036, 1e-12);
  for (size_t k = 0; k < t.rounds; ++k) CHECK(t.skew_after[k] < 0.05 && t.rejected[k] == 0);
  datamunge_algorithms_BerkeleyNetworkTrace_free(&t);
  o.synchronize = false;
  CHECK_OK(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 2, &o, &t));
  CHECK_NEAR(t.after[23], 0.864, 1e-9);
  CHECK_NEAR(t.after[24 + 23], -0.864, 1e-9);
  datamunge_algorithms_BerkeleyNetworkTrace_free(&t);
  datamunge_algorithms_BerkeleyNetworkTrace_free(NULL);

  lengths[1] = 2;
  CHECK_STATUS(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 2, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_berkeley_network: ragged drift table");
  lengths[1] = 1;
  CHECK_STATUS(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 0, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_berkeley_network: no clocks or no days");
  o.master = 2;
  CHECK_STATUS(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 2, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_berkeley_network: master out of range");
  o.master = 0;
  o.max_delay = 0.0;
  CHECK_STATUS(datamunge_algorithms_simulate_berkeley_network(rows, lengths, 2, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "simulate_berkeley_network: bad interval or delays");
  return check_finish();
}
