/* C tests for datamunge/algorithms/hopfield_network.h */
#include "../check.h"
#include <datamunge/algorithms/hopfield_network.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>

int main(void) {
  const int p0[6] = {1, -1, 1, -1, 1, -1};
  const int noisy[6] = {-1, -1, 1, -1, 1, -1};
  const int bad[6] = {1, 0, 1, -1, 1, -1};
  const int* patterns[1] = {p0};
  const size_t psizes[1] = {6};
  datamunge_algorithms_HopfieldOptions none = {0, 0, 0};
  datamunge_algorithms_HopfieldOptions tight = {0, 0, 20};
  double* w = NULL;
  const double* rows[6];
  size_t sizes[6], n = 0, i, d = 9, sq = 0;
  double e = 0;
  datamunge_algorithms_HopfieldRecallRun r;
  datamunge_algorithms_HopfieldRecallTrace t;
  CHECK_OK(datamunge_algorithms_hopfield_train(patterns, psizes, 1, none, &w, &n));
  CHECK(n == 6 && w[0] == 0 && w[1] == -1.0 / 6 && w[2] == 1.0 / 6);
  for (i = 0; i < 6; ++i) {
    rows[i] = w + 6 * i;
    sizes[i] = 6;
  }
  CHECK_OK(datamunge_algorithms_hopfield_energy(rows, sizes, 6, p0, 6, &e));
  CHECK(fabs(e - (-2.5)) < 1e-12); /* -1/2 * 30 * (1/6) */
  CHECK_OK(datamunge_algorithms_hopfield_recall_run(rows, sizes, 6, noisy, 6, 10, 3, none, &r));
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_HOPFIELD_NO_CHANGE && r.sweeps == 2 && r.work.flips == 1);
  CHECK(r.work.field_terms == 72 && r.work.neuron_updates == 12);
  CHECK_OK(datamunge_algorithms_hopfield_hamming(r.state, 6, p0, 6, &d));
  CHECK(d == 0);
  datamunge_algorithms_HopfieldRecallRun_free(&r);
  CHECK_OK(datamunge_algorithms_hopfield_recall_trace(rows, sizes, 6, noisy, 6, 10, 3, none, &t));
  CHECK(t.sweep_count == 2 && t.captured_entries == 7 + 2 * 19 && t.sweeps[0].flips == 1);
  CHECK(t.sweeps[1].energy_before == t.sweeps[0].energy_after && t.sweeps[1].energy_after == e);
  CHECK(t.run.work.diagnostic_energy_terms == 36 * 3 && t.states_after[6] == 1);
  {
    int seen[6] = {0, 0, 0, 0, 0, 0}, ok = 1;
    for (i = 0; i < 6; ++i) seen[t.orders[6 + i]]++;
    for (i = 0; i < 6; ++i) ok &= seen[i] == 1 && t.updates[i].neuron == t.orders[i];
    CHECK(ok);
  }
  datamunge_algorithms_HopfieldRecallTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_hopfield_recall_trace(rows, sizes, 6, noisy, 6, 10, 3, tight, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopfield history policy");
  CHECK_OK(datamunge_algorithms_hopfield_recall_run(rows, sizes, 6, noisy, 6, 0, 3, none, &r));
  CHECK(r.sweeps == 0 && r.stop == DATAMUNGE_ALGORITHMS_HOPFIELD_SWEEP_LIMIT && r.state[0] == -1);
  datamunge_algorithms_HopfieldRecallRun_free(&r);
  CHECK_STATUS(datamunge_algorithms_hopfield_recall_run(rows, sizes, 6, bad, 6, 1, 3, none, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield signs must be -1 or +1");
  CHECK_STATUS(datamunge_algorithms_hopfield_recall_run(rows, sizes, 6, noisy, 5, 1, 3, none, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield state length");
  w[1] = 5;
  CHECK_STATUS(datamunge_algorithms_hopfield_energy(rows, sizes, 6, p0, 6, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield finite symmetric zero-diagonal weights required");
  sizes[2] = 5;
  CHECK_STATUS(datamunge_algorithms_hopfield_network(rows, sizes, 6), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield square weights required");
  datamunge_free(w);
  CHECK_STATUS(datamunge_algorithms_hopfield_square(SIZE_MAX, &sq), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_hopfield_admit(101, (datamunge_algorithms_HopfieldOptions){100, 0, 0}),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopfield matrix policy");
  CHECK_STATUS(datamunge_algorithms_hopfield_hamming(p0, 6, p0, 5, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_hopfield_train(patterns, psizes, 0, none, &w, &n));
  CHECK(n == 0 && w == NULL);
  return check_finish();
}
