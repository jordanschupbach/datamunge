/** @file fourier_sampling_test.c
 *  @brief C tests for datamunge/algorithms/fourier_sampling.h.
 */
#include "../check.h"

#include <datamunge/algorithms/fourier_sampling.h>

static datamunge_status parity5(void* user, size_t x, int* out) {
  ++*(int*)user;
  *out = __builtin_popcountll(x & 5u) & 1;
  return DATAMUNGE_OK;
}

int main(void) {
  int table[8];
  CHECK_OK(datamunge_algorithms_parity_truth_table(3, 5, table));
  CHECK(table[0] == 0 && table[1] == 1 && table[4] == 1 && table[5] == 0 && table[7] == 0);
  CHECK_STATUS(datamunge_algorithms_parity_truth_table(31, 0, table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_parity_truth_table(2, 4, table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parity_truth_table: secret has bits above n");

  datamunge_algorithms_c128 psi[8];
  CHECK_OK(datamunge_algorithms_fourier_sampling_state(table, 8, psi));
  CHECK_NEAR(psi[5].re, 1.0, 1e-12);
  CHECK_NEAR(psi[0].re, 0.0, 1e-12);
  CHECK_STATUS(datamunge_algorithms_fourier_sampling_state(table, 6, psi), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fourier_sampling_state: the truth table size must be a power of two");

  double spectrum[8];
  CHECK_OK(datamunge_algorithms_walsh_spectrum(table, 8, spectrum));
  CHECK(spectrum[5] == 1.0 && spectrum[0] == 0.0 && spectrum[3] == 0.0);
  CHECK_STATUS(datamunge_algorithms_walsh_spectrum(table, 0, spectrum), DATAMUNGE_INVALID_ARGUMENT);

  size_t shots[50], again[50];
  CHECK_OK(datamunge_algorithms_measure_shots(psi, 8, 50, 7, shots));
  for (int i = 0; i < 50; ++i) CHECK(shots[i] == 5);
  const datamunge_algorithms_c128 mix[2] = {{0.6, 0}, {0, 0.8}};
  CHECK_OK(datamunge_algorithms_measure_shots(mix, 2, 50, 11, shots));
  CHECK_OK(datamunge_algorithms_measure_shots(mix, 2, 50, 11, again));
  int ones = 0;
  for (int i = 0; i < 50; ++i) {
    CHECK(shots[i] == again[i] && shots[i] < 2);
    ones += (int)shots[i];
  }
  CHECK(ones > 20 && ones < 50);
  const datamunge_algorithms_c128 zero[2] = {{0, 0}, {0, 0}};
  CHECK_STATUS(datamunge_algorithms_measure_shots(zero, 2, 1, 1, shots), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "measure_shots: the state has zero norm");

  int calls = 0;
  size_t secret = 0;
  CHECK_OK(datamunge_algorithms_bernstein_vazirani_classical(4, parity5, &calls, &secret));
  CHECK(secret == 5 && calls == 4);
  return check_finish();
}
