/** @file qft_test.c
 *  @brief The C QFT network: closed forms, round trips, gate counts, histories and errors. */
#include <datamunge/algorithms/qft.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* QFT of |0...0> is the uniform superposition. */
  datamunge_algorithms_c128 s[8] = {{1, 0}};
  datamunge_algorithms_QFTTrace t;
  CHECK_OK(datamunge_algorithms_qft_run(s, 8, 3, false, NULL, true, &t));
  CHECK(t.size == 8 && t.hadamards == 3 && t.phase_gates == 3 && t.swaps == 1 && t.gate_count == 7);
  for (size_t i = 0; i < 8; ++i) CHECK_NEAR(t.state[i].re, 1 / sqrt(8.0), 1e-15);
  CHECK(t.initial[0].re == 1 && t.gates[0].kind == DATAMUNGE_ALGORITHMS_FOURIER_HADAMARD && t.gates[0].target == 2);
  CHECK(t.gates[1].kind == DATAMUNGE_ALGORITHMS_FOURIER_CONTROLLED_PHASE && t.gates[1].control == 1);
  CHECK_NEAR(t.gates[1].angle, 3.14159265358979323846 / 2, 0);
  CHECK(t.gates[6].kind == DATAMUNGE_ALGORITHMS_FOURIER_SWAP && t.gates[6].after_begin == 48);

  /* The inverse network undoes the forward one. */
  datamunge_algorithms_QFTTrace u;
  CHECK_OK(datamunge_algorithms_qft_run(t.state, 8, 3, true, NULL, false, &u));
  CHECK_NEAR(u.state[0].re, 1, 1e-15);
  for (size_t i = 1; i < 8; ++i) CHECK_NEAR(fabs(u.state[i].re) + fabs(u.state[i].im), 0, 1e-15);
  CHECK(u.gates == NULL && u.initial == NULL);
  datamunge_algorithms_QFTTrace_free(&u);
  datamunge_algorithms_QFTTrace_free(&t);
  CHECK(t.state == NULL);

  /* n = 0 is the identity on one amplitude. */
  datamunge_algorithms_c128 one[1] = {{0.5, -2}};
  CHECK_OK(datamunge_algorithms_qft_run(one, 1, 0, false, NULL, false, &t));
  CHECK(t.state[0].re == 0.5 && t.state[0].im == -2 && t.hadamards == 0);
  datamunge_algorithms_QFTTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_qft_run(s, 7, 3, false, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fourier state shape");
  CHECK_STATUS(datamunge_algorithms_qft_run(s, 8, -1, false, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fourier qubit count");
  s[3].im = NAN;
  CHECK_STATUS(datamunge_algorithms_qft_run(s, 8, 3, false, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fourier input finite");
  s[3].im = 0;
  s[0].re = 1.7e308;
  s[4].re = 1.7e308;
  CHECK_STATUS(datamunge_algorithms_qft_run(s, 8, 3, false, NULL, false, &t), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Fourier nonfinite amplitude");
  datamunge_algorithms_QFTOptions o = datamunge_algorithms_QFTOptions_default();
  CHECK(o.max_basis_states == 1048576 && o.max_trace_entries == 1000000);
  o.max_basis_states = 4;
  CHECK_STATUS(datamunge_algorithms_qft_run(s, 8, 3, false, &o, false, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fourier basis cap");
  o = datamunge_algorithms_QFTOptions_default();
  o.max_trace_entries = 30;
  s[0].re = 1;
  s[4].re = 0;
  CHECK_STATUS(datamunge_algorithms_qft_run(s, 8, 3, false, &o, true, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fourier history cap");
  CHECK(t.state == NULL);

  datamunge_algorithms_c128* comb = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algorithms_qft_comb(4, 4, 1, NULL, &comb, &size));
  CHECK(size == 16 && comb[1].re == 0.5 && comb[5].re == 0.5 && comb[13].re == 0.5 && comb[2].re == 0);
  datamunge_free(comb);
  CHECK_STATUS(datamunge_algorithms_qft_comb(4, 0, 1, NULL, &comb, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fourier comb support");
  CHECK_STATUS(datamunge_algorithms_qft_comb(-1, 1, 0, NULL, &comb, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fourier comb qubits");
  CHECK_STATUS(datamunge_algorithms_qft_comb(21, 1, 0, NULL, &comb, &size), DATAMUNGE_LENGTH_ERROR);
  CHECK(comb == NULL && size == 0);
  datamunge_algorithms_QFTTrace_free(NULL);
  return check_finish();
}
