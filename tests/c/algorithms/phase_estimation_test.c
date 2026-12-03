/** @file phase_estimation_test.c
 *  @brief C tests for counting-register phase estimation. */
#include <datamunge/algorithms/phase_estimation.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_PhaseEstimationResult r;
  CHECK_OK(datamunge_algorithms_phase_estimation(3, 0.375, &r));
  CHECK(r.measured == 3);
  CHECK(r.estimate == 0.375);
  CHECK_NEAR(r.probability, 1.0, 1e-12);
  CHECK_OK(datamunge_algorithms_phase_estimation(0, 0.5, &r));
  CHECK(r.measured == 0 && r.estimate == 0.0);
  CHECK_NEAR(r.probability, 1.0, 1e-15);
  CHECK_OK(datamunge_algorithms_phase_estimation(6, 1.0 / 3.0, &r));
  CHECK(r.measured == 21); /* round(64 / 3) */
  CHECK_STATUS(datamunge_algorithms_phase_estimation(3, 1.0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "phase estimation qubits/phase");
  CHECK_STATUS(datamunge_algorithms_phase_estimation(-1, 0.1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_phase_estimation(21, 0.1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "phase estimation basis policy");

  datamunge_algorithms_PhaseEstimationTrace t;
  CHECK_OK(datamunge_algorithms_phase_estimation_trace(3, 0.375, NULL, &t));
  CHECK(t.size == 8 && t.qubits == 3 && t.phase == 0.375);
  CHECK(t.hadamards == 3 && t.phase_gates == 3);
  CHECK(t.result.measured == 3);
  double total = 0;
  for (size_t i = 0; i < t.size; ++i) {
    CHECK_NEAR(t.after_hadamards[i].re, 1.0 / sqrt(8.0), 1e-15);
    total += t.distribution[i];
  }
  CHECK_NEAR(total, 1.0, 1e-12);
  CHECK(t.distribution[3] == t.after_inverse_qft[3].re * t.after_inverse_qft[3].re +
                                 t.after_inverse_qft[3].im * t.after_inverse_qft[3].im);
  datamunge_algorithms_PhaseEstimationTrace_free(&t);
  CHECK(t.after_hadamards == NULL && t.size == 0);

  datamunge_algorithms_PhaseEstimationOptions o = datamunge_algorithms_PhaseEstimationOptions_default();
  o.max_trace_entries = 31;
  CHECK_STATUS(datamunge_algorithms_phase_estimation_trace(3, 0.375, &o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "phase estimation history policy");
  o.max_trace_entries = 32;
  CHECK_OK(datamunge_algorithms_phase_estimation_trace(3, 0.375, &o, &t));
  datamunge_algorithms_PhaseEstimationTrace_free(&t);
  return check_finish();
}
