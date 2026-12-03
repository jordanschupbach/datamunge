/** @file quantum_sim_test.c
 *  @brief C tests for the state-vector simulator (quantum_sim.h). */
#include <datamunge/algorithms/quantum_sim.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_c128 s[4];
  datamunge_algorithms_qstate_zero(s, 4);
  CHECK(s[0].re == 1.0 && s[1].re == 0.0 && s[3].im == 0.0);

  /* Bell state: H on qubit 0 then CNOT(0 -> 1). */
  datamunge_algorithms_h_gate(s, 4, 0);
  datamunge_algorithms_cnot(s, 4, 0, 1);
  double p[4];
  datamunge_algorithms_probabilities(s, 4, p);
  CHECK_NEAR(p[0], 0.5, 1e-15);
  CHECK_NEAR(p[3], 0.5, 1e-15);
  CHECK(p[1] == 0.0 && p[2] == 0.0);
  CHECK_NEAR(datamunge_algorithms_prob_one(s, 4, 1), 0.5, 1e-15);
  CHECK(datamunge_algorithms_most_probable(s, 4) == 0);

  /* X on qubit 1 of |00> gives |10> = index 2; swapping the qubits gives index 1. */
  datamunge_algorithms_qstate_zero(s, 4);
  datamunge_algorithms_x_gate(s, 4, 1);
  CHECK(s[2].re == 1.0 && datamunge_algorithms_most_probable(s, 4) == 2);
  datamunge_algorithms_swap_qubits(s, 4, 0, 1);
  CHECK(s[1].re == 1.0 && s[2].re == 0.0);

  /* Phase pi on |1> flips the sign; controlled phase only touches |11>. */
  datamunge_algorithms_qstate_zero(s, 4);
  datamunge_algorithms_x_gate(s, 4, 0);
  datamunge_algorithms_phase_gate(s, 4, 0, acos(-1.0));
  CHECK_NEAR(s[1].re, -1.0, 1e-15);
  datamunge_algorithms_controlled_phase(s, 4, 0, 1, 1.0);
  CHECK_NEAR(s[1].re, -1.0, 1e-15);
  datamunge_algorithms_x_gate(s, 4, 1);
  datamunge_algorithms_controlled_phase(s, 4, 0, 1, acos(-1.0) / 2);
  CHECK_NEAR(s[3].re, 0.0, 1e-15);
  CHECK_NEAR(s[3].im, -1.0, 1e-15);

  /* A general gate: [[0, i], [i, 0]] maps |0> to i|1>. */
  datamunge_algorithms_c128 t[2];
  datamunge_algorithms_qstate_zero(t, 2);
  const datamunge_algorithms_c128 z = {0, 0}, i = {0, 1};
  datamunge_algorithms_apply_single(t, 2, 0, z, i, i, z);
  CHECK(t[0].re == 0.0 && t[1].re == 0.0 && t[1].im == 1.0);
  return check_finish();
}
