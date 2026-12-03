/** @file viterbi_test.c
 *  @brief C tests for Viterbi decoding. */
#include <datamunge/algorithms/viterbi.h>
#include <math.h>
#include "../check.h"

int main(void) {
  /* Wikipedia "healthy/fever" example: obs normal, cold, dizzy -> H, H, F, p = 0.01512. */
  const double pi[2] = {0.6, 0.4};
  const double a0[2] = {0.7, 0.3}, a1[2] = {0.4, 0.6};
  const double b0[3] = {0.5, 0.4, 0.1}, b1[3] = {0.1, 0.3, 0.6};
  const double* A[2] = {a0, a1};
  const double* B[2] = {b0, b1};
  const size_t aw[2] = {2, 2}, bw[2] = {3, 3};
  datamunge_algorithms_HiddenMarkovModel m = {pi, 2, A, aw, 2, B, bw, 2};
  const size_t obs[3] = {0, 1, 2};
  datamunge_algorithms_ViterbiWork w;
  CHECK_OK(datamunge_algorithms_viterbi_work(&m, obs, 3, &w));
  CHECK(w.possible && w.state_count == 3);
  CHECK(w.states[0] == 0 && w.states[1] == 0 && w.states[2] == 1);
  CHECK_NEAR(exp(w.log_probability), 0.01512, 1e-12);
  CHECK(w.rows == 3 && w.cols == 2 && w.transition_terms == 8);
  CHECK_NEAR(w.delta[0], log(0.3), 1e-15);
  CHECK(w.predecessor[2 * 2 + 1] == 0);
  datamunge_algorithms_ViterbiWork_free(&w);
  CHECK(w.states == NULL);

  CHECK_OK(datamunge_algorithms_viterbi_work(&m, obs, 0, &w));
  CHECK(w.possible && w.state_count == 0 && w.log_probability == 0 && w.rows == 0);
  datamunge_algorithms_ViterbiWork_free(&w);

  /* Impossible: state 0 cannot emit symbol 1 and state 1 is unreachable. */
  const double pz[2] = {1, 0};
  const double z0[2] = {1, 0}, e0[2] = {1, 0}, e1[2] = {0, 1};
  const double* Z[2] = {z0, z0};
  const double* E[2] = {e0, e1};
  const size_t w2[2] = {2, 2};
  datamunge_algorithms_HiddenMarkovModel imp = {pz, 2, Z, w2, 2, E, w2, 2};
  const size_t o2[2] = {0, 1};
  CHECK_OK(datamunge_algorithms_viterbi_work(&imp, o2, 2, &w));
  CHECK(!w.possible && w.states == NULL && isinf(w.log_probability) && w.log_probability < 0);
  datamunge_algorithms_ViterbiWork_free(&w);
  datamunge_algorithms_ViterbiWork_free(NULL);

  const size_t badobs[1] = {7};
  CHECK(datamunge_algorithms_viterbi_work(&m, badobs, 1, &w) != DATAMUNGE_OK);
  return check_finish();
}
