/** @file brzozowski_test.c
 *  @brief C tests for datamunge/algorithms/brzozowski.h.
 */
#include "../check.h"

#include <datamunge/algorithms/brzozowski.h>

int main(void) {
  /* Two equivalent accepting states over one symbol collapse to one. */
  const size_t widths[2] = {1, 1};
  const int targets[2] = {1, 0};
  const char accept[2] = {1, 1};
  const datamunge_algorithms_DFA d = {2, 1, 2, widths, targets, 0, accept, 2};
  datamunge_algorithms_PowersetTrace m;
  CHECK_OK(datamunge_algorithms_brzozowski_minimize(&d, &m));
  CHECK(m.num_states == 1 && m.start == 0 && m.accept[0] && m.delta[0] == 0);
  datamunge_algorithms_PowersetTrace_free(&m);

  datamunge_algorithms_BrzozowskiTrace t;
  CHECK_OK(datamunge_algorithms_brzozowski_minimize_trace(&d, 0, 0, &t));
  CHECK(t.reachable_count == 2 && t.reachable_input_states[0] == 0);
  CHECK(t.first_reversal.num_states == 2 && t.first_reversal.start_count == 2);
  CHECK(t.second.num_states == 1);
  datamunge_algorithms_BrzozowskiTrace_free(&t);
  datamunge_algorithms_BrzozowskiTrace_free(NULL);

  datamunge_algorithms_BinaryPositionDfa k;
  CHECK_OK(datamunge_algorithms_binary_kth_symbol_dfa(3, &k));
  CHECK(k.num_states == 5 && k.accept[3] && !k.accept[4]);
  CHECK(k.targets[2 * 2] == 4 && k.targets[2 * 2 + 1] == 3);
  size_t kw[5] = {2, 2, 2, 2, 2};
  const datamunge_algorithms_DFA kd = {5, 2, 5, kw, k.targets, 0, k.accept, 5};
  CHECK_OK(datamunge_algorithms_brzozowski_minimize_trace(&kd, 0, 0, &t));
  CHECK(t.first.num_states == 8 + 1 || t.first.num_states >= 8);
  CHECK(t.second.num_states == 5);
  datamunge_algorithms_BrzozowskiTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_brzozowski_minimize_trace(&kd, 3, 0, &t), DATAMUNGE_RUNTIME_ERROR);
  datamunge_algorithms_BinaryPositionDfa_free(&k);

  CHECK_STATUS(datamunge_algorithms_binary_kth_symbol_dfa(0, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "binary symbol position must be positive");
  CHECK_STATUS(datamunge_algorithms_binary_kth_symbol_dfa(2147483647, &k), DATAMUNGE_OVERFLOW);

  const int bad_targets[2] = {2, 0};
  const datamunge_algorithms_DFA bad = {2, 1, 2, widths, bad_targets, 0, accept, 2};
  CHECK_STATUS(datamunge_algorithms_brzozowski_minimize(&bad, &m), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
