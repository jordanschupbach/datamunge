/** @file powerset_construction_test.c
 *  @brief C tests for powerset_construction.h. */
#include "../check.h"
#include <datamunge/algorithms/powerset_construction.h>

int main(void) {
  /* 2 states, 1 symbol: 0 -a-> {0,1}, 1 -a-> {}; start {0}; accept {1} */
  const size_t widths[] = {1, 1}, sizes[] = {2, 0};
  const int targets[] = {1, 0}, start[] = {0, 0};
  const char accept[] = {0, 1};
  datamunge_algorithms_NFA n = {2, 1, 2, widths, sizes, targets, start, 2, accept, 2};
  datamunge_algorithms_PowersetTrace t;
  CHECK_OK(datamunge_algorithms_powerset_construction(&n, false, 0, &t));
  CHECK(t.num_states == 2 && t.start == 0 && t.num_symbols == 1);
  CHECK(t.delta[0] == 1 && t.delta[1] == 1);
  CHECK(t.accept[0] == 0 && t.accept[1] == 1);
  CHECK(t.subset_offsets[1] == 1 && t.subset_offsets[2] == 3);
  CHECK(t.subset_states[1] == 0 && t.subset_states[2] == 1);
  CHECK(t.transition_unions == 2 && t.nfa_arcs_examined == 4 && t.max_subset_size == 2 && !t.complete);
  datamunge_algorithms_PowersetTrace_free(&t);

  n.start_count = 0;
  CHECK_OK(datamunge_algorithms_powerset_construction(&n, false, 0, &t));
  CHECK(t.num_states == 0 && t.start == -1);
  datamunge_algorithms_PowersetTrace_free(&t);
  CHECK_OK(datamunge_algorithms_powerset_construction(&n, true, 0, &t));
  CHECK(t.num_states == 1 && t.start == 0 && t.delta[0] == 0 && t.accept[0] == 0 && t.complete);
  datamunge_algorithms_PowersetTrace_free(&t);

  n.start_count = 1;
  CHECK_STATUS(datamunge_algorithms_powerset_construction(&n, false, 1, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "powerset state budget exhausted");
  n.num_symbols = 2;
  CHECK_STATUS(datamunge_algorithms_powerset_construction(&n, false, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
