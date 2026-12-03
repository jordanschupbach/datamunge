/** @file automaton_operations_test.c
 *  @brief C tests for DFA operations (datamunge/algorithms/automaton_operations.h). */
#include <datamunge/algorithms/automaton_operations.h>

#include <datamunge/base/alloc.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  /* Ends-in-one over {0,1}: state 1 accepting. */
  const size_t w2[2] = {2, 2};
  const int t_end[4] = {0, 1, 0, 1};
  const char acc_end[2] = {0, 1};
  const datamunge_algorithms_DFA ends = {2, 2, 2, w2, t_end, 0, acc_end, 2};
  /* Partial: 0 -1-> 1, everything else missing. */
  const int t_part[4] = {-1, 1, -1, -1};
  const datamunge_algorithms_DFA part = {2, 2, 2, w2, t_part, 0, acc_end, 2};

  datamunge_algorithms_ReversedDfa r;
  CHECK_OK(datamunge_algorithms_reverse_dfa(&ends, &r));
  CHECK(r.start_count == 1 && r.start_states[0] == 1 && r.accept[0] == 1 && r.accept[1] == 0);
  /* delta'[1][1] = {0, 1}; delta'[0][0] = {0, 1}. */
  CHECK(r.list_offsets[4] == 4 && r.list_offsets[4] - r.list_offsets[3] == 2 && r.sources[r.list_offsets[3]] == 0);
  datamunge_algorithms_ReversedDfa_free(&r);
  datamunge_algorithms_ReversedDfa_free(NULL);

  datamunge_algorithms_CompleteDfa c;
  CHECK_OK(datamunge_algorithms_complete_dfa(&part, &c));
  CHECK(c.added_sink && c.num_states == 3 && c.targets[0] == 2 && c.targets[1] == 1 && c.targets[5] == 2);
  CHECK(c.accept[2] == 0 && c.start == 0);
  datamunge_algorithms_CompleteDfa_free(&c);
  CHECK_OK(datamunge_algorithms_complete_dfa(&ends, &c));
  CHECK(!c.added_sink && c.num_states == 2);
  datamunge_algorithms_CompleteDfa_free(&c);
  const datamunge_algorithms_DFA huge = {INT_MAX, 0, 0, NULL, NULL, -1, NULL, 0};
  CHECK(datamunge_algorithms_complete_dfa(&huge, &c) != DATAMUNGE_OK);

  int* order = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_dfa_reachable_states(&part, &order, &n));
  CHECK(n == 2 && order[0] == 0 && order[1] == 1);
  datamunge_free(order);

  datamunge_algorithms_DfaEquivalence e;
  CHECK_OK(datamunge_algorithms_dfa_equivalence(&ends, &ends, 0, &e));
  CHECK(e.equivalent && e.witness_count == 0 && e.pairs_reached == 2);
  datamunge_algorithms_DfaEquivalence_free(&e);
  CHECK_OK(datamunge_algorithms_dfa_equivalence(&ends, &part, 0, &e));
  CHECK(!e.equivalent && e.witness_count == 2 && e.witness[0] == 0 && e.witness[1] == 1);
  datamunge_algorithms_DfaEquivalence_free(&e);
  CHECK_STATUS(datamunge_algorithms_dfa_equivalence(&ends, &part, 1, &e), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "DFA comparison pair budget exhausted");
  const size_t w1[2] = {1, 1};
  const int t1[2] = {0, 0};
  const datamunge_algorithms_DFA unary = {2, 1, 2, w1, t1, 0, acc_end, 2};
  CHECK_STATUS(datamunge_algorithms_dfa_equivalence(&ends, &unary, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFA comparison: unequal alphabet sizes");
  return check_finish();
}
