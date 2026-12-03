/** @file powerset_examples_test.c
 *  @brief The C suffix-position NFA generator: shape, validity, limits and errors. */
#include <datamunge/algorithms/powerset_examples.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_OwnedNFA a;
  CHECK_OK(datamunge_algorithms_nth_from_end_nfa(3, 1000000, &a));
  CHECK(a.nfa.num_states == 4 && a.nfa.num_symbols == 2 && a.nfa.row_count == 4 && a.nfa.start_count == 1);
  CHECK(a.nfa.list_sizes[0] == 1 && a.nfa.list_sizes[1] == 2 && a.nfa.targets[2] == 1);
  CHECK(a.nfa.list_sizes[6] == 0 && a.nfa.list_sizes[7] == 0 && a.nfa.accept[3] == 1 && a.nfa.accept[2] == 0);
  CHECK(a.nfa.targets[3] == 2 && a.nfa.targets[6] == 3);
  CHECK_OK(datamunge_algorithms_validate_nfa(&a.nfa));
  datamunge_algorithms_OwnedNFA_free(&a);
  CHECK(a.targets == NULL);

  CHECK_OK(datamunge_algorithms_nth_from_end_nfa(1, 2, &a));
  CHECK(a.nfa.num_states == 2 && a.nfa.accept[1] == 1);
  datamunge_algorithms_OwnedNFA_free(&a);

  CHECK_STATUS(datamunge_algorithms_nth_from_end_nfa(0, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "suffix NFA positive representable n");
  CHECK_STATUS(datamunge_algorithms_nth_from_end_nfa(INT_MAX, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_nth_from_end_nfa(5, 5, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "suffix NFA state cap");
  CHECK(a.targets == NULL);
  datamunge_algorithms_OwnedNFA_free(NULL);
  return check_finish();
}
