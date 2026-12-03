/* C tests for datamunge/algorithms/dfa_minimization_analysis.h. */
#include <datamunge/algorithms/dfa_minimization_analysis.h>
#include <limits.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_CompleteDfa d;
  CHECK_OK(datamunge_algorithms_hopcroft_example_dfa(&d));
  CHECK(d.num_states == 6 && d.num_symbols == 2 && d.start == 0 && !d.added_sink);
  CHECK(d.targets[0] == 1 && d.targets[1] == 2 && d.targets[11] == 5);
  CHECK(!d.accept[0] && !d.accept[1] && d.accept[2] && d.accept[3] && d.accept[4] && !d.accept[5]);
  datamunge_algorithms_CompleteDfa_free(&d);

  CHECK_OK(datamunge_algorithms_dfa_unary_threshold(2, 100000, &d));
  CHECK(d.num_states == 3 && d.num_symbols == 1 && d.start == 0);
  CHECK(d.targets[0] == 1 && d.targets[1] == 2 && d.targets[2] == 2);
  CHECK(!d.accept[0] && !d.accept[1] && d.accept[2]);
  datamunge_algorithms_CompleteDfa_free(&d);

  CHECK_OK(datamunge_algorithms_dfa_unary_threshold(0, 1, &d));
  CHECK(d.num_states == 1 && d.targets[0] == 0 && d.accept[0] == 1);
  datamunge_algorithms_CompleteDfa_free(&d);

  CHECK_STATUS(datamunge_algorithms_dfa_unary_threshold(5, 5, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopcroft policy limit");
  CHECK_STATUS(datamunge_algorithms_dfa_unary_threshold(SIZE_MAX, 0, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopcroft count overflow");
  CHECK_STATUS(datamunge_algorithms_dfa_unary_threshold((size_t)INT_MAX, 0, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DFA threshold int count");
  return check_finish();
}
