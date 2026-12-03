/* C tests for datamunge/algorithms/automaton.h. */
#include <datamunge/algorithms/automaton.h>

#include "../check.h"

int main(void) {
  /* Accepts words ending in symbol 1: d = {{0,1},{0,1}}, start 0, accept {0,1}. */
  const size_t widths[] = {2, 2};
  const int targets[] = {0, 1, 0, 1};
  const char accept[] = {0, 1};
  datamunge_algorithms_DFA d = {2, 2, 2, widths, targets, 0, accept, 2};
  CHECK_OK(datamunge_algorithms_validate_dfa(&d));
  bool ok = false;
  const int w1[] = {1}, w2[] = {1, 0};
  CHECK_OK(datamunge_algorithms_dfa_accepts(&d, w1, 1, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_dfa_accepts(&d, w2, 2, &ok));
  CHECK(!ok);
  CHECK_OK(datamunge_algorithms_dfa_accepts(&d, NULL, 0, &ok));
  CHECK(!ok);
  const int bad_word[] = {2};
  CHECK_STATUS(datamunge_algorithms_dfa_accepts(&d, bad_word, 1, &ok), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFA: invalid input symbol");

  /* Partial DFA: the sink rejects. */
  const size_t w_one[] = {1};
  const int sink[] = {-1};
  const char yes[] = {1};
  datamunge_algorithms_DFA p = {1, 1, 1, w_one, sink, 0, yes, 1};
  const int zero[] = {0};
  CHECK_OK(datamunge_algorithms_dfa_accepts(&p, NULL, 0, &ok));
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_dfa_accepts(&p, zero, 1, &ok));
  CHECK(!ok);
  p.start = 1;
  CHECK_STATUS(datamunge_algorithms_validate_dfa(&p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFA: invalid start");
  p.start = 0;
  p.accept_size = 2;
  CHECK_STATUS(datamunge_algorithms_validate_dfa(&p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFA: invalid counts or dimensions");
  const int bad_target[] = {3};
  datamunge_algorithms_DFA q = {1, 1, 1, w_one, bad_target, 0, yes, 1};
  CHECK_STATUS(datamunge_algorithms_validate_dfa(&q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DFA: invalid target");
  datamunge_algorithms_DFA empty = {0, 0, 0, NULL, NULL, -1, NULL, 0};
  CHECK_OK(datamunge_algorithms_validate_dfa(&empty));

  /* NFA {1 state, 1 symbol, delta {{{0,0}}}, starts {0,0}, accept {1}}. */
  const size_t lists[] = {2};
  const int nt[] = {0, 0};
  const int starts[] = {0, 0};
  datamunge_algorithms_NFA n = {1, 1, 1, w_one, lists, nt, starts, 2, yes, 1};
  CHECK_OK(datamunge_algorithms_validate_nfa(&n));
  const int bad_start[] = {1};
  n.start_states = bad_start;
  n.start_count = 1;
  CHECK_STATUS(datamunge_algorithms_validate_nfa(&n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NFA: invalid start");
  const size_t w_two[] = {2};
  n.row_widths = w_two;
  CHECK_STATUS(datamunge_algorithms_validate_nfa(&n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NFA: invalid row width");
  n.num_states = -1;
  CHECK_STATUS(datamunge_algorithms_validate_nfa(&n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NFA: invalid counts or dimensions");
  return check_finish();
}
