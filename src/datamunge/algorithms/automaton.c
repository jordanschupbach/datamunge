/** @file automaton.c
 *  @brief Finite-automaton validation and DFA acceptance (see automaton.h).
 */
#include <datamunge/algorithms/automaton.h>

datamunge_status datamunge_algorithms_validate_nfa(const datamunge_algorithms_NFA* nfa) {
  if (nfa->num_states < 0 || nfa->num_symbols < 0 || nfa->row_count != (size_t)nfa->num_states ||
      nfa->accept_size != (size_t)nfa->num_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NFA: invalid counts or dimensions");
  size_t list = 0, t = 0;
  for (size_t r = 0; r < nfa->row_count; ++r) {
    if (nfa->row_widths[r] != (size_t)nfa->num_symbols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NFA: invalid row width");
    for (size_t k = 0; k < nfa->row_widths[r]; ++k, ++list)
      for (size_t e = 0; e < nfa->list_sizes[list]; ++e, ++t)
        if (nfa->targets[t] < 0 || nfa->targets[t] >= nfa->num_states)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NFA: invalid target");
  }
  for (size_t s = 0; s < nfa->start_count; ++s)
    if (nfa->start_states[s] < 0 || nfa->start_states[s] >= nfa->num_states)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NFA: invalid start");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_validate_dfa(const datamunge_algorithms_DFA* dfa) {
  if (dfa->num_states < 0 || dfa->num_symbols < 0 || dfa->row_count != (size_t)dfa->num_states ||
      dfa->accept_size != (size_t)dfa->num_states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA: invalid counts or dimensions");
  if (dfa->start < -1 || dfa->start >= dfa->num_states) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA: invalid start");
  size_t t = 0;
  for (size_t r = 0; r < dfa->row_count; ++r) {
    if (dfa->row_widths[r] != (size_t)dfa->num_symbols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA: invalid row width");
    for (size_t k = 0; k < dfa->row_widths[r]; ++k, ++t)
      if (dfa->targets[t] < -1 || dfa->targets[t] >= dfa->num_states)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA: invalid target");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dfa_accepts(const datamunge_algorithms_DFA* d, const int* input, size_t size,
                                                  bool* out) {
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(d));
  for (size_t i = 0; i < size; ++i)
    if (input[i] < 0 || input[i] >= d->num_symbols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA: invalid input symbol");
  int state = d->start;
  for (size_t i = 0; i < size; ++i) {
    if (state < 0) {
      *out = false;
      return DATAMUNGE_OK;
    }
    state = d->targets[(size_t)state * (size_t)d->num_symbols + (size_t)input[i]];
  }
  *out = state >= 0 && d->accept[state] != 0;
  return DATAMUNGE_OK;
}
