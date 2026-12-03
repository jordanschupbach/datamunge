/** @file brzozowski.c
 *  @brief Two reversal/determinisation stages over the automaton_operations and
 *         powerset_construction C kernels.
 */
#include <datamunge/algorithms/brzozowski.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <string.h>

/** @brief Out-of-memory status. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "brzozowski: out of memory"); }

/** @brief Borrowed NFA view of a reversed DFA (row/list size arrays allocated into @p widths / @p sizes). */
static datamunge_status nfa_view(const datamunge_algorithms_ReversedDfa* r, size_t** widths, size_t** sizes,
                                 datamunge_algorithms_NFA* nfa) {
  const size_t n = (size_t)r->num_states, k = (size_t)r->num_symbols;
  *widths = n ? (size_t*)datamunge_alloc(n * sizeof(size_t)) : NULL;
  const size_t lists = n * k;
  *sizes = lists != 0 ? (size_t*)datamunge_alloc(lists * sizeof(size_t)) : NULL;
  if ((n && !*widths) || (lists != 0 && !*sizes)) return no_memory();
  for (size_t s = 0; s < n; ++s) (*widths)[s] = k;
  for (size_t i = 0; i < lists; ++i) (*sizes)[i] = r->list_offsets[i + 1] - r->list_offsets[i];
  nfa->num_states = r->num_states;
  nfa->num_symbols = r->num_symbols;
  nfa->row_count = n;
  nfa->row_widths = *widths;
  nfa->list_sizes = *sizes;
  nfa->targets = r->sources;
  nfa->start_states = r->start_states;
  nfa->start_count = r->start_count;
  nfa->accept = r->accept;
  nfa->accept_size = n;
  return DATAMUNGE_OK;
}

/** @brief Determinises reverse(@p dfa) into @p out, keeping the reversal in @p reversal. */
static datamunge_status stage(const datamunge_algorithms_DFA* dfa, size_t cap,
                              datamunge_algorithms_ReversedDfa* reversal, datamunge_algorithms_PowersetTrace* out) {
  DATAMUNGE_TRY(datamunge_algorithms_reverse_dfa(dfa, reversal));
  size_t *widths = NULL, *sizes = NULL;
  datamunge_algorithms_NFA nfa;
  datamunge_status s = nfa_view(reversal, &widths, &sizes, &nfa);
  if (s == DATAMUNGE_OK) s = datamunge_algorithms_powerset_construction(&nfa, true, cap, out);
  datamunge_free(widths);
  datamunge_free(sizes);
  return s;
}

/** @brief Borrowed DFA view of a determinisation (row widths allocated into @p widths). */
static datamunge_status dfa_view(const datamunge_algorithms_PowersetTrace* t, size_t** widths,
                                 datamunge_algorithms_DFA* dfa) {
  const size_t n = (size_t)t->num_states;
  *widths = n ? (size_t*)datamunge_alloc(n * sizeof(size_t)) : NULL;
  if (n && !*widths) return no_memory();
  for (size_t s = 0; s < n; ++s) (*widths)[s] = (size_t)t->num_symbols;
  dfa->num_states = t->num_states;
  dfa->num_symbols = t->num_symbols;
  dfa->row_count = n;
  dfa->row_widths = *widths;
  dfa->targets = t->delta;
  dfa->start = t->start;
  dfa->accept = t->accept;
  dfa->accept_size = n;
  return DATAMUNGE_OK;
}

/** @brief The shared pipeline into @p t (zeroed by the caller; released by the caller on failure). */
static datamunge_status pipeline(const datamunge_algorithms_DFA* input, size_t cap1, size_t cap2, bool record,
                                 datamunge_algorithms_BrzozowskiTrace* t) {
  if (record) DATAMUNGE_TRY(datamunge_algorithms_dfa_reachable_states(input, &t->reachable_input_states,
                                                                      &t->reachable_count));
  DATAMUNGE_TRY(stage(input, cap1, &t->first_reversal, &t->first));
  size_t* widths = NULL;
  datamunge_algorithms_DFA first;
  datamunge_status s = dfa_view(&t->first, &widths, &first);
  if (s == DATAMUNGE_OK) s = stage(&first, cap2, &t->second_reversal, &t->second);
  datamunge_free(widths);
  return s;
}

void datamunge_algorithms_BrzozowskiTrace_free(datamunge_algorithms_BrzozowskiTrace* t) {
  if (!t) return;
  datamunge_free(t->reachable_input_states);
  datamunge_algorithms_ReversedDfa_free(&t->first_reversal);
  datamunge_algorithms_PowersetTrace_free(&t->first);
  datamunge_algorithms_ReversedDfa_free(&t->second_reversal);
  datamunge_algorithms_PowersetTrace_free(&t->second);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_BinaryPositionDfa_free(datamunge_algorithms_BinaryPositionDfa* d) {
  if (!d) return;
  datamunge_free(d->targets);
  datamunge_free(d->accept);
  memset(d, 0, sizeof *d);
}

datamunge_status datamunge_algorithms_brzozowski_minimize(const datamunge_algorithms_DFA* dfa,
                                                         datamunge_algorithms_PowersetTrace* out) {
  datamunge_algorithms_BrzozowskiTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s = pipeline(dfa, 0, 0, false, &t);
  if (s == DATAMUNGE_OK) {
    *out = t.second;
    memset(&t.second, 0, sizeof t.second);
  }
  datamunge_algorithms_BrzozowskiTrace_free(&t);
  return s;
}

datamunge_status datamunge_algorithms_brzozowski_minimize_trace(const datamunge_algorithms_DFA* dfa,
                                                               size_t max_first_states, size_t max_second_states,
                                                               datamunge_algorithms_BrzozowskiTrace* out) {
  datamunge_algorithms_BrzozowskiTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s = pipeline(dfa, max_first_states, max_second_states, true, &t);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_BrzozowskiTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_binary_kth_symbol_dfa(int position, datamunge_algorithms_BinaryPositionDfa* out) {
  if (position <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "binary symbol position must be positive");
  if (position > INT_MAX - 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "binary position DFA exceeds int state count");
  const size_t n = (size_t)position + 2;
  datamunge_algorithms_BinaryPositionDfa d;
  d.num_states = position + 2;
  d.targets = (int*)datamunge_alloc(n * 2 * sizeof(int));
  d.accept = (char*)datamunge_alloc(n);
  if (!d.targets || !d.accept) {
    datamunge_algorithms_BinaryPositionDfa_free(&d);
    return no_memory();
  }
  memset(d.accept, 0, n);
  for (int s = 0; s < position - 1; ++s) d.targets[2 * s] = d.targets[2 * s + 1] = s + 1;
  d.targets[2 * (position - 1)] = position + 1;
  d.targets[2 * (position - 1) + 1] = position;
  d.targets[2 * position] = d.targets[2 * position + 1] = position;
  d.targets[2 * (position + 1)] = d.targets[2 * (position + 1) + 1] = position + 1;
  d.accept[position] = 1;
  *out = d;
  return DATAMUNGE_OK;
}
