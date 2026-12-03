/** @file powerset_examples.c
 *  @brief The n-th-symbol-from-the-end NFA generator (see powerset_examples.h). */
#include <datamunge/algorithms/powerset_examples.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_OwnedNFA_free(datamunge_algorithms_OwnedNFA* a) {
  if (!a) return;
  datamunge_free(a->row_widths);
  datamunge_free(a->list_sizes);
  datamunge_free(a->targets);
  datamunge_free(a->start_states);
  datamunge_free(a->accept);
  memset(a, 0, sizeof *a);
}

datamunge_status datamunge_algorithms_nth_from_end_nfa(int n, size_t max_states, datamunge_algorithms_OwnedNFA* out) {
  memset(out, 0, sizeof *out);
  if (n < 1 || n == INT_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "suffix NFA positive representable n");
  const size_t count = (size_t)n + 1;
  if (max_states && count > max_states) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "suffix NFA state cap");
  datamunge_algorithms_OwnedNFA a;
  memset(&a, 0, sizeof a);
  /* Lists: row 0 -> {0}, {0, 1}; rows 1..n-1 -> {i+1}, {i+1}; row n -> {}, {}. */
  const size_t target_count = 3 + 2 * ((size_t)n - 1);
  if (count > SIZE_MAX / (2 * sizeof(size_t))) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "suffix NFA state cap");
  a.row_widths = (size_t*)datamunge_alloc(count * sizeof(size_t));
  a.list_sizes = (size_t*)datamunge_alloc(2 * count * sizeof(size_t));
  a.targets = (int*)datamunge_alloc(target_count * sizeof(int));
  a.start_states = (int*)datamunge_alloc(sizeof(int));
  a.accept = (char*)datamunge_alloc(count);
  if (!a.row_widths || !a.list_sizes || !a.targets || !a.start_states || !a.accept) {
    datamunge_algorithms_OwnedNFA_free(&a);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  size_t t = 0;
  for (size_t r = 0; r < count; ++r) {
    a.row_widths[r] = 2;
    a.accept[r] = 0;
  }
  a.list_sizes[0] = 1;
  a.list_sizes[1] = 2;
  a.targets[t++] = 0;
  a.targets[t++] = 0;
  a.targets[t++] = 1;
  for (int i = 1; i < n; ++i) {
    a.list_sizes[2 * (size_t)i] = 1;
    a.list_sizes[2 * (size_t)i + 1] = 1;
    a.targets[t++] = i + 1;
    a.targets[t++] = i + 1;
  }
  a.list_sizes[2 * (size_t)n] = 0;
  a.list_sizes[2 * (size_t)n + 1] = 0;
  a.start_states[0] = 0;
  a.accept[n] = 1;
  a.nfa.num_states = n + 1;
  a.nfa.num_symbols = 2;
  a.nfa.row_count = count;
  a.nfa.row_widths = a.row_widths;
  a.nfa.list_sizes = a.list_sizes;
  a.nfa.targets = a.targets;
  a.nfa.start_states = a.start_states;
  a.nfa.start_count = 1;
  a.nfa.accept = a.accept;
  a.nfa.accept_size = count;
  *out = a;
  return DATAMUNGE_OK;
}
