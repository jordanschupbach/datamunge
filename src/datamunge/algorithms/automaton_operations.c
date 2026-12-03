/** @file automaton_operations.c
 *  @brief DFA reversal, completion, reachability and product-BFS equivalence.
 */
#include <datamunge/algorithms/automaton_operations.h>

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

#include "../base/u64map.h"

typedef datamunge_algorithms_DFA DFA;

/** @brief Allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "DFA: out of memory"); }

void datamunge_algorithms_ReversedDfa_free(datamunge_algorithms_ReversedDfa* r) {
  if (!r) return;
  datamunge_free(r->list_offsets);
  datamunge_free(r->sources);
  datamunge_free(r->start_states);
  datamunge_free(r->accept);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_CompleteDfa_free(datamunge_algorithms_CompleteDfa* r) {
  if (!r) return;
  datamunge_free(r->targets);
  datamunge_free(r->accept);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_DfaEquivalence_free(datamunge_algorithms_DfaEquivalence* r) {
  if (!r) return;
  datamunge_free(r->witness);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_reverse_dfa(const DFA* d, datamunge_algorithms_ReversedDfa* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(d));
  const size_t n = (size_t)d->num_states, k = (size_t)d->num_symbols, lists = n * k;
  datamunge_algorithms_ReversedDfa r;
  memset(&r, 0, sizeof r);
  r.num_states = d->num_states;
  r.num_symbols = d->num_symbols;
  r.list_offsets = (size_t*)datamunge_calloc(lists + 1, sizeof(size_t));
  r.sources = (int*)datamunge_calloc(lists ? lists : 1, sizeof(int));
  r.start_states = (int*)datamunge_calloc(n ? n : 1, sizeof(int));
  r.accept = (char*)datamunge_calloc(n ? n : 1, 1);
  size_t* fill = (size_t*)datamunge_calloc(lists ? lists : 1, sizeof(size_t));
  if (!r.list_offsets || !r.sources || !r.start_states || !r.accept || !fill) {
    datamunge_free(fill);
    datamunge_algorithms_ReversedDfa_free(&r);
    return no_memory();
  }
  for (size_t i = 0; i < lists; ++i)
    if (d->targets[i] >= 0) ++r.list_offsets[(size_t)d->targets[i] * k + i % k + 1];
  for (size_t l = 0; l < lists; ++l) {
    r.list_offsets[l + 1] += r.list_offsets[l];
    fill[l] = r.list_offsets[l];
  }
  for (size_t s = 0; s < n; ++s)
    for (size_t a = 0; a < k; ++a) {
      const int t = d->targets[s * k + a];
      if (t >= 0) r.sources[fill[(size_t)t * k + a]++] = (int)s;
    }
  datamunge_free(fill);
  for (size_t s = 0; s < n; ++s)
    if (d->accept[s]) r.start_states[r.start_count++] = (int)s;
  if (d->start >= 0) r.accept[d->start] = 1;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_complete_dfa(const DFA* d, datamunge_algorithms_CompleteDfa* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(d));
  const size_t n = (size_t)d->num_states, k = (size_t)d->num_symbols;
  bool needed = d->start < 0;
  for (size_t i = 0; i < n * k && !needed; ++i) needed = d->targets[i] < 0;
  if (needed && d->num_states == INT_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "DFA sink exceeds int state count");
  const size_t states = n + (needed ? 1 : 0);
  datamunge_algorithms_CompleteDfa r;
  memset(&r, 0, sizeof r);
  r.targets = (int*)datamunge_calloc((states * k) != 0 ? states * k : 1, sizeof(int));
  r.accept = (char*)datamunge_calloc(states ? states : 1, 1);
  if (!r.targets || !r.accept) {
    datamunge_algorithms_CompleteDfa_free(&r);
    return no_memory();
  }
  r.num_states = (int)states;
  r.num_symbols = d->num_symbols;
  r.start = d->start;
  r.added_sink = needed;
  if (n) memcpy(r.accept, d->accept, n);
  if ((n * k) != 0) memcpy(r.targets, d->targets, n * k * sizeof(int));
  if (needed) {
    const int dead = d->num_states;
    for (size_t i = 0; i < states * k; ++i)
      if (i >= n * k || r.targets[i] < 0) r.targets[i] = dead;
    if (r.start < 0) r.start = dead;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dfa_reachable_states(const DFA* d, int** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(d));
  if (d->start < 0) return DATAMUNGE_OK;
  const size_t n = (size_t)d->num_states, k = (size_t)d->num_symbols;
  char* seen = (char*)datamunge_calloc(n, 1);
  int* order = (int*)datamunge_calloc(n, sizeof(int));
  if (!seen || !order) {
    datamunge_free(seen);
    datamunge_free(order);
    return no_memory();
  }
  size_t size = 0;
  order[size++] = d->start;
  seen[d->start] = 1;
  for (size_t head = 0; head < size; ++head)
    for (size_t a = 0; a < k; ++a) {
      const int t = d->targets[(size_t)order[head] * k + a];
      if (t >= 0 && !seen[t]) {
        seen[t] = 1;
        order[size++] = t;
      }
    }
  datamunge_free(seen);
  *out = order;
  *count = size;
  return DATAMUNGE_OK;
}

/** @brief Whether @p state accepts (the sink sentinel rejects).  @return The flag. */
static bool accepts(const DFA* d, int state) { return state < d->num_states && d->accept[state] != 0; }

/** @brief Successor with the sink sentinel num_states.  @return The successor. */
static int next(const DFA* d, int state, int symbol) {
  if (state == d->num_states) return state;
  const int t = d->targets[(size_t)state * (size_t)d->num_symbols + (size_t)symbol];
  return t < 0 ? d->num_states : t;
}

/** @brief A product node. */
typedef struct Node {
  int left;      /**< Left state or sink. */
  int right;     /**< Right state or sink. */
  size_t parent; /**< Predecessor node. */
  int symbol;    /**< Discovering symbol, -1 at the root. */
} Node;

/** @brief Product key.  @return The key. */
static uint64_t key(int l, int r) { return ((uint64_t)(uint32_t)l << 32) | (uint64_t)(uint32_t)r; }

datamunge_status datamunge_algorithms_dfa_equivalence(const DFA* left, const DFA* right, size_t max_pairs,
                                                     datamunge_algorithms_DfaEquivalence* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(left));
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(right));
  if (left->num_symbols != right->num_symbols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFA comparison: unequal alphabet sizes");
  datamunge_status s = DATAMUNGE_OK;
  datamunge_u64map index;
  datamunge_u64map_init(&index);
  Node* nodes = NULL;
  size_t size = 0, capacity = 0, unused = 0;
  int inserted = 0;
  datamunge_algorithms_DfaEquivalence r;
  memset(&r, 0, sizeof r);
  r.equivalent = true;
  nodes = (Node*)datamunge_alloc(16 * sizeof(Node));
  if (!nodes) return no_memory();
  capacity = 16;
  nodes[0].left = left->start < 0 ? left->num_states : left->start;
  nodes[0].right = right->start < 0 ? right->num_states : right->start;
  nodes[0].parent = 0;
  nodes[0].symbol = -1;
  size = 1;
  if ((s = datamunge_u64map_emplace(&index, key(nodes[0].left, nodes[0].right), 0, &unused, &inserted)) != DATAMUNGE_OK)
    goto done;
  for (size_t head = 0; head < size; ++head) {
    const Node current = nodes[head];
    ++r.pairs_examined;
    if (accepts(left, current.left) != accepts(right, current.right)) {
      r.equivalent = false;
      size_t len = 0;
      for (size_t at = head; nodes[at].symbol >= 0; at = nodes[at].parent) ++len;
      r.witness = (int*)datamunge_calloc(len ? len : 1, sizeof(int));
      if (!r.witness) {
        s = no_memory();
        goto done;
      }
      r.witness_count = len;
      for (size_t at = head; nodes[at].symbol >= 0; at = nodes[at].parent) r.witness[--len] = nodes[at].symbol;
      r.pairs_reached = size;
      goto done;
    }
    for (int a = 0; a < left->num_symbols; ++a) {
      const int tl = next(left, current.left, a), tr = next(right, current.right, a);
      size_t found = 0;
      if (datamunge_u64map_find(&index, key(tl, tr), &found)) continue;
      if (max_pairs && size >= max_pairs) {
        s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "DFA comparison pair budget exhausted");
        goto done;
      }
      if ((s = datamunge_u64map_emplace(&index, key(tl, tr), size, &unused, &inserted)) != DATAMUNGE_OK) goto done;
      if (size == capacity) {
        Node* grown = (Node*)datamunge_realloc(nodes, 2 * capacity * sizeof(Node));
        if (!grown) {
          s = no_memory();
          goto done;
        }
        nodes = grown;
        capacity *= 2;
      }
      nodes[size].left = tl;
      nodes[size].right = tr;
      nodes[size].parent = head;
      nodes[size].symbol = a;
      ++size;
    }
  }
  r.pairs_reached = size;
done:
  datamunge_free(nodes);
  datamunge_u64map_free(&index);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_DfaEquivalence_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}
