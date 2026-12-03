/** @file powerset_construction.c
 *  @brief Reachable-subset determinisation (powerset_construction.h). */
#include <datamunge/algorithms/powerset_construction.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_PowersetTrace Trace;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "powerset: out of memory"); }

void datamunge_algorithms_PowersetTrace_free(Trace* t) {
  if (!t) return;
  datamunge_free(t->delta);
  datamunge_free(t->accept);
  datamunge_free(t->subset_states);
  datamunge_free(t->subset_offsets);
  t->delta = NULL;
  t->accept = NULL;
  t->subset_states = NULL;
  t->subset_offsets = NULL;
  t->num_states = 0;
}

static datamunge_status grow(void** p, size_t* cap, size_t need, size_t item) {
  size_t next;
  void* q;
  if (need <= *cap) return DATAMUNGE_OK;
  next = *cap ? *cap : 16;
  while (next < need) next *= 2;
  q = datamunge_realloc(*p, next * item);
  if (!q) return no_memory();
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

static int cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

typedef struct State {
  Trace* t;
  size_t max_states;
  size_t count;             /* subsets created */
  size_t pool_cap, offsets_cap;
  int* table;               /* open-addressed subset ids, -1 empty */
  size_t table_size;
} State;

static uint64_t hash_ids(const int* ids, size_t n) {
  uint64_t h = 1469598103934665603ULL ^ n;
  size_t i;
  for (i = 0; i < n; ++i) {
    h ^= (uint32_t)ids[i];
    h *= 1099511628211ULL;
  }
  return h ^ (h >> 29);
}

static int same(const State* s, int id, const int* ids, size_t n) {
  const size_t b = s->t->subset_offsets[id], e = s->t->subset_offsets[id + 1];
  return e - b == n && (n == 0 || memcmp(s->t->subset_states + b, ids, n * sizeof(int)) == 0);
}

static datamunge_status rehash(State* s) {
  const size_t size = s->table_size ? s->table_size * 2 : 64;
  int* table = (int*)datamunge_alloc(size * sizeof(int));
  size_t i;
  if (!table) return no_memory();
  for (i = 0; i < size; ++i) table[i] = -1;
  for (i = 0; i < s->count; ++i) {
    const size_t b = s->t->subset_offsets[i], n = s->t->subset_offsets[i + 1] - b;
    size_t h = (size_t)hash_ids(s->t->subset_states + b, n) & (size - 1);
    while (table[h] >= 0) h = (h + 1) & (size - 1);
    table[h] = (int)i;
  }
  datamunge_free(s->table);
  s->table = table;
  s->table_size = size;
  return DATAMUNGE_OK;
}

/* Canonicalizes ids[0..n) in place and returns its id, or -1 for a partial empty move. */
static datamunge_status intern(State* s, int* ids, size_t n, int* out) {
  size_t i, k = 0, h;
  Trace* t = s->t;
  if (n > 1) qsort(ids, n, sizeof(int), cmp_int);
  for (i = 0; i < n; ++i)
    if (k == 0 || ids[i] != ids[k - 1]) ids[k++] = ids[i];
  n = k;
  if (n == 0 && !t->complete) {
    *out = -1;
    return DATAMUNGE_OK;
  }
  if (2 * (s->count + 1) > s->table_size) DATAMUNGE_TRY(rehash(s));
  h = (size_t)hash_ids(ids, n) & (s->table_size - 1);
  while (s->table[h] >= 0) {
    if (same(s, s->table[h], ids, n)) {
      *out = s->table[h];
      return DATAMUNGE_OK;
    }
    h = (h + 1) & (s->table_size - 1);
  }
  if (s->max_states && s->count >= s->max_states)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "powerset state budget exhausted");
  if (s->count >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "powerset state count exceeds int");
  {
    const size_t base = t->subset_offsets[s->count];
    DATAMUNGE_TRY(grow((void**)&t->subset_states, &s->pool_cap, base + n, sizeof(int)));
    DATAMUNGE_TRY(grow((void**)&t->subset_offsets, &s->offsets_cap, s->count + 2, sizeof(size_t)));
    if (n) memcpy(t->subset_states + base, ids, n * sizeof(int));
    t->subset_offsets[s->count + 1] = base + n;
  }
  if (n > t->max_subset_size) t->max_subset_size = n;
  s->table[h] = (int)s->count;
  *out = (int)s->count++;
  return DATAMUNGE_OK;
}

static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "powerset work count exceeds size_t");
  ++*value;
  return DATAMUNGE_OK;
}

static datamunge_status construct(const datamunge_algorithms_NFA* nfa, State* s, size_t* list_start) {
  Trace* t = s->t;
  const size_t symbols = (size_t)nfa->num_symbols;
  size_t current, delta_cap = 0, next_cap = 0, i;
  int* next = NULL;
  datamunge_status st = DATAMUNGE_OK;
  /* the start set is interned from a copy */
  if ((st = grow((void**)&next, &next_cap, nfa->start_count, sizeof(int))) != DATAMUNGE_OK) return st;
  if (nfa->start_count) memcpy(next, nfa->start_states, nfa->start_count * sizeof(int));
  if ((st = intern(s, next, nfa->start_count, &t->start)) != DATAMUNGE_OK) goto done;
  for (current = 0; current < s->count; ++current) {
    size_t symbol;
    if ((st = grow((void**)&t->delta, &delta_cap, (current + 1) * symbols, sizeof(int))) != DATAMUNGE_OK) goto done;
    for (symbol = 0; symbol < symbols; ++symbol) t->delta[current * symbols + symbol] = -1;
    for (symbol = 0; symbol < symbols; ++symbol) {
      size_t n = 0, m;
      int target;
      if ((st = increment(&t->transition_unions)) != DATAMUNGE_OK) goto done;
      for (m = t->subset_offsets[current]; m < t->subset_offsets[current + 1]; ++m) {
        const size_t list = (size_t)t->subset_states[m] * symbols + symbol;
        size_t k;
        for (k = list_start[list]; k < list_start[list + 1]; ++k) {
          if ((st = increment(&t->nfa_arcs_examined)) != DATAMUNGE_OK) goto done;
          if ((st = grow((void**)&next, &next_cap, n + 1, sizeof(int))) != DATAMUNGE_OK) goto done;
          next[n++] = nfa->targets[k];
        }
      }
      if ((st = intern(s, next, n, &target)) != DATAMUNGE_OK) goto done;
      t->delta[current * symbols + symbol] = target;
    }
  }
  t->num_states = (int)s->count;
  t->accept = (char*)datamunge_alloc(s->count ? s->count : 1);
  if (!t->accept) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < s->count; ++i) {
    size_t m;
    t->accept[i] = 0;
    for (m = t->subset_offsets[i]; m < t->subset_offsets[i + 1]; ++m)
      if (t->subset_states[m] >= 0 && (size_t)t->subset_states[m] < nfa->accept_size &&
          nfa->accept[t->subset_states[m]]) {
        t->accept[i] = 1;
        break;
      }
  }
done:
  datamunge_free(next);
  return st;
}

datamunge_status datamunge_algorithms_powerset_construction(const datamunge_algorithms_NFA* nfa, bool complete,
                                                           size_t max_states, Trace* out) {
  State s;
  size_t* list_start;
  size_t lists, i;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  out->start = -1;
  DATAMUNGE_TRY(datamunge_algorithms_validate_nfa(nfa));
  out->complete = complete;
  out->num_symbols = nfa->num_symbols;
  lists = (size_t)nfa->num_states * (size_t)nfa->num_symbols;
  list_start = (size_t*)datamunge_alloc((lists + 1) * sizeof(size_t));
  out->subset_offsets = (size_t*)datamunge_alloc(16 * sizeof(size_t));
  if (!list_start || !out->subset_offsets) {
    datamunge_free(list_start);
    datamunge_algorithms_PowersetTrace_free(out);
    return no_memory();
  }
  list_start[0] = 0;
  for (i = 0; i < lists; ++i) list_start[i + 1] = list_start[i] + nfa->list_sizes[i];
  out->subset_offsets[0] = 0;
  memset(&s, 0, sizeof s);
  s.t = out;
  s.max_states = max_states;
  s.offsets_cap = 16;
  st = construct(nfa, &s, list_start);
  datamunge_free(list_start);
  datamunge_free(s.table);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PowersetTrace_free(out);
    out->start = -1;
  }
  return st;
}
