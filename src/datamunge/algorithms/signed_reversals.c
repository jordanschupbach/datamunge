/** @file signed_reversals.c
 *  @brief Validated BFS over signed reversals storing selected predecessor states. */
#include <datamunge/algorithms/signed_reversals.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status validate(const int* p, size_t n) {
  if (n > (size_t)INT_MAX - 1) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reversal: indices");
  unsigned char* seen = (unsigned char*)datamunge_alloc(n + 1);
  if (!seen) return nomem();
  memset(seen, 0, n + 1);
  for (size_t k = 0; k < n; ++k) {
    const long long a = p[k] < 0 ? -(long long)p[k] : (long long)p[k];
    if (a < 1 || a > (long long)n || seen[a]) {
      datamunge_free(seen);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reversal: permutation");
    }
    seen[a] = 1;
  }
  datamunge_free(seen);
  return DATAMUNGE_OK;
}

static void apply(int* p, int i, int j) {
  while (i < j) {
    const int t = p[i];
    p[i] = p[j];
    p[j] = t;
    p[i] = -p[i];
    p[j] = -p[j];
    ++i;
    --j;
  }
  if (i == j) p[i] = -p[i];
}

static int bp(const int* p, size_t n) {
  int count = 0, previous = 0;
  for (size_t k = 0; k < n; ++k) {
    if ((long long)p[k] != (long long)previous + 1) ++count;
    previous = p[k];
  }
  if ((long long)previous + 1 != (long long)n + 1) ++count;
  return count;
}

typedef struct sr_node {
  size_t parent;
  datamunge_algorithms_SignedReversal edge;
  int depth;
} sr_node;

typedef struct sr_search {
  size_t n;
  int* states; /* nodes_size rows of n */
  sr_node* nodes;
  size_t nodes_size, nodes_cap;
  size_t* table; /* hash slots holding node index + 1 */
  size_t table_cap;
} sr_search;

static uint64_t hash_state(const int* p, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t k = 0; k < n; ++k) {
    h ^= (uint32_t)p[k];
    h *= 1099511628211ULL;
  }
  return h ^ (h >> 29);
}

/* Returns the slot holding state p, or the empty slot where it belongs. */
static size_t find_slot(const sr_search* s, const int* p) {
  size_t mask = s->table_cap - 1, k = (size_t)hash_state(p, s->n) & mask;
  while (s->table[k] && memcmp(s->states + (s->table[k] - 1) * s->n, p, s->n * sizeof(int)) != 0) k = (k + 1) & mask;
  return k;
}

static datamunge_status rehash(sr_search* s) {
  const size_t cap = s->table_cap ? 2 * s->table_cap : 64;
  size_t* t = (size_t*)datamunge_alloc(cap * sizeof(size_t));
  if (!t) return nomem();
  memset(t, 0, cap * sizeof(size_t));
  datamunge_free(s->table);
  s->table = t;
  s->table_cap = cap;
  for (size_t i = 0; i < s->nodes_size; ++i) s->table[find_slot(s, s->states + i * s->n)] = i + 1;
  return DATAMUNGE_OK;
}

static datamunge_status add_node(sr_search* s, const int* p, size_t parent, int first, int last, int depth) {
  if (s->nodes_size == s->nodes_cap) {
    const size_t cap = s->nodes_cap ? 2 * s->nodes_cap : 64;
    sr_node* nodes = (sr_node*)datamunge_realloc(s->nodes, cap * sizeof *nodes);
    if (!nodes) return nomem();
    s->nodes = nodes;
    int* states = (int*)datamunge_realloc(s->states, cap * (s->n ? s->n : 1) * sizeof(int));
    if (!states) return nomem();
    s->states = states;
    s->nodes_cap = cap;
  }
  const size_t index = s->nodes_size++;
  if (s->n) memcpy(s->states + index * s->n, p, s->n * sizeof(int));
  s->nodes[index].parent = parent;
  s->nodes[index].edge.first = first;
  s->nodes[index].edge.last = last;
  s->nodes[index].depth = depth;
  if (2 * s->nodes_size > s->table_cap) return rehash(s);
  s->table[find_slot(s, p)] = index + 1;
  return DATAMUNGE_OK;
}

static bool is_identity(const int* p, size_t n) {
  for (size_t k = 0; k < n; ++k)
    if (p[k] != (int)k + 1) return false;
  return true;
}

datamunge_status datamunge_algorithms_signed_reversal_run(const int* start, size_t n,
                                                          datamunge_algorithms_SignedReversalOptions o, int capture,
                                                          datamunge_algorithms_SignedReversalRun* r) {
  if (o.max_genes && n > o.max_genes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reversal: genes");
  DATAMUNGE_TRY(validate(start, n));
  memset(r, 0, sizeof *r);
  r->genes = n;
  sr_search s;
  memset(&s, 0, sizeof s);
  s.n = n;
  datamunge_status st = DATAMUNGE_OK;
  int* cur = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  int* next = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  size_t layers_cap = 0;
  if (!cur || !next) {
    st = nomem();
    goto done;
  }
  if ((st = add_node(&s, start, 0, -1, -1, 0)) != DATAMUNGE_OK) goto done;
  r->states = 1;
  size_t target = 0;
  bool found = is_identity(start, n);
  const int ni = (int)n;
  for (size_t head = 0; head < s.nodes_size && !found; ++head) {
    if (n) memcpy(cur, s.states + head * n, n * sizeof(int));
    const int depth = s.nodes[head].depth;
    if (r->layers_size == 0 || r->layers[r->layers_size - 1].depth != depth) {
      if (r->layers_size == layers_cap) {
        const size_t cap = layers_cap ? 2 * layers_cap : 8;
        datamunge_algorithms_SignedReversalLayer* l =
            (datamunge_algorithms_SignedReversalLayer*)datamunge_realloc(r->layers, cap * sizeof *l);
        if (!l) {
          st = nomem();
          goto done;
        }
        r->layers = l;
        layers_cap = cap;
      }
      datamunge_algorithms_SignedReversalLayer* nl = &r->layers[r->layers_size++];
      nl->depth = depth;
      nl->expanded = nl->generated = nl->discovered = 0;
    }
    datamunge_algorithms_SignedReversalLayer* layer = &r->layers[r->layers_size - 1];
    ++layer->expanded;
    for (int i = 0; i < ni && !found; ++i)
      for (int j = i; j < ni; ++j) {
        if (r->generated == SIZE_MAX || (o.max_edges && r->generated >= o.max_edges)) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "reversal: edges");
          goto done;
        }
        ++r->generated;
        ++layer->generated;
        memcpy(next, cur, n * sizeof(int));
        apply(next, i, j);
        if (s.table[find_slot(&s, next)]) continue;
        if (o.max_states && s.nodes_size >= o.max_states) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "reversal: states");
          goto done;
        }
        const size_t index = s.nodes_size;
        if ((st = add_node(&s, next, head, i, j, depth + 1)) != DATAMUNGE_OK) goto done;
        ++r->states;
        ++layer->discovered;
        if (is_identity(next, n)) {
          target = index;
          found = true;
          break;
        }
      }
  }
  if (!found) {
    st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "reversal: connected valid graph exhausted");
    goto done;
  }
  size_t chain = 1;
  for (size_t k = target; k != 0; k = s.nodes[k].parent) ++chain;
  r->distance = s.nodes[target].depth;
  if (chain > 1) {
    r->reversals = (datamunge_algorithms_SignedReversal*)datamunge_alloc((chain - 1) * sizeof *r->reversals);
    if (!r->reversals) {
      st = nomem();
      goto done;
    }
  }
  if (capture) {
    r->path = (datamunge_algorithms_SignedReversalState*)datamunge_alloc(chain * sizeof *r->path);
    r->path_permutations = (int*)datamunge_alloc(chain * (n ? n : 1) * sizeof(int));
    if (!r->path || !r->path_permutations) {
      st = nomem();
      goto done;
    }
    r->path_size = chain;
  }
  r->reversals_size = chain - 1;
  {
    size_t pos = chain;
    for (size_t k = target;; k = s.nodes[k].parent) {
      --pos;
      if (k) r->reversals[pos - 1] = s.nodes[k].edge;
      if (capture) {
        const int* state = s.states + k * n;
        if (n) memcpy(r->path_permutations + pos * n, state, n * sizeof(int));
        r->path[pos].breakpoints = bp(state, n);
        r->path[pos].reversal = s.nodes[k].edge;
      }
      if (k == 0) break;
    }
  }
done:
  datamunge_free(cur);
  datamunge_free(next);
  datamunge_free(s.states);
  datamunge_free(s.nodes);
  datamunge_free(s.table);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SignedReversalRun_free(r);
  return st;
}

void datamunge_algorithms_SignedReversalRun_free(datamunge_algorithms_SignedReversalRun* run) {
  if (!run) return;
  datamunge_free(run->reversals);
  datamunge_free(run->path);
  datamunge_free(run->path_permutations);
  datamunge_free(run->layers);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_signed_breakpoints(const int* perm, size_t n, int* out) {
  DATAMUNGE_TRY(validate(perm, n));
  *out = bp(perm, n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_signed_apply_reversal(int* perm, size_t n, int first, int last) {
  DATAMUNGE_TRY(validate(perm, n));
  if (first < 0 || last < first || (size_t)last >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reversal: interval");
  apply(perm, first, last);
  return DATAMUNGE_OK;
}
