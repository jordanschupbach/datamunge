/** @file symbolic_cholesky.c
 *  @brief Symmetric structural elimination and fill capture (C port of symbolic_cholesky.cpp). */
#include <datamunge/algorithms/symbolic_cholesky.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

/* Sorted set of vertices (replaces std::set<int>). */
typedef struct IntSet {
  int* v;
  size_t n, cap;
} IntSet;

static size_t set_find(const IntSet* s, int x) {
  size_t lo = 0, hi = s->n;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (s->v[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static int set_contains(const IntSet* s, int x) {
  size_t p = set_find(s, x);
  return p < s->n && s->v[p] == x;
}

static int set_insert(IntSet* s, int x) { /* x known absent; returns 0 on allocation failure */
  size_t p = set_find(s, x);
  if (s->n == s->cap) {
    size_t cap = s->cap ? 2 * s->cap : 4;
    int* g = (int*)datamunge_realloc(s->v, cap * sizeof(int));
    if (!g) return 0;
    s->v = g;
    s->cap = cap;
  }
  memmove(s->v + p + 1, s->v + p, (s->n - p) * sizeof(int));
  s->v[p] = x;
  ++s->n;
  return 1;
}

datamunge_algorithms_SymbolicCholeskyOptions datamunge_algorithms_SymbolicCholeskyOptions_default(void) {
  datamunge_algorithms_SymbolicCholeskyOptions o = {1000000, 2000000, 20000000, 1000000};
  return o;
}

void datamunge_algorithms_SymbolicCholeskyRun_free(datamunge_algorithms_SymbolicCholeskyRun* run) {
  if (!run) return;
  datamunge_free(run->lower_offsets);
  datamunge_free(run->lower_values);
  datamunge_free(run->fill);
  datamunge_free(run->steps);
  datamunge_free(run->step_higher);
  memset(run, 0, sizeof *run);
}

/* Growable arrays. */
static int grow(void** p, size_t* cap, size_t need, size_t size) {
  size_t c;
  void* g;
  if (need <= *cap) return 1;
  c = *cap ? *cap : 16;
  while (c < need) c *= 2;
  g = datamunge_realloc(*p, c * size);
  if (!g) return 0;
  *p = g;
  *cap = c;
  return 1;
}

static datamunge_status execute(datamunge_algorithms_SymbolicCholeskyAdjacency in,
                                const datamunge_algorithms_SymbolicCholeskyOptions* options, int capture,
                                datamunge_algorithms_SymbolicCholeskyRun* out) {
  datamunge_algorithms_SymbolicCholeskyOptions o =
      options ? *options : datamunge_algorithms_SymbolicCholeskyOptions_default();
  datamunge_algorithms_SymbolicCholeskyRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t n = in.count, i, k, edges = 0, retained = 0, fill_cap = 0, step_cap = 0, higher_cap = 0, hpool = 0;
  IntSet* adj = NULL;
  int* higher = NULL;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (n > (size_t)INT_MAX || (o.max_vertices && n > o.max_vertices))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic Cholesky vertices");
  for (i = 0; i < n; ++i) {
    size_t j;
    for (j = 0; j < in.sizes[i]; ++j) {
      int v = in.rows[i][j];
      if (v < 0 || (size_t)v >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symbolic Cholesky neighbor");
    }
  }
  adj = (IntSet*)datamunge_calloc(n ? n : 1, sizeof(IntSet));
  higher = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!adj || !higher) goto oom;
#define EDGE()                                                                    \
  do {                                                                            \
    if (edges == SIZE_MAX || (o.max_edges && edges >= o.max_edges)) {            \
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic Cholesky edges");   \
      goto fail;                                                                  \
    }                                                                             \
    ++edges;                                                                      \
  } while (0)
  for (i = 0; i < n; ++i) {
    size_t j;
    for (j = 0; j < in.sizes[i]; ++j) {
      int v = in.rows[i][j];
      if (v != (int)i && !set_contains(&adj[i], v)) {
        EDGE();
        if (!set_insert(&adj[i], v) || !set_insert(&adj[v], (int)i)) goto oom;
      }
    }
  }
  r.input_edges = edges;
  for (k = 0; k < n; ++k) {
    size_t h = 0, a, b, fill_begin = r.fill_count, start;
    start = set_find(&adj[k], (int)k + 1);
    for (a = start; a < adj[k].n; ++a) higher[h++] = adj[k].v[a];
    r.factor_entries += h;
    for (a = 0; a < h; ++a)
      for (b = a + 1; b < h; ++b) {
        int u, v;
        if (r.pair_tests == SIZE_MAX || (o.max_pair_tests && r.pair_tests >= o.max_pair_tests)) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic Cholesky pair work");
          goto fail;
        }
        ++r.pair_tests;
        u = higher[a];
        v = higher[b];
        if (!set_contains(&adj[u], v)) {
          EDGE();
          if (!set_insert(&adj[u], v) || !set_insert(&adj[v], u)) goto oom;
          if (!grow((void**)&r.fill, &fill_cap, r.fill_count + 1, sizeof *r.fill)) goto oom;
          r.fill[r.fill_count].u = u;
          r.fill[r.fill_count].v = v;
          ++r.fill_count;
        }
      }
    if (capture) {
      size_t nf = r.fill_count - fill_begin, count;
      datamunge_algorithms_SymbolicCholeskyStep* s;
      if (nf > (SIZE_MAX - 1 - h) / 2) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic Cholesky history capacity");
        goto fail;
      }
      count = 1 + h + 2 * nf;
      if (retained > SIZE_MAX - count ||
          (o.max_history_values && (retained > o.max_history_values || count > o.max_history_values - retained))) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic Cholesky history");
        goto fail;
      }
      retained += count;
      if (!grow((void**)&r.steps, &step_cap, r.step_count + 1, sizeof *r.steps)) goto oom;
      if (h && !grow((void**)&r.step_higher, &higher_cap, hpool + h, sizeof(int))) goto oom;
      if (h) memcpy(r.step_higher + hpool, higher, h * sizeof(int));
      s = &r.steps[r.step_count++];
      s->column = (int)k;
      s->higher_begin = hpool;
      s->higher_count = h;
      s->fill_begin = fill_begin;
      s->fill_count = nf;
      s->cumulative_pairs = r.pair_tests;
      hpool += h;
    }
  }
#undef EDGE
  /* Row v of the factor holds every k < v adjacent at elimination time, which is the final
     adjacency below v (later fill only joins vertices above the eliminated column). */
  r.lower_offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  r.lower_values = (int*)datamunge_alloc((r.factor_entries ? r.factor_entries : 1) * sizeof(int));
  if (!r.lower_offsets || !r.lower_values) goto oom;
  r.vertex_count = n;
  r.lower_offsets[0] = 0;
  for (i = 0; i < n; ++i) {
    size_t below = set_find(&adj[i], (int)i);
    memcpy(r.lower_values + r.lower_offsets[i], adj[i].v, below * sizeof(int));
    r.lower_offsets[i + 1] = r.lower_offsets[i] + below;
  }
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "symbolic Cholesky: out of memory");
fail:
  datamunge_algorithms_SymbolicCholeskyRun_free(&r);
done:
  if (adj)
    for (i = 0; i < n; ++i) datamunge_free(adj[i].v);
  datamunge_free(adj);
  datamunge_free(higher);
  if (st == DATAMUNGE_OK) *out = r;
  return st;
}

datamunge_status datamunge_algorithms_symbolic_cholesky_run(datamunge_algorithms_SymbolicCholeskyAdjacency adjacency,
                                                            const datamunge_algorithms_SymbolicCholeskyOptions* options,
                                                            datamunge_algorithms_SymbolicCholeskyRun* out) {
  return execute(adjacency, options, 0, out);
}

datamunge_status datamunge_algorithms_symbolic_cholesky_trace(datamunge_algorithms_SymbolicCholeskyAdjacency adjacency,
                                                              const datamunge_algorithms_SymbolicCholeskyOptions* options,
                                                              datamunge_algorithms_SymbolicCholeskyRun* out) {
  return execute(adjacency, options, 1, out);
}

datamunge_status datamunge_algorithms_symbolic_cholesky_grid(size_t side, size_t** offsets, int** values) {
  size_t n, row, col, pass, *off, *cur;
  int* val = NULL;
  *offsets = NULL;
  *values = NULL;
  if (side > 1000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "symbolic grid side");
  n = side * side;
  off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  cur = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  if (!off || !cur) goto oom;
  /* pass 0 counts degrees, pass 1 places neighbours in the reference push order */
  for (pass = 0; pass < 2; ++pass) {
    if (pass == 1) {
      size_t i;
      for (i = 0; i < n; ++i) off[i + 1] += off[i];
      memcpy(cur, off, (n + 1) * sizeof(size_t));
      val = (int*)datamunge_alloc((off[n] ? off[n] : 1) * sizeof(int));
      if (!val) goto oom;
    }
#define PUSH(a, b)                       \
  do {                                   \
    if (pass == 0) ++off[(a) + 1];       \
    else val[cur[a]++] = (int)(b);       \
  } while (0)
    for (row = 0; row < side; ++row)
      for (col = 0; col < side; ++col) {
        size_t u = row * side + col;
        if (col + 1 < side) {
          PUSH(u, u + 1);
          PUSH(u + 1, u);
        }
        if (row + 1 < side) {
          size_t v = u + side;
          PUSH(u, v);
          PUSH(v, u);
        }
      }
#undef PUSH
  }
  datamunge_free(cur);
  *offsets = off;
  *values = val;
  return DATAMUNGE_OK;
oom:
  datamunge_free(off);
  datamunge_free(cur);
  datamunge_free(val);
  return datamunge_error(DATAMUNGE_NO_MEMORY, "symbolic grid: out of memory");
}
