/** @file johnson.c
 *  @brief Shared checked Johnson kernel with actual scalar event recording.
 */
#include <datamunge/algorithms/johnson.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge jn_edge;
typedef datamunge_algorithms_JohnsonEvent jn_event;
typedef datamunge_algorithms_JohnsonOptions jn_options;
typedef datamunge_algorithms_JohnsonAnalysis jn_analysis;

#define JN_OOM "johnson: out of memory"

void datamunge_algorithms_JohnsonAnalysis_free(jn_analysis* a) {
  if (!a) return;
  datamunge_free(a->result.distance);
  datamunge_free(a->potentials);
  datamunge_free(a->reduced_weights);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_JohnsonTrace_free(datamunge_algorithms_JohnsonTrace* t) {
  if (!t) return;
  datamunge_algorithms_JohnsonAnalysis_free(&t->analysis);
  datamunge_free(t->edges);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

static datamunge_status jn_increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Johnson counter overflow");
  ++*n;
  return DATAMUNGE_OK;
}

#define JN_FINITE(dst, expr)                                                                          \
  do {                                                                                                \
    const long double jn_v_ = (expr);                                                                 \
    if (!isfinite(jn_v_)) return datamunge_error(DATAMUNGE_OVERFLOW, "Johnson arithmetic overflow"); \
    (dst) = jn_v_;                                                                                    \
  } while (0)

static datamunge_status jn_validate(size_t n, const jn_edge* edges, size_t m, jn_options o, size_t* cells) {
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Johnson invalid edge");
  if (m > SIZE_MAX - n || (n && n > SIZE_MAX / n)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Johnson shape overflow");
  *cells = n * n;
  if ((o.max_input_records && n + m > o.max_input_records) || (o.max_distance_cells && *cells > o.max_distance_cells))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Johnson complete admission");
  return DATAMUNGE_OK;
}

/* ---- min-heap of (long double key, vertex), lexicographic ---- */
typedef struct jn_entry {
  long double key;
  size_t vertex;
} jn_entry;

typedef struct jn_heap {
  jn_entry* data;
  size_t size, cap;
} jn_heap;

static int jn_less(const jn_entry* a, const jn_entry* b) {
  return a->key < b->key || (!(b->key < a->key) && a->vertex < b->vertex);
}

static datamunge_status jn_push(jn_heap* h, long double key, size_t vertex) {
  if (h->size == h->cap) {
    const size_t next = h->cap ? h->cap * 2 : 16;
    jn_entry* p = (jn_entry*)datamunge_realloc(h->data, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
    h->data = p;
    h->cap = next;
  }
  jn_entry e;
  e.key = key;
  e.vertex = vertex;
  size_t i = h->size++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    if (!jn_less(&e, &h->data[parent])) break;
    h->data[i] = h->data[parent];
    i = parent;
  }
  h->data[i] = e;
  return DATAMUNGE_OK;
}

static jn_entry jn_pop(jn_heap* h) {
  const jn_entry top = h->data[0];
  const jn_entry last = h->data[--h->size];
  size_t i = 0;
  for (;;) {
    size_t child = 2 * i + 1;
    if (child >= h->size) break;
    if (child + 1 < h->size && jn_less(&h->data[child + 1], &h->data[child])) ++child;
    if (!jn_less(&h->data[child], &last)) break;
    h->data[i] = h->data[child];
    i = child;
  }
  if (h->size) h->data[i] = last;
  return top;
}

typedef struct jn_ctx {
  datamunge_algorithms_JohnsonTrace* t;
  bool trace;
  size_t max_events, event_cap;
  size_t* offset;
  size_t* order;
  long double* d;
  jn_heap heap;
} jn_ctx;

static datamunge_status jn_admit(jn_ctx* c) {
  if (c->trace && ((c->max_events && c->t->event_count >= c->max_events) ||
                   c->t->event_count == (size_t)PTRDIFF_MAX / sizeof(jn_event)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Johnson actual event ceiling");
  return DATAMUNGE_OK;
}

static datamunge_status jn_record(jn_ctx* c, datamunge_algorithms_JohnsonAction action, size_t pass, size_t source,
                                  size_t edge, size_t u, size_t v, long double before, long double candidate,
                                  long double after, bool stale) {
  if (!c->trace) return DATAMUNGE_OK;
  datamunge_algorithms_JohnsonTrace* t = c->t;
  if (t->event_count == c->event_cap) {
    const size_t next = c->event_cap ? c->event_cap * 2 : 64;
    jn_event* p = (jn_event*)datamunge_realloc(t->events, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
    t->events = p;
    c->event_cap = next;
  }
  jn_event* e = &t->events[t->event_count++];
  memset(e, 0, sizeof *e);
  e->action = action;
  e->pass = pass;
  e->source = source;
  e->edge = edge;
  e->u = u;
  e->v = v;
  e->before = before;
  e->candidate = candidate;
  e->after = after;
  e->stale = stale;
  return DATAMUNGE_OK;
}

static datamunge_status jn_execute(size_t n, const jn_edge* edges, size_t m, jn_options o, jn_ctx* c) {
  size_t cells = 0;
  DATAMUNGE_TRY(jn_validate(n, edges, m, o, &cells));
  datamunge_algorithms_JohnsonTrace* t = c->t;
  t->vertex_count = n;
  if (c->trace && m) {
    t->edges = (jn_edge*)datamunge_alloc(m * sizeof(jn_edge));
    if (!t->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
    memcpy(t->edges, edges, m * sizeof(jn_edge));
    t->edge_count = m;
  }
  jn_analysis* a = &t->analysis;
  datamunge_algorithms_JohnsonWork* w = &a->work;
  w->matrix_cells = cells;
  const long double infinity = (long double)INFINITY;
  if (cells > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
  a->result.n = n;
  if (n) {
    a->result.distance = (double*)datamunge_alloc(cells * sizeof(double));
    a->potentials = (long double*)datamunge_alloc(n * sizeof(long double));
    if (!a->result.distance || !a->potentials) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
    for (size_t i = 0; i < cells; ++i) a->result.distance[i] = INFINITY;
    for (size_t i = 0; i < n; ++i) a->potentials[i] = 0;
  }
  for (size_t pass = 0; pass < n; ++pass) {
    bool changed = false;
    for (size_t i = 0; i < m; ++i) {
      DATAMUNGE_TRY(jn_admit(c));
      const size_t u = edges[i].u, v = edges[i].v;
      const double cost = edges[i].weight;
      const long double before = a->potentials[v];
      long double candidate = 0;
      JN_FINITE(candidate, a->potentials[u] + cost);
      DATAMUNGE_TRY(jn_increment(&w->potential_checks));
      if (candidate < before) {
        a->potentials[v] = candidate;
        changed = true;
        DATAMUNGE_TRY(jn_increment(&w->potential_updates));
      }
      DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_POTENTIAL, pass, 0, i, u, v, before, candidate,
                              a->potentials[v], false));
    }
    DATAMUNGE_TRY(jn_increment(&w->potential_passes));
    if (!changed) break;
    if (pass + 1 == n) {
      a->result.has_negative_cycle = true;
      return DATAMUNGE_OK;
    }
  }
  /* adjacency lists in input order (CSR) */
  c->offset = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  c->order = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  if (!c->offset || !c->order) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
  if (m) {
    a->reduced_weights = (long double*)datamunge_alloc(m * sizeof(long double));
    if (!a->reduced_weights) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
  }
  for (size_t i = 0; i < m; ++i) {
    DATAMUNGE_TRY(jn_admit(c));
    const size_t u = edges[i].u, v = edges[i].v;
    const double cost = edges[i].weight;
    long double partial = 0, reduced = 0;
    JN_FINITE(partial, (long double)cost + a->potentials[u]);
    JN_FINITE(reduced, partial - a->potentials[v]);
    if (reduced < 0) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Johnson negative rounded reduced weight");
    a->reduced_weights[a->reduced_count++] = reduced;
    ++c->offset[u + 1];
    DATAMUNGE_TRY(jn_increment(&w->reweighted_edges));
    DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_REWEIGHT, 0, 0, i, u, v, cost, reduced, reduced, false));
  }
  for (size_t u = 0; u < n; ++u) c->offset[u + 1] += c->offset[u];
  if (n) {
    size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!fill) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
    memcpy(fill, c->offset, n * sizeof(size_t));
    for (size_t i = 0; i < m; ++i) c->order[fill[edges[i].u]++] = i;
    datamunge_free(fill);
    c->d = (long double*)datamunge_alloc(n * sizeof(long double));
    if (!c->d) return datamunge_error(DATAMUNGE_NO_MEMORY, JN_OOM);
  }
  for (size_t s = 0; s < n; ++s) {
    long double* d = c->d;
    for (size_t v = 0; v < n; ++v) d[v] = infinity;
    c->heap.size = 0;
    DATAMUNGE_TRY(jn_admit(c));
    d[s] = 0;
    DATAMUNGE_TRY(jn_push(&c->heap, 0, s));
    DATAMUNGE_TRY(jn_increment(&w->heap_pushes));
    DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_SEED, 0, s, 0, s, s, infinity, 0, 0, false));
    while (c->heap.size) {
      DATAMUNGE_TRY(jn_admit(c));
      const jn_entry top = jn_pop(&c->heap);
      const long double key = top.key;
      const size_t u = top.vertex;
      const bool stale = key != d[u];
      DATAMUNGE_TRY(jn_increment(&w->heap_pops));
      if (stale) DATAMUNGE_TRY(jn_increment(&w->stale_pops));
      DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_POP, 0, s, 0, u, u, d[u], key, d[u], stale));
      if (stale) continue;
      for (size_t k = c->offset[u]; k < c->offset[u + 1]; ++k) {
        const size_t i = c->order[k];
        DATAMUNGE_TRY(jn_admit(c));
        const size_t v = edges[i].v;
        const long double before = d[v];
        long double candidate = 0;
        JN_FINITE(candidate, key + a->reduced_weights[i]);
        DATAMUNGE_TRY(jn_increment(&w->dijkstra_checks));
        if (candidate < before) {
          d[v] = candidate;
          DATAMUNGE_TRY(jn_push(&c->heap, candidate, v));
          DATAMUNGE_TRY(jn_increment(&w->dijkstra_updates));
          DATAMUNGE_TRY(jn_increment(&w->heap_pushes));
        }
        DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_RELAX, 0, s, i, u, v, before, candidate, d[v], false));
      }
    }
    for (size_t v = 0; v < n; ++v)
      if (isfinite(d[v])) {
        DATAMUNGE_TRY(jn_admit(c));
        long double shift = 0, restored = 0;
        JN_FINITE(shift, -a->potentials[s] + a->potentials[v]);
        JN_FINITE(restored, d[v] + shift);
        if (fabsl(restored) > DBL_MAX)
          return datamunge_error(DATAMUNGE_OVERFLOW, "Johnson finite distance exceeds double");
        a->result.distance[s * n + v] = (double)restored;
        DATAMUNGE_TRY(jn_increment(&w->restored_cells));
        DATAMUNGE_TRY(jn_record(c, DATAMUNGE_ALGORITHMS_JOHNSON_RESTORE, 0, s, 0, s, v, d[v], restored, restored, false));
      }
  }
  return DATAMUNGE_OK;
}

static datamunge_status jn_run(size_t n, const jn_edge* edges, size_t m, jn_options o, bool trace,
                               datamunge_algorithms_JohnsonTrace* t) {
  memset(t, 0, sizeof *t);
  jn_ctx c;
  memset(&c, 0, sizeof c);
  c.t = t;
  c.trace = trace;
  c.max_events = o.max_events;
  const datamunge_status st = jn_execute(n, edges, m, o, &c);
  datamunge_free(c.offset);
  datamunge_free(c.order);
  datamunge_free(c.d);
  datamunge_free(c.heap.data);
  if (st != DATAMUNGE_OK) datamunge_algorithms_JohnsonTrace_free(t);
  return st;
}

datamunge_status datamunge_algorithms_johnson_analyze(size_t n, const jn_edge* edges, size_t edge_count,
                                                      jn_options options, jn_analysis* out) {
  datamunge_algorithms_JohnsonTrace t;
  DATAMUNGE_TRY(jn_run(n, edges, edge_count, options, false, &t));
  *out = t.analysis;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_johnson_trace(size_t n, const jn_edge* edges, size_t edge_count,
                                                    jn_options options, datamunge_algorithms_JohnsonTrace* out) {
  datamunge_algorithms_JohnsonTrace t;
  DATAMUNGE_TRY(jn_run(n, edges, edge_count, options, true, &t));
  *out = t;
  return DATAMUNGE_OK;
}
