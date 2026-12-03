/** @file dijkstra.c
 *  @brief Shared checked lazy-heap traversal and bounded actual-event capture.
 */
#include <datamunge/algorithms/dijkstra.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge dj_edge;
typedef datamunge_algorithms_DijkstraTrace dj_trace;
typedef datamunge_algorithms_DijkstraPop dj_pop;
typedef datamunge_algorithms_DijkstraRelaxation dj_relax;

#define DJ_NONE DATAMUNGE_ALGORITHMS_NO_PREDECESSOR
#define DJ_VECTOR_MAX "cannot create std::vector larger than max_size()"
#define DJ_OOM "dijkstra: out of memory"

void datamunge_algorithms_ShortestPathResult_free(datamunge_algorithms_ShortestPathResult* r) {
  if (!r) return;
  datamunge_free(r->distance);
  datamunge_free(r->predecessor);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_DijkstraTrace_free(dj_trace* t) {
  if (!t) return;
  datamunge_algorithms_ShortestPathResult_free(&t->result);
  datamunge_free(t->predecessor_edge);
  datamunge_free(t->settled_order);
  datamunge_free(t->pops);
  datamunge_free(t->relaxations);
  memset(t, 0, sizeof *t);
}

static datamunge_status dj_validate(size_t n, const dj_edge* edges, size_t m, size_t source) {
  if (source >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra: source vertex out of range");
  for (size_t i = 0; i < m; ++i) {
    if (edges[i].u >= n || edges[i].v >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra: edge endpoint out of range");
    if (!isfinite(edges[i].weight) || edges[i].weight < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra: finite nonnegative weights required");
  }
  return DATAMUNGE_OK;
}

static datamunge_status dj_tick(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dijkstra: counter overflow");
  ++*count;
  return DATAMUNGE_OK;
}

/* ---- min-heap of (key, vertex), ordered lexicographically ---- */
typedef struct dj_entry {
  double key;
  size_t vertex;
} dj_entry;

typedef struct dj_heap {
  dj_entry* data;
  size_t size, cap;
} dj_heap;

static int dj_less(dj_entry a, dj_entry b) { return a.key < b.key || (!(b.key < a.key) && a.vertex < b.vertex); }

static datamunge_status dj_heap_push(dj_heap* h, double key, size_t vertex) {
  if (h->size == h->cap) {
    const size_t next = h->cap ? h->cap * 2 : 16;
    dj_entry* p = (dj_entry*)datamunge_realloc(h->data, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
    h->data = p;
    h->cap = next;
  }
  dj_entry e = {key, vertex};
  size_t i = h->size++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    if (!dj_less(e, h->data[parent])) break;
    h->data[i] = h->data[parent];
    i = parent;
  }
  h->data[i] = e;
  return DATAMUNGE_OK;
}

static dj_entry dj_heap_pop(dj_heap* h) {
  const dj_entry top = h->data[0];
  const dj_entry last = h->data[--h->size];
  size_t i = 0;
  for (;;) {
    size_t child = 2 * i + 1;
    if (child >= h->size) break;
    if (child + 1 < h->size && dj_less(h->data[child + 1], h->data[child])) ++child;
    if (!dj_less(h->data[child], last)) break;
    h->data[i] = h->data[child];
    i = child;
  }
  if (h->size) h->data[i] = last;
  return top;
}

/* ---- growable history arrays ---- */
static datamunge_status dj_grow(void** data, size_t size, size_t* cap, size_t elem) {
  if (size < *cap) return DATAMUNGE_OK;
  const size_t next = *cap ? *cap * 2 : 16;
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

typedef struct dj_sink {
  dj_trace* t;
  size_t settled_cap, pop_cap, relax_cap;
} dj_sink;

typedef struct dj_work {
  size_t* offset;
  size_t* order;
  dj_heap heap;
} dj_work;

static datamunge_status dj_event(dj_sink* trace, size_t* used, size_t cap) {
  if (!trace) return DATAMUNGE_OK;
  if (cap && *used >= cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dijkstra: actual-event cap exceeded");
  return dj_tick(used);
}

static datamunge_status dj_run(size_t n, const dj_edge* edges, size_t m, size_t source, dj_sink* trace, size_t cap,
                               dj_work* w, datamunge_algorithms_ShortestPathResult* r) {
  if (n > (size_t)PTRDIFF_MAX / 24) return datamunge_error(DATAMUNGE_LENGTH_ERROR, DJ_VECTOR_MAX);
  /* adjacency in input order (CSR) */
  w->offset = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  w->order = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  if (!w->offset || !w->order) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
  for (size_t e = 0; e < m; ++e) ++w->offset[edges[e].u + 1];
  for (size_t u = 0; u < n; ++u) w->offset[u + 1] += w->offset[u];
  {
    size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!fill) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
    memcpy(fill, w->offset, n * sizeof(size_t));
    for (size_t e = 0; e < m; ++e) w->order[fill[edges[e].u]++] = e;
    datamunge_free(fill);
  }
  r->n = n;
  r->distance = (double*)datamunge_alloc(n * sizeof(double));
  r->predecessor = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!r->distance || !r->predecessor) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
  for (size_t i = 0; i < n; ++i) {
    r->distance[i] = INFINITY;
    r->predecessor[i] = DJ_NONE;
  }
  r->distance[source] = 0;
  datamunge_algorithms_DijkstraWork work;
  memset(&work, 0, sizeof work);
  work.input_edges = m;
  work.heap_pushes = 1;
  work.max_heap_size = 1;
  DATAMUNGE_TRY(dj_heap_push(&w->heap, 0, source));
  size_t events = 0;
  dj_trace* t = trace ? trace->t : NULL;
  if (t) {
    t->source = source;
    t->predecessor_edge = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!t->predecessor_edge) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
    for (size_t i = 0; i < n; ++i) t->predecessor_edge[i] = DJ_NONE;
  }
  while (w->heap.size) {
    DATAMUNGE_TRY(dj_event(trace, &events, cap));
    const size_t before = w->heap.size;
    const dj_entry top = dj_heap_pop(&w->heap);
    const double d = top.key;
    const size_t u = top.vertex;
    DATAMUNGE_TRY(dj_tick(&work.heap_pops));
    const bool stale = d > r->distance[u];
    dj_pop pop = {u, d, r->distance[u], stale, before, 0, t ? t->relaxation_count : 0, 0};
    if (stale) {
      DATAMUNGE_TRY(dj_tick(&work.stale_pops));
    } else {
      DATAMUNGE_TRY(dj_tick(&work.settled_vertices));
      if (t) {
        void* data = t->settled_order;
        DATAMUNGE_TRY(dj_grow(&data, t->settled_count, &trace->settled_cap, sizeof(size_t)));
        t->settled_order = (size_t*)data;
        t->settled_order[t->settled_count++] = u;
      }
      for (size_t k = w->offset[u]; k < w->offset[u + 1]; ++k) {
        const size_t e = w->order[k];
        DATAMUNGE_TRY(dj_event(trace, &events, cap));
        DATAMUNGE_TRY(dj_tick(&work.edges_examined));
        const size_t from = edges[e].u, v = edges[e].v;
        const double wt = edges[e].weight;
        const double previous = r->distance[v], candidate = d + wt;
        if (!isfinite(candidate)) return datamunge_error(DATAMUNGE_OVERFLOW, "dijkstra: examined route sum overflow");
        const size_t parent = r->predecessor[v];
        const bool improved = candidate < previous;
        if (improved) {
          r->distance[v] = candidate;
          r->predecessor[v] = u;
          DATAMUNGE_TRY(dj_heap_push(&w->heap, candidate, v));
          DATAMUNGE_TRY(dj_tick(&work.successful_relaxations));
          DATAMUNGE_TRY(dj_tick(&work.heap_pushes));
          if (work.max_heap_size < w->heap.size) work.max_heap_size = w->heap.size;
          if (t) t->predecessor_edge[v] = e;
        }
        if (t) {
          void* data = t->relaxations;
          DATAMUNGE_TRY(dj_grow(&data, t->relaxation_count, &trace->relax_cap, sizeof(dj_relax)));
          t->relaxations = (dj_relax*)data;
          dj_relax rx = {e, from, v, wt, d, previous, candidate, parent, improved, w->heap.size};
          t->relaxations[t->relaxation_count++] = rx;
        }
      }
    }
    if (t) {
      pop.heap_after = w->heap.size;
      pop.relaxation_count = t->relaxation_count - pop.relaxation_begin;
      void* data = t->pops;
      DATAMUNGE_TRY(dj_grow(&data, t->pop_count, &trace->pop_cap, sizeof(dj_pop)));
      t->pops = (dj_pop*)data;
      t->pops[t->pop_count++] = pop;
    }
  }
  if (t) t->work = work;
  return DATAMUNGE_OK;
}

static void dj_work_free(dj_work* w) {
  datamunge_free(w->offset);
  datamunge_free(w->order);
  datamunge_free(w->heap.data);
}

datamunge_status datamunge_algorithms_dijkstra(size_t n, const dj_edge* edges, size_t edge_count, size_t source,
                                               datamunge_algorithms_ShortestPathResult* out) {
  DATAMUNGE_TRY(dj_validate(n, edges, edge_count, source));
  dj_work w;
  memset(&w, 0, sizeof w);
  datamunge_algorithms_ShortestPathResult r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = dj_run(n, edges, edge_count, source, NULL, 0, &w, &r);
  dj_work_free(&w);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ShortestPathResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dijkstra_trace(size_t n, const dj_edge* edges, size_t edge_count, size_t source,
                                                     size_t max_events, dj_trace* out) {
  DATAMUNGE_TRY(dj_validate(n, edges, edge_count, source));
  dj_work w;
  memset(&w, 0, sizeof w);
  dj_trace t;
  memset(&t, 0, sizeof t);
  dj_sink sink = {&t, 0, 0, 0};
  const datamunge_status st = dj_run(n, edges, edge_count, source, &sink, max_events, &w, &t.result);
  dj_work_free(&w);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_DijkstraTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dijkstra_reconstruct_path(const double* distance, size_t n,
                                                                const size_t* predecessor, size_t predecessor_size,
                                                                size_t target, size_t** path, size_t* path_size) {
  *path = NULL;
  *path_size = 0;
  if (target >= n || distance[target] == INFINITY) return DATAMUNGE_OK;
  if (predecessor_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra path: mismatched vector sizes");
  size_t* p = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
  size_t count = 0;
  for (size_t v = target; v != DJ_NONE; v = predecessor[v]) {
    if (v >= n || count >= n) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra path: invalid parent or cycle");
    }
    if (!isfinite(distance[v]) || distance[v] < 0) {
      datamunge_free(p);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dijkstra path: invalid visited distance");
    }
    p[count++] = v;
  }
  for (size_t i = 0, j = count - 1; i < j; ++i, --j) {
    const size_t tmp = p[i];
    p[i] = p[j];
    p[j] = tmp;
  }
  *path = p;
  *path_size = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dijkstra_parallel_workload(size_t count, size_t max_edges, dj_edge** out) {
  /* 24 is sizeof(std::tuple<size_t, size_t, double>) in the C++ API's vector::max_size(). */
  if ((uint64_t)count > 9007199254740992ULL || (max_edges && count > max_edges) || count > (size_t)PTRDIFF_MAX / 24)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dijkstra workload: complete edge/capacity limit");
  *out = NULL;
  if (!count) return DATAMUNGE_OK;
  dj_edge* e = (dj_edge*)datamunge_alloc(count * sizeof *e);
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, DJ_OOM);
  for (size_t i = 0; i < count; ++i) {
    e[i].u = 0;
    e[i].v = 1;
    e[i].weight = (double)(count - i);
  }
  *out = e;
  return DATAMUNGE_OK;
}
