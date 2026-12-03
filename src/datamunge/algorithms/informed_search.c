/** @file informed_search.c
 *  @brief Shared reopening A* for one goal or a goal set (informed_search.h). */
#include <datamunge/algorithms/informed_search.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

typedef struct entry {
  double priority;
  size_t u;
  double label;
} entry;

/* std::greater<std::tuple<double, size_t, double>> */
static int entry_greater(const entry* a, const entry* b) {
  if (b->priority < a->priority) return 1;
  if (a->priority < b->priority) return 0;
  if (b->u < a->u) return 1;
  if (a->u < b->u) return 0;
  return b->label < a->label;
}

typedef struct heap {
  entry* data;
  size_t size, cap;
} heap;

static int heap_push(heap* h, entry e) {
  size_t i;
  if (h->size == h->cap) {
    size_t cap = h->cap ? 2 * h->cap : 16;
    entry* d = (entry*)datamunge_realloc(h->data, cap * sizeof(entry));
    if (!d) return 0;
    h->data = d;
    h->cap = cap;
  }
  i = h->size++;
  while (i > 0) {
    size_t p = (i - 1) / 2;
    if (!entry_greater(&h->data[p], &e)) break;
    h->data[i] = h->data[p];
    i = p;
  }
  h->data[i] = e;
  return 1;
}

static entry heap_pop(heap* h) {
  entry top = h->data[0], last = h->data[--h->size];
  size_t i = 0, n = h->size;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= n) break;
    if (c + 1 < n && entry_greater(&h->data[c], &h->data[c + 1])) ++c;
    if (!entry_greater(&last, &h->data[c])) break;
    h->data[i] = h->data[c];
    i = c;
  }
  if (n) h->data[i] = last;
  return top;
}

typedef struct expansions {
  datamunge_algorithms_InformedSearchExpansion* data;
  size_t size, cap;
} expansions;

static int record(expansions* x, size_t u, double g, double priority, size_t queued) {
  if (x->size == x->cap) {
    size_t cap = x->cap ? 2 * x->cap : 16;
    datamunge_algorithms_InformedSearchExpansion* d =
        (datamunge_algorithms_InformedSearchExpansion*)datamunge_realloc(x->data, cap * sizeof(*d));
    if (!d) return 0;
    x->data = d;
    x->cap = cap;
  }
  x->data[x->size].vertex = u;
  x->data[x->size].path_cost = g;
  x->data[x->size].priority = priority;
  x->data[x->size].queued = queued;
  ++x->size;
  return 1;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "informed search: out of memory"); }

static datamunge_status search(size_t n, const datamunge_algorithms_InformedSearchEdge* edges, size_t edge_count,
                               size_t start, const char* goal, const double* h, size_t h_size, expansions* trace,
                               datamunge_algorithms_InformedSearchResult* result) {
  size_t *off = NULL, *fill = NULL, *parent = NULL, i, e;
  size_t* adj_v = NULL;
  double *adj_w = NULL, *g = NULL;
  heap q = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  if (start >= n || h_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "informed search: invalid input dimensions or start");
  for (i = 0; i < n; ++i)
    if (!isfinite(h[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "informed search: nonfinite heuristic");
  for (e = 0; e < edge_count; ++e)
    if (edges[e].u >= n || edges[e].v >= n || !isfinite(edges[e].weight) || edges[e].weight < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "informed search: invalid edge");
  off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
  parent = (size_t*)datamunge_alloc(n * sizeof(size_t));
  g = (double*)datamunge_alloc(n * sizeof(double));
  adj_v = (size_t*)datamunge_alloc(edge_count * sizeof(size_t) + 1);
  adj_w = (double*)datamunge_alloc(edge_count * sizeof(double) + 1);
  if (!off || !fill || !parent || !g || !adj_v || !adj_w) {
    st = nomem();
    goto done;
  }
  for (e = 0; e < edge_count; ++e) ++off[edges[e].u + 1];
  for (i = 0; i < n; ++i) off[i + 1] += off[i];
  memcpy(fill, off, n * sizeof(size_t));
  for (e = 0; e < edge_count; ++e) {
    const size_t k = fill[edges[e].u]++;
    adj_v[k] = edges[e].v;
    adj_w[k] = edges[e].weight;
  }
  for (i = 0; i < n; ++i) {
    g[i] = INFINITY;
    parent[i] = n;
  }
  g[start] = 0;
  {
    entry s0;
    s0.priority = h[start];
    s0.u = start;
    s0.label = 0;
    if (!heap_push(&q, s0)) {
      st = nomem();
      goto done;
    }
  }
  while (q.size) {
    const entry t = heap_pop(&q);
    const size_t u = t.u;
    size_t k;
    if (t.label != g[u]) continue;
    ++result->expanded;
    if (trace && !record(trace, u, g[u], t.priority, q.size)) {
      st = nomem();
      goto done;
    }
    if (goal[u]) {
      size_t len = 0, v;
      result->found = 1;
      result->cost = g[u];
      for (v = u; v < n; v = parent[v]) ++len;
      result->path = (size_t*)datamunge_alloc(len * sizeof(size_t));
      if (!result->path) {
        st = nomem();
        goto done;
      }
      result->path_size = len;
      for (v = u; v < n; v = parent[v]) result->path[--len] = v;
      goto done;
    }
    for (k = off[u]; k < off[u + 1]; ++k) {
      const size_t v = adj_v[k];
      const double candidate = g[u] + adj_w[k];
      double key;
      if (!isfinite(candidate)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "informed search: path cost overflow");
        goto done;
      }
      if (candidate >= g[v]) continue;
      key = candidate + h[v];
      if (!isfinite(key)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "informed search: priority overflow");
        goto done;
      }
      g[v] = candidate;
      parent[v] = u;
      {
        entry x;
        x.priority = key;
        x.u = v;
        x.label = candidate;
        if (!heap_push(&q, x)) {
          st = nomem();
          goto done;
        }
      }
    }
  }
done:
  datamunge_free(off);
  datamunge_free(fill);
  datamunge_free(parent);
  datamunge_free(g);
  datamunge_free(adj_v);
  datamunge_free(adj_w);
  datamunge_free(q.data);
  return st;
}

static datamunge_status goal_mask(size_t n, const size_t* goals, size_t goal_count, char** out) {
  char* mask;
  size_t i;
  if (goal_count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "informed search: no goals");
  mask = (char*)datamunge_calloc(n + 1, 1);
  if (!mask) return nomem();
  for (i = 0; i < goal_count; ++i) {
    if (goals[i] >= n) {
      datamunge_free(mask);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "informed search: invalid goal");
    }
    mask[goals[i]] = 1;
  }
  *out = mask;
  return DATAMUNGE_OK;
}

static datamunge_status run(size_t n, const datamunge_algorithms_InformedSearchEdge* edges, size_t edge_count,
                            size_t start, const size_t* goals, size_t goal_count, const double* h, size_t h_size,
                            expansions* trace, datamunge_algorithms_InformedSearchResult* out) {
  char* mask = NULL;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = goal_mask(n, goals, goal_count, &mask);
  if (st != DATAMUNGE_OK) return st;
  st = search(n, edges, edge_count, start, mask, h, h_size, trace, out);
  datamunge_free(mask);
  if (st != DATAMUNGE_OK) datamunge_algorithms_InformedSearchResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_a_star_search(size_t n, const datamunge_algorithms_InformedSearchEdge* edges,
                                                    size_t edge_count, size_t start, size_t goal,
                                                    const double* heuristic, size_t heuristic_size,
                                                    datamunge_algorithms_InformedSearchResult* out) {
  return run(n, edges, edge_count, start, &goal, 1, heuristic, heuristic_size, NULL, out);
}

datamunge_status datamunge_algorithms_b_star_search(size_t n, const datamunge_algorithms_InformedSearchEdge* edges,
                                                    size_t edge_count, size_t start, const size_t* goals,
                                                    size_t goal_count, const double* bound, size_t bound_size,
                                                    datamunge_algorithms_InformedSearchResult* out) {
  return run(n, edges, edge_count, start, goals, goal_count, bound, bound_size, NULL, out);
}

datamunge_status datamunge_algorithms_b_star_search_trace(size_t n,
                                                          const datamunge_algorithms_InformedSearchEdge* edges,
                                                          size_t edge_count, size_t start, const size_t* goals,
                                                          size_t goal_count, const double* bound, size_t bound_size,
                                                          datamunge_algorithms_InformedSearchTrace* out) {
  expansions x = {NULL, 0, 0};
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = run(n, edges, edge_count, start, goals, goal_count, bound, bound_size, &x, &out->result);
  if (st != DATAMUNGE_OK) {
    datamunge_free(x.data);
    return st;
  }
  out->expansions = x.data;
  out->expansion_count = x.size;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_InformedSearchResult_free(datamunge_algorithms_InformedSearchResult* result) {
  if (!result) return;
  datamunge_free(result->path);
  memset(result, 0, sizeof(*result));
}

void datamunge_algorithms_InformedSearchTrace_free(datamunge_algorithms_InformedSearchTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_InformedSearchResult_free(&trace->result);
  datamunge_free(trace->expansions);
  memset(trace, 0, sizeof(*trace));
}
