/** @file prim.c
 *  @brief Single checked lazy-heap producer with optional actual frontier capture.
 */
#include <datamunge/algorithms/prim.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge pr_edge;
typedef datamunge_algorithms_PrimRun pr_run;
typedef datamunge_algorithms_PrimEvent pr_event;
typedef datamunge_algorithms_PrimOptions pr_options;

#define PR_OOM "prim: out of memory"
#define PR_VECTOR_MAX "cannot create std::vector larger than max_size()"

void datamunge_algorithms_PrimRun_free(pr_run* r) {
  if (!r) return;
  datamunge_free(r->tree.edges);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_PrimTrace_free(datamunge_algorithms_PrimTrace* t) {
  if (!t) return;
  datamunge_algorithms_PrimRun_free(&t->run);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

/* ---- min-heap of (weight, from, to), lexicographic ---- */
typedef struct pr_cand {
  double w;
  size_t u, v;
} pr_cand;

typedef struct pr_heap {
  pr_cand* data;
  size_t size, cap;
} pr_heap;

static int pr_less(const pr_cand* a, const pr_cand* b) {
  if (a->w < b->w) return 1;
  if (b->w < a->w) return 0;
  if (a->u != b->u) return a->u < b->u;
  return a->v < b->v;
}

static datamunge_status pr_push(pr_heap* h, double w, size_t u, size_t v) {
  if (h->size == h->cap) {
    const size_t next = h->cap ? h->cap * 2 : 16;
    pr_cand* p = (pr_cand*)datamunge_realloc(h->data, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
    h->data = p;
    h->cap = next;
  }
  pr_cand c = {w, u, v};
  size_t i = h->size++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    if (!pr_less(&c, &h->data[parent])) break;
    h->data[i] = h->data[parent];
    i = parent;
  }
  h->data[i] = c;
  return DATAMUNGE_OK;
}

static pr_cand pr_pop(pr_heap* h) {
  const pr_cand top = h->data[0];
  const pr_cand last = h->data[--h->size];
  size_t i = 0;
  for (;;) {
    size_t child = 2 * i + 1;
    if (child >= h->size) break;
    if (child + 1 < h->size && pr_less(&h->data[child + 1], &h->data[child])) ++child;
    if (!pr_less(&h->data[child], &last)) break;
    h->data[i] = h->data[child];
    i = child;
  }
  if (h->size) h->data[i] = last;
  return top;
}

typedef struct pr_ctx {
  datamunge_algorithms_PrimTrace* out;
  bool capture;
  pr_options options;
  size_t event_cap, tree_cap;
  size_t* offset;
  size_t* adj_target;
  double* adj_weight;
  char* joined;
  pr_heap heap;
} pr_ctx;

static datamunge_status pr_event_tick(pr_run* r, size_t* counter, pr_options options) {
  if (r->operations == SIZE_MAX || (options.max_operations && r->operations >= options.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prim selected work cap");
  ++r->operations;
  ++*counter;
  return DATAMUNGE_OK;
}

static datamunge_status pr_record(pr_ctx* c, bool push, size_t from, size_t to, double weight, size_t frontier,
                                  bool accepted, size_t reached) {
  if (!c->capture) return DATAMUNGE_OK;
  datamunge_algorithms_PrimTrace* t = c->out;
  if (c->options.max_trace_records && t->event_count >= c->options.max_trace_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prim history cap");
  if (t->event_count == c->event_cap) {
    const size_t next = c->event_cap ? c->event_cap * 2 : 32;
    pr_event* p = (pr_event*)datamunge_realloc(t->events, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
    t->events = p;
    c->event_cap = next;
  }
  pr_event e = {push, from, to, weight, frontier, accepted, reached};
  t->events[t->event_count++] = e;
  return DATAMUNGE_OK;
}

static datamunge_status pr_produce(size_t n, const pr_edge* edges, size_t m, size_t start, pr_ctx* c) {
  if (start >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prim start out of range");
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prim invalid edge");
  /* The C++ built a vector of n adjacency vectors (24 bytes each). */
  if (n > (size_t)PTRDIFF_MAX / 24) return datamunge_error(DATAMUNGE_LENGTH_ERROR, PR_VECTOR_MAX);
  if (m > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
  /* adjacency (CSR): each edge appended to u's then v's list, in input order */
  c->offset = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  c->adj_target = (size_t*)datamunge_alloc((m ? 2 * m : 1) * sizeof(size_t));
  c->adj_weight = (double*)datamunge_alloc((m ? 2 * m : 1) * sizeof(double));
  c->joined = (char*)datamunge_calloc(n, 1);
  if (!c->offset || !c->adj_target || !c->adj_weight || !c->joined) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
  for (size_t i = 0; i < m; ++i) {
    ++c->offset[edges[i].u + 1];
    ++c->offset[edges[i].v + 1];
  }
  for (size_t u = 0; u < n; ++u) c->offset[u + 1] += c->offset[u];
  {
    size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!fill) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
    memcpy(fill, c->offset, n * sizeof(size_t));
    for (size_t i = 0; i < m; ++i) {
      size_t at = fill[edges[i].u]++;
      c->adj_target[at] = edges[i].v;
      c->adj_weight[at] = edges[i].weight;
      at = fill[edges[i].v]++;
      c->adj_target[at] = edges[i].u;
      c->adj_weight[at] = edges[i].weight;
    }
    datamunge_free(fill);
  }
  datamunge_algorithms_PrimTrace* out = c->out;
  out->start = start;
  pr_run* r = &out->run;
  c->joined[start] = 1;
  r->reached = 1;
  for (size_t k = c->offset[start]; k < c->offset[start + 1]; ++k) {
    const size_t v = c->adj_target[k];
    const double w = c->adj_weight[k];
    DATAMUNGE_TRY(pr_event_tick(r, &r->adjacency_entries, c->options));
    DATAMUNGE_TRY(pr_event_tick(r, &r->pushes, c->options));
    DATAMUNGE_TRY(pr_push(&c->heap, w, start, v));
    DATAMUNGE_TRY(pr_record(c, true, start, v, w, c->heap.size, false, r->reached));
  }
  while (c->heap.size) {
    DATAMUNGE_TRY(pr_event_tick(r, &r->pops, c->options));
    const pr_cand top = pr_pop(&c->heap);
    const double w = top.w;
    const size_t u = top.u, v = top.v;
    const bool accept = !c->joined[v];
    if (accept) {
      const double total = r->tree.total_weight + w;
      if (!isfinite(total)) return datamunge_error(DATAMUNGE_OVERFLOW, "prim total overflow");
      c->joined[v] = 1;
      ++r->reached;
      if (r->tree.edge_count == c->tree_cap) {
        const size_t next = c->tree_cap ? c->tree_cap * 2 : 16;
        pr_edge* p = (pr_edge*)datamunge_realloc(r->tree.edges, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, PR_OOM);
        r->tree.edges = p;
        c->tree_cap = next;
      }
      pr_edge e = {u, v, w};
      r->tree.edges[r->tree.edge_count++] = e;
      r->tree.total_weight = total;
    } else {
      ++r->stale;
    }
    DATAMUNGE_TRY(pr_record(c, false, u, v, w, c->heap.size, accept, r->reached));
    if (!accept) continue;
    for (size_t k = c->offset[v]; k < c->offset[v + 1]; ++k) {
      const size_t target = c->adj_target[k];
      const double weight = c->adj_weight[k];
      DATAMUNGE_TRY(pr_event_tick(r, &r->adjacency_entries, c->options));
      if (!c->joined[target]) {
        DATAMUNGE_TRY(pr_event_tick(r, &r->pushes, c->options));
        DATAMUNGE_TRY(pr_push(&c->heap, weight, v, target));
        DATAMUNGE_TRY(pr_record(c, true, v, target, weight, c->heap.size, false, r->reached));
      }
    }
  }
  r->tree.is_connected = r->reached == n;
  return DATAMUNGE_OK;
}

static datamunge_status pr_execute(size_t n, const pr_edge* edges, size_t m, size_t start, pr_options options,
                                   bool capture, datamunge_algorithms_PrimTrace* t) {
  memset(t, 0, sizeof *t);
  pr_ctx c;
  memset(&c, 0, sizeof c);
  c.out = t;
  c.capture = capture;
  c.options = options;
  const datamunge_status st = pr_produce(n, edges, m, start, &c);
  datamunge_free(c.offset);
  datamunge_free(c.adj_target);
  datamunge_free(c.adj_weight);
  datamunge_free(c.joined);
  datamunge_free(c.heap.data);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PrimTrace_free(t);
  return st;
}

datamunge_status datamunge_algorithms_prim_run(size_t n, const pr_edge* edges, size_t edge_count, size_t start,
                                               pr_options options, pr_run* out) {
  datamunge_algorithms_PrimTrace t;
  DATAMUNGE_TRY(pr_execute(n, edges, edge_count, start, options, false, &t));
  *out = t.run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_prim_trace(size_t n, const pr_edge* edges, size_t edge_count, size_t start,
                                                 pr_options options, datamunge_algorithms_PrimTrace* out) {
  datamunge_algorithms_PrimTrace t;
  DATAMUNGE_TRY(pr_execute(n, edges, edge_count, start, options, true, &t));
  *out = t;
  return DATAMUNGE_OK;
}
