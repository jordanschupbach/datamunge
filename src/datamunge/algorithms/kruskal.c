/** @file kruskal.c
 *  @brief One stable Kruskal execution for compact results, counters and actual owned decisions.
 */
#include <datamunge/algorithms/kruskal.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge kr_edge;
typedef datamunge_algorithms_KruskalStep kr_step;

#define KR_OOM "kruskal: out of memory"

void datamunge_algorithms_KruskalOutcome_free(datamunge_algorithms_KruskalOutcome* o) {
  if (!o) return;
  datamunge_free(o->result.edges);
  memset(o, 0, sizeof *o);
}

void datamunge_algorithms_KruskalTrace_free(datamunge_algorithms_KruskalTrace* t) {
  if (!t) return;
  datamunge_free(t->input_edges);
  datamunge_free(t->steps);
  datamunge_algorithms_KruskalOutcome_free(&t->outcome);
  memset(t, 0, sizeof *t);
}

static datamunge_status kr_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kruskal count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status kr_validate(size_t n, const kr_edge* edges, size_t m) {
  const size_t vmax = (size_t)PTRDIFF_MAX / sizeof(size_t);
  if (n > vmax || m > vmax) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kruskal container geometry exceeded");
  size_t twice = 0;
  DATAMUNGE_TRY(kr_add(m, m, &twice));
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kruskal requires valid endpoints and finite weights");
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of edge indices by weight. */
static void kr_sort(size_t* a, size_t* tmp, size_t count, const kr_edge* edges) {
  for (size_t width = 1; width < count; width *= 2) {
    for (size_t lo = 0; lo < count; lo += 2 * width) {
      const size_t mid = lo + width < count ? lo + width : count;
      const size_t hi = lo + 2 * width < count ? lo + 2 * width : count;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = edges[a[j]].weight < edges[a[i]].weight ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, count * sizeof *a);
    if (width > SIZE_MAX / 2) break;
  }
}

typedef struct kr_ctx {
  datamunge_algorithms_KruskalTrace* trace; /* NULL when not capturing */
  size_t cap, step_cap;
  size_t* order;
  size_t* tmp;
  size_t* parent;
  size_t* rank;
} kr_ctx;

static datamunge_status kr_capture(kr_ctx* c, size_t count) {
  if (!c->trace) return DATAMUNGE_OK;
  size_t total = 0;
  DATAMUNGE_TRY(kr_add(c->trace->captured_entries, count, &total));
  if (c->cap && total > c->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kruskal capture limit exceeded");
  c->trace->captured_entries = total;
  return DATAMUNGE_OK;
}

static size_t kr_find(size_t* parent, size_t x) {
  while (parent[x] != x) {
    parent[x] = parent[parent[x]];
    x = parent[x];
  }
  return x;
}

static datamunge_status kr_core(size_t n, const kr_edge* edges, size_t m, kr_ctx* c,
                                datamunge_algorithms_KruskalOutcome* out) {
  c->order = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  c->tmp = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  c->parent = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  c->rank = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  if (!c->order || !c->tmp || !c->parent || !c->rank) return datamunge_error(DATAMUNGE_NO_MEMORY, KR_OOM);
  for (size_t i = 0; i < m; ++i) c->order[i] = i;
  kr_sort(c->order, c->tmp, m, edges);
  for (size_t i = 0; i < n; ++i) c->parent[i] = i;
  size_t components = n;
  out->work.input_edges = m;
  const size_t reserve = n ? (n - 1 < m ? n - 1 : m) : 0;
  if (reserve) {
    out->result.edges = (kr_edge*)datamunge_alloc(reserve * sizeof(kr_edge));
    if (!out->result.edges) return datamunge_error(DATAMUNGE_NO_MEMORY, KR_OOM);
  }
  for (size_t k = 0; k < m; ++k) {
    const size_t index = c->order[k];
    DATAMUNGE_TRY(kr_capture(c, 1));
    if (c->trace && c->trace->step_count == (size_t)PTRDIFF_MAX / sizeof(kr_step))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "kruskal step container exceeded");
    const size_t u = edges[index].u, v = edges[index].v;
    const double w = edges[index].weight;
    size_t ru = kr_find(c->parent, u), rv = kr_find(c->parent, v);
    ++out->work.scanned_edges;
    out->work.find_calls += 2;
    const bool accepted = ru != rv;
    if (accepted) {
      const double total = out->result.total_weight + w;
      if (!isfinite(total)) return datamunge_error(DATAMUNGE_OVERFLOW, "kruskal selected-edge total overflow");
      size_t a = ru, b = rv;
      if (c->rank[a] < c->rank[b]) {
        const size_t t = a;
        a = b;
        b = t;
      }
      c->parent[b] = a;
      if (c->rank[a] == c->rank[b]) ++c->rank[a];
      --components;
      ++out->work.accepted_edges;
      out->result.edges[out->result.edge_count++] = edges[index];
      out->result.total_weight = total;
    } else {
      ++out->work.cycle_rejections;
    }
    if (c->trace) {
      datamunge_algorithms_KruskalTrace* t = c->trace;
      if (t->step_count == c->step_cap) {
        const size_t next = c->step_cap ? c->step_cap * 2 : 16;
        kr_step* p = (kr_step*)datamunge_realloc(t->steps, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, KR_OOM);
        t->steps = p;
        c->step_cap = next;
      }
      kr_step s = {index, ru, rv, accepted, components};
      t->steps[t->step_count++] = s;
    }
    if (accepted && n && out->result.edge_count == n - 1) break;
  }
  out->result.is_connected = n == 0 || out->result.edge_count == n - 1;
  return DATAMUNGE_OK;
}

static void kr_ctx_free(kr_ctx* c) {
  datamunge_free(c->order);
  datamunge_free(c->tmp);
  datamunge_free(c->parent);
  datamunge_free(c->rank);
}

datamunge_status datamunge_algorithms_kruskal_work(size_t n, const kr_edge* edges, size_t edge_count,
                                                   datamunge_algorithms_KruskalOutcome* out) {
  DATAMUNGE_TRY(kr_validate(n, edges, edge_count));
  kr_ctx c;
  memset(&c, 0, sizeof c);
  datamunge_algorithms_KruskalOutcome o;
  memset(&o, 0, sizeof o);
  const datamunge_status st = kr_core(n, edges, edge_count, &c, &o);
  kr_ctx_free(&c);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_KruskalOutcome_free(&o);
    return st;
  }
  *out = o;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kruskal_trace(size_t n, const kr_edge* edges, size_t edge_count,
                                                    size_t max_entries, datamunge_algorithms_KruskalTrace* out) {
  DATAMUNGE_TRY(kr_validate(n, edges, edge_count));
  datamunge_algorithms_KruskalTrace t;
  memset(&t, 0, sizeof t);
  kr_ctx c;
  memset(&c, 0, sizeof c);
  c.trace = &t;
  c.cap = max_entries;
  datamunge_status st = kr_capture(&c, edge_count);
  if (st == DATAMUNGE_OK && edge_count) {
    t.input_edges = (kr_edge*)datamunge_alloc(edge_count * sizeof(kr_edge));
    if (!t.input_edges) st = datamunge_error(DATAMUNGE_NO_MEMORY, KR_OOM);
    else {
      memcpy(t.input_edges, edges, edge_count * sizeof(kr_edge));
      t.input_count = edge_count;
    }
  }
  if (st == DATAMUNGE_OK) st = kr_core(n, edges, edge_count, &c, &t.outcome);
  kr_ctx_free(&c);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_KruskalTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
