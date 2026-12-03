/** @file topological_sort.c
 *  @brief Kahn's FIFO topological sort and order check (C port of topological_sort.cpp). */
#include <datamunge/algorithms/topological_sort.h>
#include <datamunge/base/alloc.h>
#include <string.h>

datamunge_algorithms_TopologicalOptions datamunge_algorithms_TopologicalOptions_default(void) {
  datamunge_algorithms_TopologicalOptions o = {1000000, 20000000, 1000000};
  return o;
}

void datamunge_algorithms_TopologicalRun_free(datamunge_algorithms_TopologicalRun* run) {
  if (!run) return;
  datamunge_free(run->emitted);
  datamunge_free(run->positions);
  datamunge_free(run->levels);
  datamunge_free(run->initial_indegree);
  datamunge_free(run->remaining_indegree);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

typedef struct Ctx {
  datamunge_algorithms_TopologicalRun* r;
  size_t max_records, cap, ready;
  int capture;
} Ctx;

static datamunge_status record(Ctx* c, const char* action, size_t u, size_t v, size_t before, size_t after) {
  datamunge_algorithms_TopologicalStep* s;
  if (!c->capture) return DATAMUNGE_OK;
  if (c->max_records && c->r->step_count >= c->max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "topological history");
  if (c->r->step_count == c->cap) {
    size_t cap = c->cap ? 2 * c->cap : 64;
    datamunge_algorithms_TopologicalStep* g =
        (datamunge_algorithms_TopologicalStep*)datamunge_realloc(c->r->steps, cap * sizeof *g);
    if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "topological: out of memory");
    c->r->steps = g;
    c->cap = cap;
  }
  s = &c->r->steps[c->r->step_count++];
  s->action = action;
  s->vertex = u;
  s->other = v;
  s->degree_before = before;
  s->degree_after = after;
  s->ready = c->ready;
  s->emitted = c->r->emitted_count;
  return DATAMUNGE_OK;
}

static datamunge_status execute(size_t n, const datamunge_algorithms_TopologicalEdge* edges, size_t m,
                                const datamunge_algorithms_TopologicalOptions* options, int capture,
                                datamunge_algorithms_TopologicalRun* out) {
  datamunge_algorithms_TopologicalOptions o = options ? *options : datamunge_algorithms_TopologicalOptions_default();
  datamunge_algorithms_TopologicalRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t i, u, head = 0, tail = 0, nn = n ? n : 1, *off = NULL, *succ = NULL, *cur = NULL, *queue = NULL;
  Ctx c;
  memset(out, 0, sizeof *out);
  for (i = 0; i < m; ++i)
    if (edges[i].from >= n || edges[i].to >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "topological endpoint");
  if ((o.max_vertices && n > o.max_vertices) || (o.max_edges && m > o.max_edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "topological complete geometry");
  memset(&r, 0, sizeof r);
  r.n = n;
  r.initial_indegree = (size_t*)datamunge_calloc(nn, sizeof(size_t));
  r.remaining_indegree = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  r.positions = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  r.levels = (size_t*)datamunge_calloc(nn, sizeof(size_t));
  r.emitted = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  cur = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  succ = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  queue = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  if (!r.initial_indegree || !r.remaining_indegree || !r.positions || !r.levels || !r.emitted || !off || !cur ||
      !succ || !queue) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "topological: out of memory");
    goto fail;
  }
  /* Successor lists in edge order (compressed). */
  for (i = 0; i < m; ++i) {
    ++off[edges[i].from + 1];
    ++r.initial_indegree[edges[i].to];
  }
  for (i = 0; i < n; ++i) off[i + 1] += off[i];
  memcpy(cur, off, (n + 1) * sizeof(size_t));
  for (i = 0; i < m; ++i) succ[cur[edges[i].from]++] = edges[i].to;
  if (n) memcpy(r.remaining_indegree, r.initial_indegree, n * sizeof(size_t));
  for (i = 0; i < n; ++i) r.positions[i] = n;
  c.r = &r;
  c.max_records = o.max_records;
  c.cap = 0;
  c.ready = 0;
  c.capture = capture;
  for (u = 0; u < n; ++u)
    if (!r.remaining_indegree[u]) {
      queue[tail++] = u;
      ++c.ready;
      ++r.enqueues;
      if ((st = record(&c, "source", u, n, 0, 0)) != DATAMUNGE_OK) goto fail;
    }
  while (head < tail) {
    size_t e;
    u = queue[head++];
    --c.ready;
    r.positions[u] = r.emitted_count;
    r.emitted[r.emitted_count++] = u;
    if ((st = record(&c, "emit", u, n, 0, 0)) != DATAMUNGE_OK) goto fail;
    for (e = off[u]; e < off[u + 1]; ++e) {
      size_t v = succ[e], before = r.remaining_indegree[v];
      --r.remaining_indegree[v];
      ++r.edge_visits;
      if (r.levels[v] < r.levels[u] + 1) r.levels[v] = r.levels[u] + 1;
      if (!r.remaining_indegree[v]) {
        queue[tail++] = v;
        ++c.ready;
        ++r.enqueues;
      }
      if ((st = record(&c, "edge", u, v, before, r.remaining_indegree[v])) != DATAMUNGE_OK) goto fail;
    }
  }
  r.is_dag = r.emitted_count == n;
  if (!r.is_dag && (st = record(&c, "cycle", n, n, 0, 0)) != DATAMUNGE_OK) goto fail;
  datamunge_free(off);
  datamunge_free(cur);
  datamunge_free(succ);
  datamunge_free(queue);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(off);
  datamunge_free(cur);
  datamunge_free(succ);
  datamunge_free(queue);
  datamunge_algorithms_TopologicalRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_topological_sort_run(size_t n, const datamunge_algorithms_TopologicalEdge* edges,
                                                           size_t edge_count,
                                                           const datamunge_algorithms_TopologicalOptions* options,
                                                           datamunge_algorithms_TopologicalRun* out) {
  return execute(n, edges, edge_count, options, 0, out);
}

datamunge_status datamunge_algorithms_topological_sort_trace(size_t n, const datamunge_algorithms_TopologicalEdge* edges,
                                                             size_t edge_count,
                                                             const datamunge_algorithms_TopologicalOptions* options,
                                                             datamunge_algorithms_TopologicalRun* out) {
  return execute(n, edges, edge_count, options, 1, out);
}

datamunge_status datamunge_algorithms_is_topological_order(size_t n, const datamunge_algorithms_TopologicalEdge* edges,
                                                           size_t edge_count, const size_t* order, size_t order_size,
                                                           bool* out) {
  size_t* position;
  size_t p, i;
  *out = false;
  if (order_size != n) return DATAMUNGE_OK;
  position = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!position) return datamunge_error(DATAMUNGE_NO_MEMORY, "topological: out of memory");
  for (i = 0; i < n; ++i) position[i] = n;
  for (p = 0; p < order_size; ++p) {
    size_t v = order[p];
    if (v >= n || position[v] != n) {
      datamunge_free(position);
      return DATAMUNGE_OK;
    }
    position[v] = p;
  }
  for (i = 0; i < edge_count; ++i) {
    size_t u = edges[i].from, v = edges[i].to;
    if (u >= n || v >= n || position[u] >= position[v]) {
      datamunge_free(position);
      return DATAMUNGE_OK;
    }
  }
  datamunge_free(position);
  *out = true;
  return DATAMUNGE_OK;
}
