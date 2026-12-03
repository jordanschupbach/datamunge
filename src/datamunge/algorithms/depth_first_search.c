/** @file depth_first_search.c
 *  @brief Recursive-order DFS on explicit continuation frames (see depth_first_search.h).
 */
#include <datamunge/algorithms/depth_first_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_DepthFirstTrace_free(datamunge_algorithms_DepthFirstTrace* t) {
  if (!t) return;
  datamunge_algorithms_BasicPathResult_free(&t->result);
  datamunge_free(t->edges);
  datamunge_free(t->preorder);
  datamunge_free(t->postorder);
  datamunge_free(t->parent);
  datamunge_free(t->parent_edge);
  datamunge_free(t->depth);
  datamunge_free(t->discovered_at);
  datamunge_free(t->finished_at);
  datamunge_free(t->state);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "DFS: out of memory"); }

/* One suspended activation. */
typedef struct frame {
  size_t vertex;
  size_t next;
} frame;

typedef struct state {
  size_t n, m, limit, events_capacity, top, clock;
  bool record;
  frame* stack;
  datamunge_algorithms_DepthFirstState* st;
  datamunge_algorithms_DepthFirstTrace* out;
} state;

static datamunge_status emit(state* s, datamunge_algorithms_DepthFirstEventKind kind, size_t vertex, size_t neighbor,
                             size_t edge_index, size_t depth, datamunge_algorithms_DepthFirstState before) {
  datamunge_algorithms_DepthFirstTrace* out = s->out;
  if (s->limit && out->event_count >= s->limit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DFS actual event cap exceeded");
  if (out->event_count == s->events_capacity) {
    size_t cap = s->events_capacity ? 2 * s->events_capacity : 64;
    if (cap > SIZE_MAX / sizeof *out->events) return no_memory();
    datamunge_algorithms_DepthFirstEvent* grown = datamunge_realloc(out->events, cap * sizeof *grown);
    if (!grown) return no_memory();
    out->events = grown;
    s->events_capacity = cap;
  }
  datamunge_algorithms_DepthFirstEvent* e = &out->events[out->event_count++];
  e->kind = kind;
  e->vertex = vertex;
  e->neighbor = neighbor;
  e->edge_index = edge_index;
  e->depth = depth;
  e->stack_size = s->top;
  e->neighbor_state = before;
  return DATAMUNGE_OK;
}

static datamunge_status enter(state* s, size_t vertex, size_t parent, size_t via) {
  datamunge_algorithms_DepthFirstTrace* out = s->out;
  s->st[vertex] = DATAMUNGE_ALGORITHMS_DEPTH_FIRST_ACTIVE;
  s->stack[s->top].vertex = vertex;
  s->stack[s->top++].next = 0;
  ++out->result.expanded;
  ++out->work.discovered;
  if (out->work.max_stack_size < s->top) out->work.max_stack_size = s->top;
  if (s->record) {
    out->parent[vertex] = parent;
    out->parent_edge[vertex] = via;
    out->depth[vertex] = s->top - 1;
    out->discovered_at[vertex] = s->clock++;
    out->preorder[out->preorder_size++] = vertex;
    return emit(s, DATAMUNGE_ALGORITHMS_DEPTH_FIRST_DISCOVER, vertex, s->n, via, s->top - 1,
                DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN);
  }
  return DATAMUNGE_OK;
}

static datamunge_status run(size_t n, const size_t* edges, size_t m, size_t start, size_t goal, bool record,
                            bool complete, datamunge_algorithms_DepthFirstOptions options,
                            datamunge_algorithms_DepthFirstTrace* out) {
  memset(out, 0, sizeof *out);
  if (start >= n || (!complete && goal >= n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFS terminal outside graph");
  for (size_t e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DFS endpoint outside graph");
  out->n = n;
  out->start = start;
  out->goal = complete ? n : goal;
  out->goal_requested = !complete;
  size_t none = 0;
  if (record) {
    if ((options.max_vertices && n > options.max_vertices) || (options.max_edges && m > options.max_edges))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DFS complete graph cap exceeded");
    if (n > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DFS timestamp sentinel overflow");
    none = 2 * n;
  }
  state s;
  memset(&s, 0, sizeof s);
  s.n = n;
  s.m = m;
  s.limit = options.max_events;
  s.record = record;
  s.out = out;
  datamunge_status st = DATAMUNGE_OK;
  size_t *off = NULL, *to = NULL, *id = NULL, *fill = NULL;
  if (n == SIZE_MAX || m > SIZE_MAX / 2) goto oom;
  off = datamunge_calloc(n + 1, sizeof *off);
  to = datamunge_calloc(m ? m : 1, sizeof *to);
  id = datamunge_calloc(m ? m : 1, sizeof *id);
  fill = datamunge_calloc(n, sizeof *fill);
  s.st = datamunge_calloc(n, sizeof *s.st);
  s.stack = datamunge_calloc(n, sizeof *s.stack);
  if (!off || !to || !id || !fill || !s.st || !s.stack) goto oom;
  for (size_t e = 0; e < m; ++e) ++off[edges[2 * e] + 1];
  for (size_t v = 0; v < n; ++v) off[v + 1] += off[v];
  for (size_t e = 0; e < m; ++e) {
    const size_t u = edges[2 * e];
    to[off[u] + fill[u]] = edges[2 * e + 1];
    id[off[u] + fill[u]++] = e;
  }
  for (size_t v = 0; v < n; ++v) s.st[v] = DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN;
  if (record) {
    out->edges = datamunge_alloc((m ? 2 * m : 1) * sizeof *out->edges);
    out->parent = datamunge_alloc(n * sizeof *out->parent);
    out->parent_edge = datamunge_alloc(n * sizeof *out->parent_edge);
    out->depth = datamunge_alloc(n * sizeof *out->depth);
    out->discovered_at = datamunge_alloc(n * sizeof *out->discovered_at);
    out->finished_at = datamunge_alloc(n * sizeof *out->finished_at);
    out->preorder = datamunge_alloc(n * sizeof *out->preorder);
    out->postorder = datamunge_alloc(n * sizeof *out->postorder);
    if (!out->edges || !out->parent || !out->parent_edge || !out->depth || !out->discovered_at ||
        !out->finished_at || !out->preorder || !out->postorder)
      goto oom;
    if (m) memcpy(out->edges, edges, 2 * m * sizeof *edges);
    out->edge_count = m;
    for (size_t v = 0; v < n; ++v) {
      out->parent[v] = n;
      out->parent_edge[v] = m;
      out->depth[v] = n;
      out->discovered_at[v] = none;
      out->finished_at[v] = none;
    }
  }
  if ((st = enter(&s, start, n, m)) != DATAMUNGE_OK) goto done;
  while (s.top) {
    frame* f = &s.stack[s.top - 1];
    const size_t vertex = f->vertex, depth = s.top - 1;
    if (!complete && vertex == goal) {
      out->result.found = true;
      out->result.path = datamunge_alloc(s.top * sizeof *out->result.path);
      if (!out->result.path) goto oom;
      for (size_t k = 0; k < s.top; ++k) out->result.path[k] = s.stack[k].vertex;
      out->result.path_size = s.top;
      if (record && (st = emit(&s, DATAMUNGE_ALGORITHMS_DEPTH_FIRST_GOAL, vertex, n, m, depth,
                               DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN)) != DATAMUNGE_OK)
        goto done;
      break;
    }
    if (f->next == off[vertex + 1] - off[vertex]) {
      s.st[vertex] = DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISHED;
      --s.top;
      ++out->work.finished;
      if (record) {
        out->finished_at[vertex] = s.clock++;
        out->postorder[out->postorder_size++] = vertex;
        if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEPTH_FIRST_FINISH, vertex, n, m, depth,
                       DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN)) != DATAMUNGE_OK)
          goto done;
      }
      continue;
    }
    const size_t k = off[vertex] + f->next++;
    const size_t next = to[k], edge = id[k];
    const datamunge_algorithms_DepthFirstState before = s.st[next];
    ++out->work.edges_examined;
    if (before == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN)
      ++out->work.unseen_edges;
    else if (before == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_ACTIVE)
      ++out->work.active_edges;
    else
      ++out->work.finished_edges;
    if (record && (st = emit(&s, DATAMUNGE_ALGORITHMS_DEPTH_FIRST_EXAMINE, vertex, next, edge, depth, before)) !=
                      DATAMUNGE_OK)
      goto done;
    if (before == DATAMUNGE_ALGORITHMS_DEPTH_FIRST_UNSEEN && (st = enter(&s, next, vertex, edge)) != DATAMUNGE_OK)
      goto done;
  }
  if (record) {
    out->state = s.st;
    s.st = NULL;
  }
  goto done;
oom:
  st = no_memory();
done:
  datamunge_free(off);
  datamunge_free(to);
  datamunge_free(id);
  datamunge_free(fill);
  datamunge_free(s.st);
  datamunge_free(s.stack);
  if (st != DATAMUNGE_OK) datamunge_algorithms_DepthFirstTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_depth_first_search(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                         size_t goal, datamunge_algorithms_BasicPathResult* out) {
  datamunge_algorithms_DepthFirstTrace t;
  const datamunge_algorithms_DepthFirstOptions none = {0, 0, 0};
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(n, edges, edge_count, start, goal, false, false, none, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_depth_first_search_trace(size_t n, const size_t* edges, size_t edge_count,
                                                               size_t start, size_t goal,
                                                               datamunge_algorithms_DepthFirstOptions options,
                                                               datamunge_algorithms_DepthFirstTrace* out) {
  return run(n, edges, edge_count, start, goal, true, false, options, out);
}

datamunge_status datamunge_algorithms_depth_first_traversal(size_t n, const size_t* edges, size_t edge_count,
                                                            size_t start, datamunge_algorithms_DepthFirstOptions options,
                                                            datamunge_algorithms_DepthFirstTrace* out) {
  return run(n, edges, edge_count, start, n, true, true, options, out);
}

datamunge_status datamunge_algorithms_rooted_tree_edges(size_t n, size_t branching, size_t max_edges,
                                                        size_t** out_edges, size_t* out_count) {
  *out_edges = NULL;
  *out_count = 0;
  if (!branching) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rooted tree branching must be positive");
  const size_t count = n ? n - 1 : 0;
  if (max_edges && count > max_edges)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rooted tree complete edge cap exceeded");
  if (count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t))) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  if (!count) return DATAMUNGE_OK;
  size_t* e = datamunge_alloc(2 * count * sizeof *e);
  if (!e) return no_memory();
  for (size_t i = 1; i < n; ++i) {
    e[2 * (i - 1)] = (i - 1) / branching;
    e[2 * (i - 1) + 1] = i;
  }
  *out_edges = e;
  *out_count = count;
  return DATAMUNGE_OK;
}
