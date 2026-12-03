/** @file iterative_deepening.c
 *  @brief Explicit-frame IDDFS preserving recursive input order (see iterative_deepening.h).
 */
#include <datamunge/algorithms/iterative_deepening.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_DeepeningRun_free(datamunge_algorithms_DeepeningRun* r) {
  if (!r) return;
  datamunge_algorithms_BasicPathResult_free(&r->result);
  datamunge_free(r->passes);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_DeepeningTrace_free(datamunge_algorithms_DeepeningTrace* t) {
  if (!t) return;
  datamunge_algorithms_DeepeningRun_free(&t->run);
  datamunge_free(t->edges);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "IDDFS: out of memory"); }

static datamunge_status increment(size_t* counter) {
  if (*counter == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS count overflow");
  ++*counter;
  return DATAMUNGE_OK;
}

typedef struct frame {
  size_t vertex, next, incoming;
} frame;

typedef struct state {
  bool record;
  size_t max_events, events_capacity, top, limit;
  frame* stack;
  unsigned char* on;
  datamunge_algorithms_DeepeningTrace* out;
  datamunge_algorithms_DeepeningPass* pass;
} state;

static datamunge_status emit(state* s, datamunge_algorithms_DeepeningEventKind kind, size_t u, size_t depth,
                             size_t neighbor, size_t edge, bool blocked) {
  if (!s->record) return DATAMUNGE_OK;
  datamunge_algorithms_DeepeningTrace* out = s->out;
  if (s->max_events && out->event_count >= s->max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS actual event cap");
  if (out->event_count == s->events_capacity) {
    const size_t cap = s->events_capacity ? 2 * s->events_capacity : 64;
    if (cap > SIZE_MAX / sizeof *out->events) return no_memory();
    datamunge_algorithms_DeepeningEvent* grown = datamunge_realloc(out->events, cap * sizeof *grown);
    if (!grown) return no_memory();
    out->events = grown;
    s->events_capacity = cap;
  }
  datamunge_algorithms_DeepeningEvent* e = &out->events[out->event_count++];
  e->kind = kind;
  e->limit = s->limit;
  e->vertex = u;
  e->depth = depth;
  e->neighbor = neighbor;
  e->edge_index = edge;
  e->cycle_blocked = blocked;
  return DATAMUNGE_OK;
}

static datamunge_status enter(state* s, size_t v, size_t edge, size_t n) {
  DATAMUNGE_TRY(increment(&s->pass->entered));
  DATAMUNGE_TRY(increment(&s->out->run.result.expanded));
  s->on[v] = 1;
  s->stack[s->top].vertex = v;
  s->stack[s->top].next = 0;
  s->stack[s->top++].incoming = edge;
  if (s->pass->maximum_stack < s->top) s->pass->maximum_stack = s->top;
  return emit(s, DATAMUNGE_ALGORITHMS_DEEPENING_ENTER, v, s->top - 1, n, edge, false);
}

static datamunge_status execute(size_t n, const size_t* edges, size_t m, size_t start, size_t goal, size_t maximum,
                                datamunge_algorithms_DeepeningOptions options, bool record,
                                datamunge_algorithms_DeepeningTrace* out) {
  memset(out, 0, sizeof *out);
  if (start >= n || goal >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS terminal outside graph");
  for (size_t e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "IDDFS endpoint outside graph");
  if ((options.max_vertices && n > options.max_vertices) || (options.max_edges && m > options.max_edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "IDDFS complete graph cap");
  out->n = n;
  out->start = start;
  out->goal = goal;
  state s;
  memset(&s, 0, sizeof s);
  s.record = record;
  s.max_events = options.max_events;
  s.out = out;
  datamunge_status st = DATAMUNGE_OK;
  size_t *off = NULL, *to = NULL, *id = NULL, *fill = NULL;
  if (n == SIZE_MAX || m > SIZE_MAX / 2) goto oom;
  if (record) {
    out->edges = datamunge_alloc((m ? 2 * m : 1) * sizeof *out->edges);
    if (!out->edges) goto oom;
    if (m) memcpy(out->edges, edges, 2 * m * sizeof *edges);
    out->edge_count = m;
  }
  off = datamunge_calloc(n + 1, sizeof *off);
  to = datamunge_calloc(m ? m : 1, sizeof *to);
  id = datamunge_calloc(m ? m : 1, sizeof *id);
  fill = datamunge_calloc(n, sizeof *fill);
  s.on = datamunge_calloc(n, 1);
  s.stack = datamunge_calloc(n, sizeof *s.stack);
  out->run.passes = datamunge_calloc(n, sizeof *out->run.passes);
  if (!off || !to || !id || !fill || !s.on || !s.stack || !out->run.passes) goto oom;
  for (size_t e = 0; e < m; ++e) ++off[edges[2 * e] + 1];
  for (size_t v = 0; v < n; ++v) off[v + 1] += off[v];
  for (size_t e = 0; e < m; ++e) {
    const size_t u = edges[2 * e];
    to[off[u] + fill[u]] = edges[2 * e + 1];
    id[off[u] + fill[u]++] = e;
  }
  out->run.effective_max_depth = n - 1 < maximum ? n - 1 : maximum;
  for (size_t limit = 0;; ++limit) {
    datamunge_algorithms_DeepeningPass pass;
    memset(&pass, 0, sizeof pass);
    pass.limit = limit;
    s.limit = limit;
    s.pass = &pass;
    if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_PASS_START, start, 0, n, m, false)) != DATAMUNGE_OK) goto done;
    if ((st = enter(&s, start, m, n)) != DATAMUNGE_OK) goto done;
    while (s.top) {
      frame* f = &s.stack[s.top - 1];
      const size_t u = f->vertex, depth = s.top - 1;
      if (u == goal) {
        if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_GOAL, u, depth, n, f->incoming, false)) != DATAMUNGE_OK)
          goto done;
        pass.found = true;
        out->run.result.found = true;
        out->run.result.path = datamunge_alloc(s.top * sizeof *out->run.result.path);
        if (!out->run.result.path) goto oom;
        for (size_t k = 0; k < s.top; ++k) out->run.result.path[k] = s.stack[k].vertex;
        out->run.result.path_size = s.top;
        break;
      }
      if (depth == limit || f->next == off[u + 1] - off[u]) {
        if (depth == limit) {
          if ((st = increment(&pass.cutoffs)) != DATAMUNGE_OK) goto done;
          if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_CUTOFF, u, depth, n, f->incoming, false)) != DATAMUNGE_OK)
            goto done;
        }
        const size_t incoming = f->incoming;
        --s.top;
        s.on[u] = 0;
        if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_LEAVE, u, depth, n, incoming, false)) != DATAMUNGE_OK)
          goto done;
        continue;
      }
      const size_t k = off[u] + f->next++;
      const size_t v = to[k], edge = id[k];
      if ((st = increment(&pass.edges_examined)) != DATAMUNGE_OK) goto done;
      const bool blocked = s.on[v] != 0;
      if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_EXAMINE, u, depth, v, edge, blocked)) != DATAMUNGE_OK)
        goto done;
      if (blocked) {
        if ((st = increment(&pass.cycle_skips)) != DATAMUNGE_OK) goto done;
      } else if ((st = enter(&s, v, edge, n)) != DATAMUNGE_OK) {
        goto done;
      }
    }
    out->run.passes[out->run.pass_count++] = pass;
    if ((st = emit(&s, DATAMUNGE_ALGORITHMS_DEEPENING_PASS_END, start, 0, n, m, false)) != DATAMUNGE_OK) goto done;
    if (pass.found || limit == out->run.effective_max_depth) break;
  }
  goto done;
oom:
  st = no_memory();
done:
  datamunge_free(off);
  datamunge_free(to);
  datamunge_free(id);
  datamunge_free(fill);
  datamunge_free(s.on);
  datamunge_free(s.stack);
  if (st != DATAMUNGE_OK) datamunge_algorithms_DeepeningTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_iterative_deepening_dfs(size_t n, const size_t* edges, size_t edge_count,
                                                              size_t start, size_t goal, size_t max_depth,
                                                              datamunge_algorithms_BasicPathResult* out) {
  const datamunge_algorithms_DeepeningOptions none = {0, 0, 0};
  datamunge_algorithms_DeepeningTrace t;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(execute(n, edges, edge_count, start, goal, max_depth, none, false, &t));
  *out = t.run.result;
  memset(&t.run.result, 0, sizeof t.run.result);
  datamunge_algorithms_DeepeningTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_iterative_deepening_dfs_run(size_t n, const size_t* edges, size_t edge_count,
                                                                  size_t start, size_t goal, size_t max_depth,
                                                                  datamunge_algorithms_DeepeningOptions options,
                                                                  datamunge_algorithms_DeepeningRun* out) {
  datamunge_algorithms_DeepeningTrace t;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(execute(n, edges, edge_count, start, goal, max_depth, options, false, &t));
  *out = t.run;
  memset(&t.run, 0, sizeof t.run);
  datamunge_algorithms_DeepeningTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_iterative_deepening_dfs_trace(size_t n, const size_t* edges, size_t edge_count,
                                                                    size_t start, size_t goal, size_t max_depth,
                                                                    datamunge_algorithms_DeepeningOptions options,
                                                                    datamunge_algorithms_DeepeningTrace* out) {
  return execute(n, edges, edge_count, start, goal, max_depth, options, true, out);
}
