/** @file brute_force_search.c
 *  @brief Explicit-stack simple-prefix search with incumbent bound (see brute_force_search.h).
 */
#include <datamunge/algorithms/brute_force_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_BruteForceTrace_free(datamunge_algorithms_BruteForceTrace* t) {
  if (!t) return;
  datamunge_algorithms_BasicPathResult_free(&t->result);
  datamunge_free(t->steps);
  datamunge_free(t->path_values);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "brute_force_search: out of memory");
}

static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "brute-force search counter exceeds size_t");
  ++*value;
  return DATAMUNGE_OK;
}

/* One active explicit DFS frame. */
typedef struct frame {
  size_t vertex;
  size_t next_successor;
  size_t id;
  bool terminal;
} frame;

/* Search state; the trace doubles as the ordinary call's counters. */
typedef struct state {
  size_t* off; /* CSR adjacency in input order: list of u is to[off[u] .. off[u + 1]). */
  size_t* to;
  unsigned char* on_path;
  size_t* path;
  size_t path_size;
  size_t* best; /* Incumbent storage (result.path is filled at the end). */
  size_t best_size;
  frame* active;
  size_t active_size;
  size_t steps_capacity;
  size_t values_capacity;
  bool record;
  datamunge_algorithms_BruteForceTraceOptions options;
  datamunge_algorithms_BruteForceTrace* trace;
} state;

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 16;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* grown = datamunge_realloc(*data, cap * elem);
  if (!grown) return no_memory();
  *data = grown;
  *capacity = cap;
  return DATAMUNGE_OK;
}

/* Enters one simple prefix, applies the goal/incumbent decision and pushes its frame. */
static datamunge_status enter(state* s, size_t vertex, size_t parent, size_t goal) {
  datamunge_algorithms_BruteForceTrace* t = s->trace;
  if (s->options.max_visits && t->result.expanded >= s->options.max_visits)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "brute-force search visit budget exhausted");
  const size_t id = t->result.expanded;
  DATAMUNGE_TRY(increment(&t->result.expanded));
  s->path[s->path_size++] = vertex;
  s->on_path[vertex] = 1;
  if (t->max_depth < s->path_size - 1) t->max_depth = s->path_size - 1;
  const size_t before = t->result.found ? s->best_size : 0;
  const bool is_goal = vertex == goal;
  bool improved = false;
  if (is_goal) {
    DATAMUNGE_TRY(increment(&t->goal_visits));
    if (!t->result.found || s->path_size < s->best_size) {
      memcpy(s->best, s->path, s->path_size * sizeof *s->path);
      s->best_size = s->path_size;
      t->result.found = true;
      improved = true;
      DATAMUNGE_TRY(increment(&t->improvements));
    }
  }
  const bool pruned = !is_goal && t->result.found && s->path_size >= s->best_size;
  if (pruned) DATAMUNGE_TRY(increment(&t->bound_prunes));
  const size_t after = t->result.found ? s->best_size : 0;
  if (s->record) {
    DATAMUNGE_TRY(grow((void**)&t->steps, &s->steps_capacity, t->step_count + 1, sizeof *t->steps));
    datamunge_algorithms_BruteForceStep* step = &t->steps[t->step_count];
    memset(step, 0, sizeof *step);
    step->id = id;
    step->parent = parent;
    step->vertex = vertex;
    step->depth = s->path_size - 1;
    step->path_offset = t->path_values_size;
    if (s->options.record_paths) {
      if (s->path_size > SIZE_MAX - t->path_values_size) return no_memory();
      DATAMUNGE_TRY(grow((void**)&t->path_values, &s->values_capacity, t->path_values_size + s->path_size,
                         sizeof *t->path_values));
      memcpy(t->path_values + t->path_values_size, s->path, s->path_size * sizeof *s->path);
      t->path_values_size += s->path_size;
      step->path_size = s->path_size;
    }
    step->incumbent_vertices_before = before;
    step->incumbent_vertices_after = after;
    step->goal = is_goal;
    step->improved = improved;
    step->pruned = pruned;
    ++t->step_count;
  }
  frame* f = &s->active[s->active_size++];
  f->vertex = vertex;
  f->next_successor = 0;
  f->id = id;
  f->terminal = is_goal || pruned;
  return DATAMUNGE_OK;
}

static datamunge_status run(size_t n, const size_t* edges, size_t m, size_t start, size_t goal,
                            datamunge_algorithms_BruteForceTraceOptions options, bool record,
                            datamunge_algorithms_BruteForceTrace* out) {
  memset(out, 0, sizeof *out);
  if (start >= n || goal >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search: terminal");
  for (size_t e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search: endpoint");
  state s;
  memset(&s, 0, sizeof s);
  s.record = record;
  s.options = options;
  s.trace = out;
  out->paths_recorded = options.record_paths;
  datamunge_status st = DATAMUNGE_OK;
  if (n == SIZE_MAX) {
    st = no_memory();
    goto done;
  }
  s.off = datamunge_calloc(n + 1, sizeof *s.off);
  s.to = datamunge_calloc(m, sizeof *s.to);
  s.on_path = datamunge_calloc(n, 1);
  s.path = datamunge_calloc(n, sizeof *s.path);
  s.best = datamunge_calloc(n, sizeof *s.best);
  s.active = datamunge_calloc(n, sizeof *s.active);
  if (!s.off || (m && !s.to) || !s.on_path || !s.path || !s.best || !s.active) {
    st = no_memory();
    goto done;
  }
  for (size_t e = 0; e < m; ++e) ++s.off[edges[2 * e] + 1];
  for (size_t v = 0; v < n; ++v) s.off[v + 1] += s.off[v];
  {
    size_t* fill = datamunge_calloc(n, sizeof *fill);
    if (!fill) {
      st = no_memory();
      goto done;
    }
    for (size_t e = 0; e < m; ++e) {
      const size_t u = edges[2 * e];
      s.to[s.off[u] + fill[u]++] = edges[2 * e + 1];
    }
    datamunge_free(fill);
  }
  st = enter(&s, start, 0, goal);
  while (st == DATAMUNGE_OK && s.active_size) {
    frame* f = &s.active[s.active_size - 1];
    const size_t degree = s.off[f->vertex + 1] - s.off[f->vertex];
    if (f->terminal || f->next_successor == degree) {
      s.on_path[f->vertex] = 0;
      --s.path_size;
      --s.active_size;
      continue;
    }
    const size_t vertex = s.to[s.off[f->vertex] + f->next_successor++];
    if ((st = increment(&out->edges_examined)) != DATAMUNGE_OK) break;
    if (record && (st = increment(&out->steps[f->id].edges_examined)) != DATAMUNGE_OK) break;
    if (s.on_path[vertex]) {
      if ((st = increment(&out->cycle_rejections)) != DATAMUNGE_OK) break;
      if (record && (st = increment(&out->steps[f->id].cycle_rejections)) != DATAMUNGE_OK) break;
      continue;
    }
    st = enter(&s, vertex, f->id, goal);
  }
  if (st == DATAMUNGE_OK && out->result.found) {
    out->result.path = s.best;
    out->result.path_size = s.best_size;
    s.best = NULL;
  }
done:
  datamunge_free(s.off);
  datamunge_free(s.to);
  datamunge_free(s.on_path);
  datamunge_free(s.path);
  datamunge_free(s.best);
  datamunge_free(s.active);
  if (st != DATAMUNGE_OK) datamunge_algorithms_BruteForceTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_brute_force_search(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                         size_t goal, datamunge_algorithms_BasicPathResult* out) {
  datamunge_algorithms_BruteForceTrace t;
  datamunge_algorithms_BruteForceTraceOptions options = {0, false};
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(n, edges, edge_count, start, goal, options, false, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_brute_force_search_trace(size_t n, const size_t* edges, size_t edge_count,
                                                               size_t start, size_t goal,
                                                               datamunge_algorithms_BruteForceTraceOptions options,
                                                               datamunge_algorithms_BruteForceTrace* out) {
  return run(n, edges, edge_count, start, goal, options, true, out);
}

datamunge_status datamunge_algorithms_complete_directed_graph_edges(size_t n, size_t** out_edges, size_t* out_count) {
  *out_edges = NULL;
  *out_count = 0;
  if (n < 2) return DATAMUNGE_OK;
  if (n > SIZE_MAX / (n - 1))
    return datamunge_error(DATAMUNGE_OVERFLOW, "complete directed graph arc count exceeds size_t");
  const size_t count = n * (n - 1);
  if (count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "complete directed graph exceeds vector capacity");
  size_t* e = datamunge_alloc(2 * count * sizeof *e);
  if (!e) return no_memory();
  size_t k = 0;
  for (size_t u = 0; u < n; ++u)
    for (size_t v = 0; v < n; ++v)
      if (u != v) {
        e[k++] = u;
        e[k++] = v;
      }
  *out_edges = e;
  *out_count = count;
  return DATAMUNGE_OK;
}
