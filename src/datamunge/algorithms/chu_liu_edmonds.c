/** @file chu_liu_edmonds.c
 *  @brief Iterative checked contractions, compact original-edge expansion and optional actual round snapshots.
 */
#include <datamunge/algorithms/chu_liu_edmonds.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge cl_edge;
typedef datamunge_algorithms_BranchingArc cl_arc;
typedef datamunge_algorithms_BranchingPhase cl_phase;
typedef datamunge_algorithms_BranchingWork cl_work;

#define CL_NONE DATAMUNGE_ALGORITHMS_NO_BRANCHING_EDGE
#define CL_OOM "chu_liu_edmonds: out of memory"

static void cl_phase_free(cl_phase* p) {
  datamunge_free(p->edges);
  datamunge_free(p->original_to_vertex);
  datamunge_free(p->incoming_edges);
  datamunge_free(p->incoming_weights);
  datamunge_free(p->missing_vertices);
  for (size_t i = 0; i < p->cycle_count; ++i) datamunge_free(p->cycles[i].vertices);
  datamunge_free(p->cycles);
  datamunge_free(p->component);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_BranchingTrace_free(datamunge_algorithms_BranchingTrace* t) {
  if (!t) return;
  datamunge_free(t->tree.parent);
  datamunge_free(t->tree.incoming_edges);
  for (size_t i = 0; i < t->phase_count; ++i) cl_phase_free(&t->phases[i]);
  datamunge_free(t->phases);
  memset(t, 0, sizeof *t);
}

static datamunge_status cl_count(size_t* target, size_t amount) {
  if (amount > SIZE_MAX - *target) return datamunge_error(DATAMUNGE_OVERFLOW, "branching: work counter overflow");
  *target += amount;
  return DATAMUNGE_OK;
}

static datamunge_status cl_add(long double a, long double b, long double* out) {
  const long double sum = a + b;
  if (!isfinite(sum)) return datamunge_error(DATAMUNGE_OVERFLOW, "branching: working cost overflow");
  *out = sum;
  return DATAMUNGE_OK;
}

/** @brief Grows *p (elements of @p elem bytes) so that index @p need - 1 fits. */
static datamunge_status cl_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 8;
  if (next < need) next = need;
  void* q = datamunge_realloc(*p, next * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

static void* cl_copy(const void* src, size_t bytes) {
  void* p = datamunge_alloc(bytes ? bytes : 1);
  if (p && bytes) memcpy(p, src, bytes);
  return p;
}

typedef struct cl_history {
  size_t root;
  size_t* incoming;
  size_t incoming_count;
  size_t* original_to_vertex;
} cl_history;

typedef struct cl_ctx {
  datamunge_algorithms_BranchingOptions options;
  cl_work* work;
  size_t edge_visits;
  int record;
  cl_arc* edges;
  cl_arc* next;
  size_t* original_to_vertex;
  size_t* parent;
  unsigned char* state;
  size_t* position;
  size_t* path;
  size_t* selected;
  size_t* lower;
  cl_history* history;
  size_t history_count, history_cap;
  cl_phase phase;
  size_t phase_cap;
} cl_ctx;

static datamunge_status cl_visit(cl_ctx* c, int reweight) {
  if (c->options.max_edge_visits && c->edge_visits == c->options.max_edge_visits)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "branching: edge-visit cap exhausted");
  DATAMUNGE_TRY(cl_count(&c->edge_visits, 1));
  return cl_count(reweight ? &c->work->reweight_edge_visits : &c->work->incoming_edge_visits, 1);
}

/** @brief Appends the finished phase to the trace when recording, otherwise discards it. */
static datamunge_status cl_finish_phase(cl_ctx* c, datamunge_algorithms_BranchingTrace* out) {
  if (!c->record) {
    cl_phase_free(&c->phase);
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(cl_reserve((void**)&out->phases, &c->phase_cap, out->phase_count + 1, sizeof(cl_phase)));
  out->phases[out->phase_count++] = c->phase;
  memset(&c->phase, 0, sizeof c->phase);
  return DATAMUNGE_OK;
}

static datamunge_status cl_run(size_t on, const cl_edge* input, size_t m, size_t oroot, cl_ctx* c,
                               datamunge_algorithms_BranchingTrace* out) {
  if (oroot >= on) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chu_liu_edmonds: root outside nonempty graph");
  c->work = &out->work;
  for (size_t i = 0; i < m; ++i) {
    if (input[i].u >= on || input[i].v >= on || !isfinite(input[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chu_liu_edmonds: invalid endpoint or nonfinite weight");
    DATAMUNGE_TRY(cl_count(&c->work->validated_edges, 1));
  }
  if (m > (size_t)PTRDIFF_MAX / sizeof(cl_arc)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  if (on > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const size_t mm = m ? m : 1;
  c->edges = (cl_arc*)datamunge_alloc(mm * sizeof(cl_arc));
  c->next = (cl_arc*)datamunge_alloc(mm * sizeof(cl_arc));
  c->original_to_vertex = (size_t*)datamunge_alloc(on * sizeof(size_t));
  c->parent = (size_t*)datamunge_alloc(on * sizeof(size_t));
  c->state = (unsigned char*)datamunge_alloc(on);
  c->position = (size_t*)datamunge_alloc(on * sizeof(size_t));
  c->path = (size_t*)datamunge_alloc(on * sizeof(size_t));
  c->selected = (size_t*)datamunge_alloc(on * sizeof(size_t));
  c->lower = (size_t*)datamunge_alloc(on * sizeof(size_t));
  if (!c->edges || !c->next || !c->original_to_vertex || !c->parent || !c->state || !c->position || !c->path ||
      !c->selected || !c->lower)
    return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
  for (size_t i = 0; i < m; ++i) {
    cl_arc a = {input[i].u, input[i].v, (long double)input[i].weight, i};
    c->edges[i] = a;
  }
  for (size_t v = 0; v < on; ++v) c->original_to_vertex[v] = v;
  size_t n = on, root = oroot, selected_count = 0;
  for (;;) {
    if (c->options.max_phases && c->work->phases == c->options.max_phases)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "branching: phase cap exhausted");
    DATAMUNGE_TRY(cl_count(&c->work->phases, 1));
    cl_phase* ph = &c->phase;
    memset(ph, 0, sizeof *ph);
    ph->vertex_count = n;
    ph->root = root;
    if (c->record) {
      ph->edges = (cl_arc*)cl_copy(c->edges, m * sizeof(cl_arc));
      ph->original_to_vertex = (size_t*)cl_copy(c->original_to_vertex, on * sizeof(size_t));
      if (!ph->edges || !ph->original_to_vertex) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
      ph->edge_count = m;
      ph->original_count = on;
    }
    ph->incoming_edges = (size_t*)datamunge_alloc(n * sizeof(size_t));
    ph->incoming_weights = (long double*)datamunge_alloc(n * sizeof(long double));
    if (!ph->incoming_edges || !ph->incoming_weights) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
    for (size_t v = 0; v < n; ++v) {
      ph->incoming_edges[v] = CL_NONE;
      ph->incoming_weights[v] = (long double)INFINITY;
      c->parent[v] = CL_NONE;
    }
    c->parent[root] = root;
    ph->incoming_weights[root] = 0;
    for (size_t k = 0; k < m; ++k) {
      const cl_arc* e = &c->edges[k];
      DATAMUNGE_TRY(cl_visit(c, 0));
      if (e->from != e->to && e->to != root && e->weight < ph->incoming_weights[e->to]) {
        ph->incoming_edges[e->to] = e->original_index;
        ph->incoming_weights[e->to] = e->weight;
        c->parent[e->to] = e->from;
      }
    }
    size_t missing_cap = 0;
    for (size_t v = 0; v < n; ++v)
      if (v != root && ph->incoming_edges[v] == CL_NONE) {
        DATAMUNGE_TRY(cl_reserve((void**)&ph->missing_vertices, &missing_cap, ph->missing_count + 1, sizeof(size_t)));
        ph->missing_vertices[ph->missing_count++] = v;
      }
    if (ph->missing_count) {
      ph->cumulative_cost = out->reduced_total;
      return cl_finish_phase(c, out);
    }
    for (size_t v = 0; v < n; ++v) DATAMUNGE_TRY(cl_add(ph->added_cost, ph->incoming_weights[v], &ph->added_cost));
    DATAMUNGE_TRY(cl_add(out->reduced_total, ph->added_cost, &out->reduced_total));
    ph->cumulative_cost = out->reduced_total;
    memset(c->state, 0, n);
    c->state[root] = 2;
    ph->component = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!ph->component) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
    ph->component_count = n;
    for (size_t v = 0; v < n; ++v) ph->component[v] = CL_NONE;
    size_t cycle_cap = 0;
    for (size_t v = 0; v < n; ++v)
      if (!c->state[v]) {
        size_t len = 0, x = v;
        while (!c->state[x]) {
          c->state[x] = 1;
          c->position[x] = len;
          c->path[len++] = x;
          DATAMUNGE_TRY(cl_count(&c->work->predecessor_steps, 1));
          x = c->parent[x];
        }
        if (c->state[x] == 1) {
          const size_t id = ph->cycle_count;
          DATAMUNGE_TRY(cl_reserve((void**)&ph->cycles, &cycle_cap, id + 1, sizeof *ph->cycles));
          const size_t size = len - c->position[x];
          size_t* members = (size_t*)cl_copy(c->path + c->position[x], size * sizeof(size_t));
          if (!members) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
          ph->cycles[id].vertices = members;
          ph->cycles[id].size = size;
          ++ph->cycle_count;
          for (size_t i = 0; i < size; ++i) ph->component[members[i]] = id;
          DATAMUNGE_TRY(cl_count(&c->work->cycles_contracted, 1));
        }
        for (size_t i = 0; i < len; ++i) c->state[c->path[i]] = 2;
      }
    if (!ph->cycle_count) {
      datamunge_free(ph->component);
      ph->component = NULL;
      ph->component_count = 0;
      for (size_t v = 0; v < n; ++v)
        if (v != root) c->selected[selected_count++] = ph->incoming_edges[v];
      DATAMUNGE_TRY(cl_finish_phase(c, out));
      break;
    }
    size_t next_n = ph->cycle_count;
    for (size_t v = 0; v < n; ++v)
      if (ph->component[v] == CL_NONE) ph->component[v] = next_n++;
    DATAMUNGE_TRY(cl_reserve((void**)&c->history, &c->history_cap, c->history_count + 1, sizeof(cl_history)));
    {
      cl_history* h = &c->history[c->history_count];
      memset(h, 0, sizeof *h);
      ++c->history_count;
      h->root = root;
      h->incoming = (size_t*)cl_copy(ph->incoming_edges, n * sizeof(size_t));
      h->incoming_count = n;
      h->original_to_vertex = (size_t*)cl_copy(c->original_to_vertex, on * sizeof(size_t));
      if (!h->incoming || !h->original_to_vertex) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
    }
    DATAMUNGE_TRY(cl_count(&c->work->saved_vertex_entries, n));
    DATAMUNGE_TRY(cl_count(&c->work->saved_vertex_entries, on));
    for (size_t k = 0; k < m; ++k) {
      const cl_arc* e = &c->edges[k];
      DATAMUNGE_TRY(cl_visit(c, 1));
      const size_t u = ph->component[e->from], v = ph->component[e->to];
      long double weight = e->weight;
      if (u != v) DATAMUNGE_TRY(cl_add(e->weight, -ph->incoming_weights[e->to], &weight));
      cl_arc a = {u, v, weight, e->original_index};
      c->next[k] = a;
    }
    for (size_t v = 0; v < on; ++v) c->original_to_vertex[v] = ph->component[c->original_to_vertex[v]];
    root = ph->component[root];
    n = next_n;
    {
      cl_arc* t = c->edges;
      c->edges = c->next;
      c->next = t;
    }
    DATAMUNGE_TRY(cl_finish_phase(c, out));
  }
  for (size_t hi = c->history_count; hi-- > 0;) {
    const cl_history* h = &c->history[hi];
    memcpy(c->lower, h->incoming, h->incoming_count * sizeof(size_t));
    for (size_t s = 0; s < selected_count; ++s) {
      const size_t edge = c->selected[s];
      c->lower[h->original_to_vertex[input[edge].v]] = edge;
      DATAMUNGE_TRY(cl_count(&c->work->expansion_replacements, 1));
    }
    selected_count = 0;
    for (size_t v = 0; v < h->incoming_count; ++v)
      if (v != h->root) c->selected[selected_count++] = c->lower[v];
  }
  out->tree.parent = (size_t*)datamunge_alloc(on * sizeof(size_t));
  out->tree.incoming_edges = (size_t*)datamunge_alloc(on * sizeof(size_t));
  if (!out->tree.parent || !out->tree.incoming_edges) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
  out->tree.size = on;
  for (size_t v = 0; v < on; ++v) out->tree.parent[v] = out->tree.incoming_edges[v] = CL_NONE;
  out->tree.parent[oroot] = oroot;
  for (size_t s = 0; s < selected_count; ++s) {
    const size_t id = c->selected[s];
    out->tree.parent[input[id].v] = input[id].u;
    out->tree.incoming_edges[input[id].v] = id;
  }
  long double total = 0;
  for (size_t v = 0; v < on; ++v)
    if (v != oroot) DATAMUNGE_TRY(cl_add(total, (long double)input[out->tree.incoming_edges[v]].weight, &total));
  if (!isfinite(total) || fabsl(total) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "branching: total exceeds double range");
  out->tree.result.total_weight = (double)total;
  out->tree.result.exists = true;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chu_liu_edmonds_trace(size_t vertex_count, const cl_edge* directed_edges,
                                                            size_t edge_count, size_t root,
                                                            datamunge_algorithms_BranchingOptions options, int record,
                                                            datamunge_algorithms_BranchingTrace* out) {
  datamunge_algorithms_BranchingTrace t;
  memset(&t, 0, sizeof t);
  cl_ctx c;
  memset(&c, 0, sizeof c);
  c.options = options;
  c.record = record != 0;
  const datamunge_status st = cl_run(vertex_count, directed_edges, edge_count, root, &c, &t);
  datamunge_free(c.edges);
  datamunge_free(c.next);
  datamunge_free(c.original_to_vertex);
  datamunge_free(c.parent);
  datamunge_free(c.state);
  datamunge_free(c.position);
  datamunge_free(c.path);
  datamunge_free(c.selected);
  datamunge_free(c.lower);
  for (size_t i = 0; i < c.history_count; ++i) {
    datamunge_free(c.history[i].incoming);
    datamunge_free(c.history[i].original_to_vertex);
  }
  datamunge_free(c.history);
  cl_phase_free(&c.phase);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BranchingTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chu_liu_edmonds(size_t vertex_count, const cl_edge* directed_edges,
                                                      size_t edge_count, size_t root,
                                                      datamunge_algorithms_DirectedBranchingResult* out) {
  const datamunge_algorithms_BranchingOptions none = {0, 0};
  datamunge_algorithms_BranchingTrace t;
  DATAMUNGE_TRY(datamunge_algorithms_chu_liu_edmonds_trace(vertex_count, directed_edges, edge_count, root, none, 0, &t));
  *out = t.tree.result;
  datamunge_algorithms_BranchingTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rooted_cycle_edges(size_t k, double cycle_cost, double entry_cost,
                                                         cl_edge** out) {
  *out = NULL;
  if (k < 2 || !isfinite(cycle_cost) || !isfinite(entry_cost))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rooted cycle: invalid size or nonfinite cost");
  if (k == SIZE_MAX || k > (size_t)PTRDIFF_MAX / sizeof(cl_edge) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rooted cycle: edge/vertex count exceeds capacity");
  cl_edge* e = (cl_edge*)datamunge_alloc(2 * k * sizeof *e);
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, CL_OOM);
  for (size_t v = 1; v <= k; ++v) {
    e[v - 1].u = 0;
    e[v - 1].v = v;
    e[v - 1].weight = entry_cost;
  }
  for (size_t v = 1; v <= k; ++v) {
    e[k + v - 1].u = v;
    e[k + v - 1].v = v == k ? 1 : v + 1;
    e[k + v - 1].weight = cycle_cost;
  }
  *out = e;
  return DATAMUNGE_OK;
}
