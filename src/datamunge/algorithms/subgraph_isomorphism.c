/** @file subgraph_isomorphism.c
 *  @brief Degree/assigned-edge backtracking subgraph search (C port of subgraph_isomorphism.cpp). */
#include <datamunge/algorithms/subgraph_isomorphism.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_SubgraphOptions datamunge_algorithms_SubgraphOptions_default(void) {
  datamunge_algorithms_SubgraphOptions o = {1000000, 512, 20000000, 1000000};
  return o;
}

void datamunge_algorithms_SubgraphRun_free(datamunge_algorithms_SubgraphRun* r) {
  if (!r) return;
  datamunge_free(r->mapping);
  datamunge_free(r->target_matched);
  datamunge_free(r->pattern_degrees);
  datamunge_free(r->target_degrees);
  datamunge_free(r->pattern_matrix);
  datamunge_free(r->target_matrix);
  datamunge_free(r->steps);
  datamunge_free(r->step_mappings);
  memset(r, 0, sizeof *r);
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "subgraph: out of memory"); }

static datamunge_status validate(int n, datamunge_algorithms_SubgraphAdjacency adj) {
  size_t u, k;
  if (n < 0 || adj.count != (size_t)n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgraph: complete rows");
  for (u = 0; u < adj.count; ++u)
    for (k = 0; k < adj.sizes[u]; ++k)
      if (adj.rows[u][k] < 0 || adj.rows[u][k] >= n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgraph: endpoint");
  return DATAMUNGE_OK;
}

/* Symmetric zero/one matrix without loops, and its row sums. */
static datamunge_status matrix(datamunge_algorithms_SubgraphAdjacency adj, char** m_out, int** deg_out) {
  size_t n = adj.count, u, k;
  char* m = (char*)datamunge_calloc(n * n != 0 ? n * n : 1, 1);
  int* deg = (int*)datamunge_calloc(n ? n : 1, sizeof(int));
  *m_out = m;
  *deg_out = deg;
  if (!m || !deg) return nomem();
  for (u = 0; u < n; ++u)
    for (k = 0; k < adj.sizes[u]; ++k) {
      size_t v = (size_t)adj.rows[u][k];
      if (v != u) m[u * n + v] = m[v * n + u] = 1;
    }
  for (u = 0; u < n; ++u)
    for (k = 0; k < n; ++k) deg[u] += m[u * n + k];
  return DATAMUNGE_OK;
}

typedef struct State {
  const datamunge_algorithms_SubgraphOptions* o;
  datamunge_algorithms_SubgraphRun* r;
  const char* p;
  const char* g;
  size_t a, b;
  int* mapping;
  char* used;
  int capture;
  size_t retained, step_cap;
} State;

static datamunge_status count(size_t* counter) {
  if (*counter == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: counter capacity");
  ++*counter;
  return DATAMUNGE_OK;
}

static datamunge_status record(State* s, size_t depth, int target, const char* action) {
  datamunge_algorithms_SubgraphRun* r = s->r;
  datamunge_algorithms_SubgraphStep st;
  size_t n = s->a;
  if (!s->capture) return DATAMUNGE_OK;
  if (n == SIZE_MAX || s->retained > SIZE_MAX - n - 1)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: history capacity");
  s->retained += n + 1;
  if (s->o->max_history_values && s->retained > s->o->max_history_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: history");
  if (r->step_count == s->step_cap) {
    size_t cap = s->step_cap ? 2 * s->step_cap : 16;
    datamunge_algorithms_SubgraphStep* grown =
        (datamunge_algorithms_SubgraphStep*)datamunge_realloc(r->steps, cap * sizeof *grown);
    int* maps;
    if (!grown) return nomem();
    r->steps = grown;
    maps = (int*)datamunge_realloc(r->step_mappings, (cap * n != 0 ? cap * n : 1) * sizeof(int));
    if (!maps) return nomem();
    r->step_mappings = maps;
    s->step_cap = cap;
  }
  st.depth = depth;
  st.target = target;
  st.action = action;
  st.mapping = NULL;
  if (n) memcpy(r->step_mappings + r->step_count * n, s->mapping, n * sizeof(int));
  r->steps[r->step_count++] = st;
  return DATAMUNGE_OK;
}

static datamunge_status search(State* s, size_t depth, int* found) {
  datamunge_algorithms_SubgraphRun* r = s->r;
  size_t v, w;
  *found = 0;
  if (depth == s->a) {
    DATAMUNGE_TRY(record(s, depth, -1, "success"));
    *found = 1;
    return DATAMUNGE_OK;
  }
  for (v = 0; v < s->b; ++v) {
    int ok = 1;
    if (s->o->max_candidate_trials && r->candidate_trials >= s->o->max_candidate_trials)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: candidate policy");
    DATAMUNGE_TRY(count(&r->candidate_trials));
    if (s->used[v]) {
      DATAMUNGE_TRY(count(&r->used_prunes));
      DATAMUNGE_TRY(record(s, depth, (int)v, "used-prune"));
      continue;
    }
    if (r->target_degrees[v] < r->pattern_degrees[depth]) {
      DATAMUNGE_TRY(count(&r->degree_prunes));
      DATAMUNGE_TRY(record(s, depth, (int)v, "degree-prune"));
      continue;
    }
    for (w = 0; w < depth; ++w) {
      DATAMUNGE_TRY(count(&r->assigned_pair_visits));
      if (s->p[depth * s->a + w]) {
        DATAMUNGE_TRY(count(&r->required_edge_tests));
        if (!s->g[v * s->b + (size_t)s->mapping[w]]) {
          ok = 0;
          break;
        }
      }
    }
    if (!ok) {
      DATAMUNGE_TRY(count(&r->adjacency_prunes));
      DATAMUNGE_TRY(record(s, depth, (int)v, "edge-prune"));
      continue;
    }
    s->mapping[depth] = (int)v;
    s->used[v] = 1;
    DATAMUNGE_TRY(count(&r->assignments));
    DATAMUNGE_TRY(record(s, depth, (int)v, "assign"));
    DATAMUNGE_TRY(search(s, depth + 1, found));
    if (*found) return DATAMUNGE_OK;
    s->used[v] = 0;
    s->mapping[depth] = -1;
    DATAMUNGE_TRY(count(&r->backtracks));
    DATAMUNGE_TRY(record(s, depth, (int)v, "backtrack"));
  }
  return DATAMUNGE_OK;
}

static datamunge_status run(int np, datamunge_algorithms_SubgraphAdjacency p, int ng,
                            datamunge_algorithms_SubgraphAdjacency g, const datamunge_algorithms_SubgraphOptions* options,
                            int capture, datamunge_algorithms_SubgraphRun* out) {
  datamunge_algorithms_SubgraphOptions o = options ? *options : datamunge_algorithms_SubgraphOptions_default();
  datamunge_algorithms_SubgraphRun r;
  datamunge_status st = DATAMUNGE_OK;
  State s;
  size_t a, b, cells, i;
  char *pm = NULL, *gm = NULL;
  int found = 0;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  memset(&s, 0, sizeof s);
  DATAMUNGE_TRY(validate(np, p));
  DATAMUNGE_TRY(validate(ng, g));
  a = (size_t)np;
  b = (size_t)ng;
  if (a > 1024 || (o.max_pattern_vertices && a > o.max_pattern_vertices) || (a && a > SIZE_MAX / a) ||
      (b && b > SIZE_MAX / b) || a * a > SIZE_MAX - b * b)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: complete geometry/depth");
  cells = a * a + b * b;
  if (o.max_matrix_cells && cells > o.max_matrix_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: matrix policy");
  r.target_count = b;
  r.target_matched = (bool*)datamunge_calloc(b ? b : 1, sizeof(bool));
  if (!r.target_matched) return nomem();
  if (np > ng) {
    *out = r;
    return DATAMUNGE_OK;
  }
  if ((st = matrix(p, &pm, &r.pattern_degrees)) != DATAMUNGE_OK) goto done;
  r.pattern_degree_count = a;
  if ((st = matrix(g, &gm, &r.target_degrees)) != DATAMUNGE_OK) goto done;
  r.target_degree_count = b;
  s.o = &o;
  s.r = &r;
  s.p = pm;
  s.g = gm;
  s.a = a;
  s.b = b;
  s.capture = capture;
  s.mapping = (int*)datamunge_alloc((a ? a : 1) * sizeof(int));
  s.used = (char*)datamunge_calloc(b ? b : 1, 1);
  if (!s.mapping || !s.used) {
    st = nomem();
    goto done;
  }
  for (i = 0; i < a; ++i) s.mapping[i] = -1;
  if (capture) {
    if (cells > SIZE_MAX - a || cells + a > SIZE_MAX - b) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: capture capacity");
      goto done;
    }
    s.retained = cells + a + b;
    if (o.max_history_values && s.retained > o.max_history_values) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: capture matrices");
      goto done;
    }
    r.pattern_matrix = pm;
    r.pattern_order = a;
    r.target_matrix = gm;
    r.target_order = b;
    pm = gm = NULL;
  }
  if ((st = search(&s, 0, &found)) != DATAMUNGE_OK) goto done;
  r.found = found != 0;
  if (r.found) {
    r.mapping = s.mapping;
    r.mapping_size = a;
    s.mapping = NULL;
    for (i = 0; i < a; ++i) r.target_matched[r.mapping[i]] = true;
  }
  for (i = 0; i < r.step_count; ++i) r.steps[i].mapping = r.step_mappings + i * a;
done:
  datamunge_free(pm);
  datamunge_free(gm);
  datamunge_free(s.mapping);
  datamunge_free(s.used);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SubgraphRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_subgraph_isomorphism_run(int np, datamunge_algorithms_SubgraphAdjacency pattern,
                                                               int ng, datamunge_algorithms_SubgraphAdjacency target,
                                                               const datamunge_algorithms_SubgraphOptions* options,
                                                               datamunge_algorithms_SubgraphRun* out) {
  return run(np, pattern, ng, target, options, 0, out);
}

datamunge_status datamunge_algorithms_subgraph_isomorphism_trace(int np, datamunge_algorithms_SubgraphAdjacency pattern,
                                                                 int ng, datamunge_algorithms_SubgraphAdjacency target,
                                                                 const datamunge_algorithms_SubgraphOptions* options,
                                                                 datamunge_algorithms_SubgraphRun* out) {
  return run(np, pattern, ng, target, options, 1, out);
}

datamunge_status datamunge_algorithms_subgraph_cycle_graph(size_t n, int** out) {
  size_t i;
  int* g;
  *out = NULL;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "subgraph: cycle order");
  if (n > 100000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subgraph: cycle count");
  g = (int*)datamunge_alloc(2 * n * sizeof(int));
  if (!g) return nomem();
  for (i = 0; i < n; ++i) {
    g[2 * i] = (int)((i + n - 1) % n);
    g[2 * i + 1] = (int)((i + 1) % n);
  }
  *out = g;
  return DATAMUNGE_OK;
}
