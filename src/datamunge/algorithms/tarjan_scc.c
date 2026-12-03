/** @file tarjan_scc.c
 *  @brief Explicit-stack Tarjan traversal and low-link capture (C port of tarjan_scc.cpp). */
#include <datamunge/algorithms/tarjan_scc.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_TarjanSCCOptions datamunge_algorithms_TarjanSCCOptions_default(void) {
  datamunge_algorithms_TarjanSCCOptions o = {1000000, 20000000, 1000000};
  return o;
}

void datamunge_algorithms_TarjanSCCRun_free(datamunge_algorithms_TarjanSCCRun* run) {
  if (!run) return;
  datamunge_free(run->components);
  datamunge_free(run->discovery);
  datamunge_free(run->low);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

typedef struct Frame {
  int u;
  size_t i;
} Frame;

typedef struct State {
  datamunge_algorithms_TarjanSCCRun* r;
  char* onstack;
  int* stack;
  size_t active, cap, max_records;
  int timer, capture;
} State;

static datamunge_status record(State* s, const char* action, int u, int other) {
  datamunge_algorithms_TarjanSCCRun* r = s->r;
  datamunge_algorithms_TarjanSCCStep* t;
  if (!s->capture) return DATAMUNGE_OK;
  if (s->max_records && r->step_count >= s->max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tarjan SCC history");
  if (r->step_count == s->cap) {
    size_t cap = s->cap ? 2 * s->cap : 64;
    datamunge_algorithms_TarjanSCCStep* g =
        (datamunge_algorithms_TarjanSCCStep*)datamunge_realloc(r->steps, cap * sizeof *g);
    if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "Tarjan SCC: out of memory");
    r->steps = g;
    s->cap = cap;
  }
  t = &r->steps[r->step_count++];
  t->action = action;
  t->vertex = u;
  t->other = other;
  t->discovery = r->discovery[u];
  t->low = r->low[u];
  t->component = r->components[u];
  t->active = s->active;
  return DATAMUNGE_OK;
}

static datamunge_status discover(State* s, int u) {
  s->r->discovery[u] = s->r->low[u] = s->timer++;
  ++s->r->discoveries;
  s->stack[s->active++] = u;
  s->onstack[u] = 1;
  return record(s, "discover", u, -1);
}

static datamunge_status execute(int n, datamunge_algorithms_TarjanSCCAdjacency adj,
                                const datamunge_algorithms_TarjanSCCOptions* options, int capture,
                                datamunge_algorithms_TarjanSCCRun* out) {
  datamunge_algorithms_TarjanSCCOptions o = options ? *options : datamunge_algorithms_TarjanSCCOptions_default();
  datamunge_algorithms_TarjanSCCRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t edges = 0, i, nn, calls;
  int root, component = 0;
  Frame* call = NULL;
  State s;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  memset(&s, 0, sizeof s);
  if (n < 0 || adj.count != (size_t)n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tarjan SCC rows");
  nn = (size_t)n;
  if (o.max_vertices && nn > o.max_vertices) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tarjan SCC vertices");
  for (i = 0; i < nn; ++i) {
    size_t j;
    if (adj.sizes[i] > SIZE_MAX - edges) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tarjan SCC edge capacity");
    edges += adj.sizes[i];
    for (j = 0; j < adj.sizes[i]; ++j)
      if (adj.rows[i][j] < 0 || adj.rows[i][j] >= n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tarjan SCC neighbor");
  }
  if (o.max_edges && edges > o.max_edges) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Tarjan SCC edges");
  r.discovery = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  r.low = (int*)datamunge_calloc(nn ? nn : 1, sizeof(int));
  r.components = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  s.onstack = (char*)datamunge_calloc(nn ? nn : 1, 1);
  s.stack = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  call = (Frame*)datamunge_alloc((nn ? nn : 1) * sizeof(Frame));
  if (!r.discovery || !r.low || !r.components || !s.onstack || !s.stack || !call) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Tarjan SCC: out of memory");
    goto fail;
  }
  r.vertex_count = nn;
  for (i = 0; i < nn; ++i) r.discovery[i] = r.components[i] = -1;
  s.r = &r;
  s.max_records = o.max_records;
  s.capture = capture;
  for (root = 0; root < n; ++root) {
    if (r.discovery[root] != -1) continue;
    call[0].u = root;
    call[0].i = 0;
    calls = 1;
    if ((st = discover(&s, root)) != DATAMUNGE_OK) goto fail;
    if (r.peak_frames < calls) r.peak_frames = calls;
    while (calls) {
      int u = call[calls - 1].u;
      size_t* pi = &call[calls - 1].i;
      if (*pi < adj.sizes[u]) {
        int v = adj.rows[u][(*pi)++];
        ++r.edge_visits;
        if ((st = record(&s, "edge", u, v)) != DATAMUNGE_OK) goto fail;
        if (r.discovery[v] == -1) {
          if ((st = discover(&s, v)) != DATAMUNGE_OK) goto fail;
          call[calls].u = v;
          call[calls].i = 0;
          ++calls;
          if (r.peak_frames < calls) r.peak_frames = calls;
        } else if (s.onstack[v]) {
          if (r.discovery[v] < r.low[u]) r.low[u] = r.discovery[v];
          ++r.active_edge_updates;
          if ((st = record(&s, "back-edge", u, v)) != DATAMUNGE_OK) goto fail;
        }
      } else {
        if (r.low[u] == r.discovery[u]) {
          for (;;) {
            int w = s.stack[--s.active];
            s.onstack[w] = 0;
            r.components[w] = component;
            if ((st = record(&s, "pop", w, -1)) != DATAMUNGE_OK) goto fail;
            if (w == u) break;
          }
          ++component;
          ++r.component_count;
        }
        if ((st = record(&s, "finish", u, -1)) != DATAMUNGE_OK) goto fail;
        --calls;
        if (calls) {
          int parent = call[calls - 1].u;
          if (r.low[u] < r.low[parent]) r.low[parent] = r.low[u];
          ++r.child_propagations;
          if ((st = record(&s, "propagate", parent, u)) != DATAMUNGE_OK) goto fail;
        }
      }
    }
  }
  datamunge_free(s.onstack);
  datamunge_free(s.stack);
  datamunge_free(call);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(s.onstack);
  datamunge_free(s.stack);
  datamunge_free(call);
  datamunge_algorithms_TarjanSCCRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_tarjan_scc_run(int n, datamunge_algorithms_TarjanSCCAdjacency adj,
                                                     const datamunge_algorithms_TarjanSCCOptions* options,
                                                     datamunge_algorithms_TarjanSCCRun* out) {
  return execute(n, adj, options, 0, out);
}

datamunge_status datamunge_algorithms_tarjan_scc_trace(int n, datamunge_algorithms_TarjanSCCAdjacency adj,
                                                       const datamunge_algorithms_TarjanSCCOptions* options,
                                                       datamunge_algorithms_TarjanSCCRun* out) {
  return execute(n, adj, options, 1, out);
}
