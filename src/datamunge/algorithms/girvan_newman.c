/** @file girvan_newman.c
 *  @brief Canonical edges, CSR adjacency, BFS components, all-source Brandes accumulation with
 *         optional primitive records, batch cuts, modularity and graph generators.
 */
#include <datamunge/algorithms/girvan_newman.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_NetworkEdge gn_edge;
typedef datamunge_algorithms_GirvanNewmanEvent gn_event;
typedef datamunge_algorithms_GirvanNewmanWork gn_work;

/** @brief Sizes of the C++ event and edge (for vector::max_size()). */
#define GN_CXX_EVENT_SIZE 128
#define GN_CXX_EDGE_SIZE 16

static datamunge_status gn_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "girvan_newman: out of memory"); }

static void* gn_array(size_t count, size_t size) {
  if (count > SIZE_MAX / size) return NULL;
  return datamunge_alloc((count ? count : 1) * size);
}

static datamunge_status gn_add(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "girvan_newman: work capacity");
  *value += amount;
  return DATAMUNGE_OK;
}

static datamunge_status gn_finite(double value) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "girvan_newman: nonfinite path/dependency/score");
  return DATAMUNGE_OK;
}

/* ---- event capture ---- */

typedef struct gn_sink {
  gn_event* events;
  size_t count, alloc, cap;
} gn_sink;

static datamunge_status gn_emit(gn_sink* s, const gn_event* e) {
  if (!s) return DATAMUNGE_OK;
  if ((s->cap && s->count >= s->cap) || s->count == (size_t)PTRDIFF_MAX / GN_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "girvan_newman: complete event quota/capacity");
  if (s->count == s->alloc) {
    const size_t next = s->alloc ? s->alloc * 2 : 64;
    gn_event* p = (gn_event*)datamunge_realloc(s->events, next * sizeof(gn_event));
    if (!p) return gn_oom();
    s->events = p;
    s->alloc = next;
  }
  s->events[s->count++] = *e;
  return DATAMUNGE_OK;
}

/** @brief A default record (distance -1, everything else zero). */
static gn_event gn_event_of(datamunge_algorithms_GirvanNewmanEventKind kind) {
  gn_event e;
  memset(&e, 0, sizeof e);
  e.kind = kind;
  e.distance = -1;
  return e;
}

/* ---- validation and canonical edges ---- */

static datamunge_status gn_validate_graph(size_t n, const gn_edge* edges, size_t m) {
  for (size_t i = 0; i < m; ++i)
    if (edges[i].first >= n || edges[i].second >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network analysis: endpoint out of range");
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "girvan_newman: distance id capacity");
  return DATAMUNGE_OK;
}

static datamunge_status gn_validate_target(size_t n, size_t target) {
  if (target == 0 || target > (n < 1 ? 1 : n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "girvan_newman: invalid target community count");
  return DATAMUNGE_OK;
}

static int gn_less(gn_edge a, gn_edge b) {
  return a.first < b.first || (a.first == b.first && a.second < b.second);
}

static int gn_compare(const void* pa, const void* pb) {
  const gn_edge a = *(const gn_edge*)pa, b = *(const gn_edge*)pb;
  return gn_less(a, b) ? -1 : gn_less(b, a) ? 1 : 0;
}

static gn_edge gn_minmax(size_t u, size_t v) {
  gn_edge e;
  e.first = v < u ? v : u;
  e.second = v < u ? u : v;
  return e;
}

/** @brief Sorted unique non-loop ordered pairs in *active (library-allocated). */
static datamunge_status gn_prepare(const gn_edge* edges, size_t m, gn_sink* sink, gn_edge** active, size_t* count) {
  gn_edge* a = (gn_edge*)gn_array(m, sizeof(gn_edge));
  if (!a) return gn_oom();
  size_t k = 0;
  for (size_t i = 0; i < m; ++i)
    if (edges[i].first != edges[i].second) a[k++] = gn_minmax(edges[i].first, edges[i].second);
  if (k) qsort(a, k, sizeof(gn_edge), gn_compare);
  size_t w = 0;
  for (size_t i = 0; i < k; ++i)
    if (!w || gn_compare(&a[w - 1], &a[i]) != 0) a[w++] = a[i];
  k = w;
  *active = a;
  *count = k;
  gn_event e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_CANONICAL);
  e.count = k;
  DATAMUNGE_TRY(gn_emit(sink, &e));
  for (size_t i = 0; i < k; ++i) {
    e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_EDGE);
    e.index = i;
    e.u = a[i].first;
    e.v = a[i].second;
    DATAMUNGE_TRY(gn_emit(sink, &e));
  }
  return DATAMUNGE_OK;
}

/* ---- working storage ---- */

typedef struct gn_space {
  size_t n;
  size_t *off, *adj, *cursor;     /* CSR adjacency (n + 1, 2m, n) */
  size_t *members, *group_off;    /* components (n, n + 1) */
  unsigned char* seen;            /* n */
  int* dist;                      /* n */
  double *paths, *dependency;     /* n */
  size_t *order, *pred_count;     /* n */
  size_t* pred;                   /* 2m, indexed by off */
  double* score;                  /* m */
} gn_space;

static void gn_space_free(gn_space* s) {
  datamunge_free(s->off);
  datamunge_free(s->adj);
  datamunge_free(s->cursor);
  datamunge_free(s->members);
  datamunge_free(s->group_off);
  datamunge_free(s->seen);
  datamunge_free(s->dist);
  datamunge_free(s->paths);
  datamunge_free(s->dependency);
  datamunge_free(s->order);
  datamunge_free(s->pred_count);
  datamunge_free(s->pred);
  datamunge_free(s->score);
  memset(s, 0, sizeof *s);
}

static datamunge_status gn_space_init(gn_space* s, size_t n, size_t m) {
  memset(s, 0, sizeof *s);
  s->n = n;
  s->off = (size_t*)gn_array(n + 1, sizeof(size_t));
  s->adj = (size_t*)gn_array(2 * m, sizeof(size_t));
  s->cursor = (size_t*)gn_array(n, sizeof(size_t));
  s->members = (size_t*)gn_array(n, sizeof(size_t));
  s->group_off = (size_t*)gn_array(n + 1, sizeof(size_t));
  s->seen = (unsigned char*)gn_array(n, 1);
  s->dist = (int*)gn_array(n, sizeof(int));
  s->paths = (double*)gn_array(n, sizeof(double));
  s->dependency = (double*)gn_array(n, sizeof(double));
  s->order = (size_t*)gn_array(n, sizeof(size_t));
  s->pred_count = (size_t*)gn_array(n, sizeof(size_t));
  s->pred = (size_t*)gn_array(2 * m, sizeof(size_t));
  s->score = (double*)gn_array(m, sizeof(double));
  if (!s->off || !s->adj || !s->cursor || !s->members || !s->group_off || !s->seen || !s->dist || !s->paths ||
      !s->dependency || !s->order || !s->pred_count || !s->pred || !s->score) {
    gn_space_free(s);
    return gn_oom();
  }
  return DATAMUNGE_OK;
}

/** @brief CSR adjacency with neighbours in canonical edge order (u gets v, then v gets u). */
static void gn_adjacency(gn_space* s, const gn_edge* active, size_t k) {
  const size_t n = s->n;
  memset(s->off, 0, (n + 1) * sizeof(size_t));
  for (size_t i = 0; i < k; ++i) {
    ++s->off[active[i].first + 1];
    ++s->off[active[i].second + 1];
  }
  for (size_t v = 0; v < n; ++v) s->off[v + 1] += s->off[v];
  for (size_t v = 0; v < n; ++v) s->cursor[v] = s->off[v];
  for (size_t i = 0; i < k; ++i) {
    s->adj[s->cursor[active[i].first]++] = active[i].second;
    s->adj[s->cursor[active[i].second]++] = active[i].first;
  }
}

/** @brief BFS components into members/group_off; members doubles as the FIFO queue. */
static datamunge_status gn_components(gn_space* s, gn_work* work, size_t* group_count) {
  DATAMUNGE_TRY(gn_add(&work->component_passes, 1));
  const size_t n = s->n;
  if (n) memset(s->seen, 0, n);
  size_t tail = 0, groups = 0;
  s->group_off[0] = 0;
  for (size_t root = 0; root < n; ++root)
    if (!s->seen[root]) {
      size_t head = tail;
      s->members[tail++] = root;
      s->seen[root] = 1;
      while (head < tail) {
        const size_t u = s->members[head++];
        DATAMUNGE_TRY(gn_add(&work->component_vertices, 1));
        for (size_t j = s->off[u]; j < s->off[u + 1]; ++j) {
          const size_t v = s->adj[j];
          DATAMUNGE_TRY(gn_add(&work->component_neighbor_checks, 1));
          if (!s->seen[v]) {
            s->seen[v] = 1;
            s->members[tail++] = v;
          }
        }
      }
      s->group_off[++groups] = tail;
    }
  *group_count = groups;
  return DATAMUNGE_OK;
}

static datamunge_status gn_component_records(const gn_space* s, size_t groups, size_t round, gn_sink* sink) {
  if (!sink) return DATAMUNGE_OK;
  gn_event e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_COMPONENTS);
  e.round = round;
  e.count = groups;
  DATAMUNGE_TRY(gn_emit(sink, &e));
  for (size_t i = 0; i < groups; ++i) {
    e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_COMPONENT);
    e.round = round;
    e.index = i;
    e.count = s->group_off[i + 1] - s->group_off[i];
    DATAMUNGE_TRY(gn_emit(sink, &e));
    for (size_t j = s->group_off[i]; j < s->group_off[i + 1]; ++j) {
      e.kind = DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_VERTEX;
      e.u = s->members[j];
      DATAMUNGE_TRY(gn_emit(sink, &e));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Position of @p edge in @p active by the standard lower-bound halving, counting comparisons. */
static datamunge_status gn_lower_bound(const gn_edge* active, size_t k, gn_edge edge, gn_work* work, size_t* out) {
  size_t first = 0, len = k;
  while (len > 0) {
    const size_t half = len >> 1, middle = first + half;
    DATAMUNGE_TRY(gn_add(&work->edge_search_comparisons, 1));
    if (gn_less(active[middle], edge)) {
      first = middle + 1;
      len = len - half - 1;
    } else {
      len = half;
    }
  }
  *out = first;
  return DATAMUNGE_OK;
}

/** @brief All-source Brandes edge accumulation into s->score[0..k). */
static datamunge_status gn_brandes(gn_space* s, const gn_edge* active, size_t k, gn_work* work, double* max_paths,
                                   bool* integer_guarantee, size_t round, gn_sink* sink) {
  const size_t n = s->n;
  double* score = s->score;
  if (k) memset(score, 0, k * sizeof(double));
  if (!k) return DATAMUNGE_OK;
  for (size_t source = 0; source < n; ++source) {
    for (size_t v = 0; v < n; ++v) {
      s->dist[v] = -1;
      s->paths[v] = 0;
      s->dependency[v] = 0;
      s->pred_count[v] = 0;
    }
    size_t head = 0, tail = 0;
    s->dist[source] = 0;
    s->paths[source] = 1;
    s->order[tail++] = source;
    DATAMUNGE_TRY(gn_add(&work->source_initializations, 1));
    DATAMUNGE_TRY(gn_add(&work->source_slots, n));
    if (*max_paths < 1.) *max_paths = 1.;
    gn_event e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_SOURCE);
    e.round = round;
    e.source = source;
    DATAMUNGE_TRY(gn_emit(sink, &e));
    while (head < tail) {
      const size_t u = s->order[head++];
      DATAMUNGE_TRY(gn_add(&work->bfs_pops, 1));
      e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_POP);
      e.round = round;
      e.source = source;
      e.u = u;
      e.distance = s->dist[u];
      e.paths_u = s->paths[u];
      DATAMUNGE_TRY(gn_emit(sink, &e));
      for (size_t j = s->off[u]; j < s->off[u + 1]; ++j) {
        const size_t v = s->adj[j];
        DATAMUNGE_TRY(gn_add(&work->neighbor_checks, 1));
        e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_SCAN);
        e.round = round;
        e.source = source;
        e.u = u;
        e.v = v;
        e.distance = s->dist[v];
        e.paths_v = s->paths[v];
        DATAMUNGE_TRY(gn_emit(sink, &e));
        if (s->dist[v] < 0) {
          s->dist[v] = s->dist[u] + 1;
          s->order[tail++] = v;
          DATAMUNGE_TRY(gn_add(&work->discoveries, 1));
          e.kind = DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_DISCOVER;
          e.distance = s->dist[v];
          DATAMUNGE_TRY(gn_emit(sink, &e));
        }
        if (s->dist[v] == s->dist[u] + 1) {
          /* While certified, operands are exact nonnegative integers <= 2^53; check before rounding. */
          if (*integer_guarantee && s->paths[u] > 9007199254740992.0 - s->paths[v]) *integer_guarantee = false;
          s->paths[v] += s->paths[u];
          DATAMUNGE_TRY(gn_finite(s->paths[v]));
          if (*max_paths < s->paths[v]) *max_paths = s->paths[v];
          s->pred[s->off[v] + s->pred_count[v]++] = u;
          DATAMUNGE_TRY(gn_add(&work->path_updates, 1));
          e.kind = DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_PATH;
          e.paths_u = s->paths[u];
          e.paths_v = s->paths[v];
          DATAMUNGE_TRY(gn_emit(sink, &e));
        }
      }
    }
    for (size_t idx = tail; idx-- > 0;) {
      const size_t v = s->order[idx];
      for (size_t j = 0; j < s->pred_count[v]; ++j) {
        const size_t u = s->pred[s->off[v] + j];
        const double contribution = (s->paths[u] / s->paths[v]) * (1 + s->dependency[v]);
        DATAMUNGE_TRY(gn_finite(contribution));
        s->dependency[u] += contribution;
        DATAMUNGE_TRY(gn_finite(s->dependency[u]));
        size_t index = 0;
        DATAMUNGE_TRY(gn_lower_bound(active, k, gn_minmax(u, v), work, &index));
        score[index] += contribution;
        DATAMUNGE_TRY(gn_finite(score[index]));
        DATAMUNGE_TRY(gn_add(&work->dependency_updates, 1));
        e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_DEPENDENCY);
        e.round = round;
        e.source = source;
        e.u = u;
        e.v = v;
        e.paths_u = s->paths[u];
        e.paths_v = s->paths[v];
        e.dependency_v = s->dependency[v];
        e.contribution = contribution;
        e.dependency_u = s->dependency[u];
        e.index = index;
        e.score = score[index];
        DATAMUNGE_TRY(gn_emit(sink, &e));
      }
    }
  }
  for (size_t i = 0; i < k; ++i) {
    DATAMUNGE_TRY(gn_add(&work->edge_scores, 1));
    gn_event e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_EDGE_SCORE);
    e.round = round;
    e.index = i;
    e.score = score[i];
    DATAMUNGE_TRY(gn_emit(sink, &e));
  }
  return DATAMUNGE_OK;
}

/* ---- Girvan-Newman ---- */

static datamunge_status gn_run_body(size_t n, const gn_edge* edges, size_t m, size_t target, gn_sink* sink,
                                    gn_edge** active, gn_space* s, datamunge_algorithms_GirvanNewmanRun* out) {
  out->work.input_edges = m;
  size_t k = 0;
  DATAMUNGE_TRY(gn_prepare(edges, m, sink, active, &k));
  DATAMUNGE_TRY(gn_space_init(s, n, k));
  gn_edge* a = *active;
  for (;;) {
    const size_t round = out->work.rounds;
    gn_event e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_ROUND);
    e.round = round;
    e.count = k;
    DATAMUNGE_TRY(gn_emit(sink, &e));
    gn_adjacency(s, a, k);
    size_t groups = 0;
    DATAMUNGE_TRY(gn_components(s, &out->work, &groups));
    DATAMUNGE_TRY(gn_component_records(s, groups, round, sink));
    if (groups >= target || k == 0) {
      e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_STOP);
      e.round = round;
      e.count = groups;
      DATAMUNGE_TRY(gn_emit(sink, &e));
      out->members = s->members;
      out->offsets = s->group_off;
      out->group_count = groups;
      s->members = NULL;
      s->group_off = NULL;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(gn_brandes(s, a, k, &out->work, &out->max_paths, &out->path_counts_integer_guaranteed, round, sink));
    DATAMUNGE_TRY(gn_add(&out->work.rounds, 1));
    double maximum = s->score[0];
    for (size_t i = 1; i < k; ++i)
      if (maximum < s->score[i]) maximum = s->score[i];
    DATAMUNGE_TRY(gn_finite(maximum));
    e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_MAXIMUM);
    e.round = round;
    e.maximum = maximum;
    DATAMUNGE_TRY(gn_emit(sink, &e));
    size_t kept = 0;
    for (size_t i = 0; i < k; ++i) {
      const bool keep = s->score[i] < maximum - 1e-12;
      DATAMUNGE_TRY(gn_add(&out->work.edge_decisions, 1));
      e = gn_event_of(DATAMUNGE_ALGORITHMS_GIRVAN_NEWMAN_KEEP);
      e.round = round;
      e.index = i;
      e.accepted = keep;
      DATAMUNGE_TRY(gn_emit(sink, &e));
      if (keep) a[kept++] = a[i];
      else
        DATAMUNGE_TRY(gn_add(&out->work.removed_edges, 1));
    }
    k = kept;
  }
}

static datamunge_status gn_run(size_t n, const gn_edge* edges, size_t m, size_t target, gn_sink* sink,
                               datamunge_algorithms_GirvanNewmanRun* out) {
  memset(out, 0, sizeof *out);
  out->path_counts_integer_guaranteed = true;
  gn_edge* active = NULL;
  gn_space s;
  memset(&s, 0, sizeof s);
  const datamunge_status st = gn_run_body(n, edges, m, target, sink, &active, &s, out);
  datamunge_free(active);
  gn_space_free(&s);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GirvanNewmanRun_free(out);
  return st;
}

static datamunge_status gn_betweenness(size_t n, const gn_edge* edges, size_t m, gn_sink* sink,
                                       datamunge_algorithms_EdgeBetweenness* out) {
  memset(out, 0, sizeof *out);
  out->path_counts_integer_guaranteed = true;
  out->work.input_edges = m;
  size_t k = 0;
  gn_space s;
  memset(&s, 0, sizeof s);
  datamunge_status st = gn_prepare(edges, m, sink, &out->edges, &k);
  out->edge_count = k;
  if (st == DATAMUNGE_OK) st = gn_space_init(&s, n, k);
  if (st == DATAMUNGE_OK) {
    gn_adjacency(&s, out->edges, k);
    st = gn_brandes(&s, out->edges, k, &out->work, &out->max_paths, &out->path_counts_integer_guaranteed, 0, sink);
  }
  if (st == DATAMUNGE_OK) {
    out->raw_scores = s.score;
    s.score = NULL;
    out->scores = (double*)gn_array(k, sizeof(double));
    if (!out->scores) st = gn_oom();
    else
      for (size_t i = 0; i < k; ++i) out->scores[i] = out->raw_scores[i] / 2;
  }
  gn_space_free(&s);
  if (st != DATAMUNGE_OK) datamunge_algorithms_EdgeBetweenness_free(out);
  return st;
}

void datamunge_algorithms_NetworkGraph_free(datamunge_algorithms_NetworkGraph* g) {
  if (!g) return;
  datamunge_free(g->edges);
  memset(g, 0, sizeof *g);
}

void datamunge_algorithms_EdgeBetweenness_free(datamunge_algorithms_EdgeBetweenness* b) {
  if (!b) return;
  datamunge_free(b->edges);
  datamunge_free(b->raw_scores);
  datamunge_free(b->scores);
  memset(b, 0, sizeof *b);
}

void datamunge_algorithms_GirvanNewmanRun_free(datamunge_algorithms_GirvanNewmanRun* r) {
  if (!r) return;
  datamunge_free(r->members);
  datamunge_free(r->offsets);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_GirvanNewmanTrace_free(datamunge_algorithms_GirvanNewmanTrace* t) {
  if (!t) return;
  datamunge_algorithms_GirvanNewmanRun_free(&t->run);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_EdgeBetweennessTrace_free(datamunge_algorithms_EdgeBetweennessTrace* t) {
  if (!t) return;
  datamunge_algorithms_EdgeBetweenness_free(&t->result);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_edge_betweenness(size_t n, const gn_edge* edges, size_t m,
                                                       datamunge_algorithms_EdgeBetweenness* out) {
  DATAMUNGE_TRY(gn_validate_graph(n, edges, m));
  datamunge_algorithms_EdgeBetweenness b;
  DATAMUNGE_TRY(gn_betweenness(n, edges, m, NULL, &b));
  *out = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_edge_betweenness_trace(size_t n, const gn_edge* edges, size_t m,
                                                             size_t max_records,
                                                             datamunge_algorithms_EdgeBetweennessTrace* out) {
  DATAMUNGE_TRY(gn_validate_graph(n, edges, m));
  gn_sink sink = {NULL, 0, 0, max_records};
  datamunge_algorithms_EdgeBetweennessTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = gn_betweenness(n, edges, m, &sink, &t.result);
  if (st != DATAMUNGE_OK) {
    datamunge_free(sink.events);
    return st;
  }
  t.events = sink.events;
  t.event_count = sink.count;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_girvan_newman_run(size_t n, const gn_edge* edges, size_t m, size_t target,
                                                        datamunge_algorithms_GirvanNewmanRun* out) {
  DATAMUNGE_TRY(gn_validate_graph(n, edges, m));
  DATAMUNGE_TRY(gn_validate_target(n, target));
  datamunge_algorithms_GirvanNewmanRun r;
  DATAMUNGE_TRY(gn_run(n, edges, m, target, NULL, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_girvan_newman_trace(size_t n, const gn_edge* edges, size_t m, size_t target,
                                                          size_t max_records,
                                                          datamunge_algorithms_GirvanNewmanTrace* out) {
  DATAMUNGE_TRY(gn_validate_graph(n, edges, m));
  DATAMUNGE_TRY(gn_validate_target(n, target));
  gn_sink sink = {NULL, 0, 0, max_records};
  datamunge_algorithms_GirvanNewmanTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = gn_run(n, edges, m, target, &sink, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_free(sink.events);
    return st;
  }
  t.events = sink.events;
  t.event_count = sink.count;
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status gn_modularity(size_t n, const gn_edge* edges, size_t m, const size_t* const* groups,
                                      const size_t* sizes, size_t gc, size_t* labels, size_t* internal,
                                      size_t* degree, gn_edge** active, double* out) {
  for (size_t u = 0; u < n; ++u) labels[u] = gc;
  size_t assigned = 0;
  for (size_t c = 0; c < gc; ++c) {
    if (!sizes[c]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graph modularity: empty group");
    for (size_t j = 0; j < sizes[c]; ++j) {
      const size_t u = groups[c][j];
      if (u >= n || labels[u] != gc)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graph modularity: invalid/duplicate vertex");
      labels[u] = c;
      ++assigned;
    }
  }
  if (assigned != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "graph modularity: incomplete partition");
  size_t k = 0;
  DATAMUNGE_TRY(gn_prepare(edges, m, NULL, active, &k));
  if (!k) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  for (size_t c = 0; c < gc; ++c) internal[c] = degree[c] = 0;
  for (size_t i = 0; i < k; ++i) {
    const size_t u = (*active)[i].first, v = (*active)[i].second;
    DATAMUNGE_TRY(gn_add(&degree[labels[u]], 1));
    DATAMUNGE_TRY(gn_add(&degree[labels[v]], 1));
    if (labels[u] == labels[v]) DATAMUNGE_TRY(gn_add(&internal[labels[u]], 1));
  }
  const double mm = (double)k;
  double q = 0;
  for (size_t c = 0; c < gc; ++c) {
    const double fraction = (double)degree[c] / (2 * mm);
    q += (double)internal[c] / mm - fraction * fraction;
  }
  *out = q;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_graph_modularity(size_t n, const gn_edge* edges, size_t m,
                                                       const size_t* const* groups, const size_t* group_sizes,
                                                       size_t group_count, double* out) {
  DATAMUNGE_TRY(gn_validate_graph(n, edges, m));
  size_t* labels = (size_t*)gn_array(n, sizeof(size_t));
  size_t* internal = (size_t*)gn_array(group_count, sizeof(size_t));
  size_t* degree = (size_t*)gn_array(group_count, sizeof(size_t));
  gn_edge* active = NULL;
  datamunge_status st = (!labels || !internal || !degree)
                            ? gn_oom()
                            : gn_modularity(n, edges, m, groups, group_sizes, group_count, labels, internal, degree,
                                            &active, out);
  datamunge_free(labels);
  datamunge_free(internal);
  datamunge_free(degree);
  datamunge_free(active);
  return st;
}

/* ---- generators ---- */

static datamunge_status gn_multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "network graph: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status gn_graph_capacity(size_t n, size_t e, size_t cap) {
  if (n > (size_t)INT_MAX || (cap && n > cap) || e > (size_t)PTRDIFF_MAX / GN_CXX_EDGE_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "network graph: whole count capacity/quota");
  return DATAMUNGE_OK;
}

static datamunge_status gn_graph_alloc(size_t n, size_t count, datamunge_algorithms_NetworkGraph* g) {
  g->vertex_count = n;
  g->edge_count = 0;
  g->edges = (gn_edge*)gn_array(count, sizeof(gn_edge));
  if (!g->edges) return gn_oom();
  return DATAMUNGE_OK;
}

static void gn_push_edge(datamunge_algorithms_NetworkGraph* g, size_t u, size_t v) {
  g->edges[g->edge_count].first = u;
  g->edges[g->edge_count].second = v;
  ++g->edge_count;
}

datamunge_status datamunge_algorithms_clique_bridge_graph(size_t left, size_t right, size_t bridges, size_t cap,
                                                          datamunge_algorithms_NetworkGraph* out) {
  if (!left || !right || bridges > (right < left ? right : left))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clique bridge graph: invalid dimensions/bridges");
  size_t n = left, a = 0, b = 0;
  DATAMUNGE_TRY(gn_add(&n, right));
  DATAMUNGE_TRY(gn_multiply(left, left - 1, &a));
  a /= 2;
  DATAMUNGE_TRY(gn_multiply(right, right - 1, &b));
  b /= 2;
  size_t count = a;
  DATAMUNGE_TRY(gn_add(&count, b));
  DATAMUNGE_TRY(gn_add(&count, bridges));
  DATAMUNGE_TRY(gn_graph_capacity(n, count, cap));
  datamunge_algorithms_NetworkGraph g;
  DATAMUNGE_TRY(gn_graph_alloc(n, count, &g));
  for (size_t i = 0; i < left; ++i)
    for (size_t j = i + 1; j < left; ++j) gn_push_edge(&g, i, j);
  for (size_t i = 0; i < right; ++i)
    for (size_t j = i + 1; j < right; ++j) gn_push_edge(&g, left + i, left + j);
  for (size_t k = 0; k < bridges; ++k) gn_push_edge(&g, left - 1 - k, left + k);
  *out = g;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_layered_graph(size_t layers, size_t width, size_t cap,
                                                    datamunge_algorithms_NetworkGraph* out) {
  if (!layers || !width) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "layered graph: positive dimensions required");
  size_t n = 0, square = 0, count = 0;
  DATAMUNGE_TRY(gn_multiply(layers, width, &n));
  DATAMUNGE_TRY(gn_multiply(width, width, &square));
  DATAMUNGE_TRY(gn_multiply(layers - 1, square, &count));
  DATAMUNGE_TRY(gn_graph_capacity(n, count, cap));
  datamunge_algorithms_NetworkGraph g;
  DATAMUNGE_TRY(gn_graph_alloc(n, count, &g));
  for (size_t l = 0; l + 1 < layers; ++l)
    for (size_t a = 0; a < width; ++a)
      for (size_t b = 0; b < width; ++b) gn_push_edge(&g, l * width + a, (l + 1) * width + b);
  *out = g;
  return DATAMUNGE_OK;
}
