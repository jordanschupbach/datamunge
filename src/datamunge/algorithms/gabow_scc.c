/** @file gabow_scc.c
 *  @brief Iterative path-based SCC kernel with optional snapshots, partition comparison and
 *         quotient summaries.
 */
#include <datamunge/algorithms/gabow_scc.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_SccAdjacency scc_adj;
typedef datamunge_algorithms_GabowDfsFrame gabow_frame;

/** @brief Sizes of the C++ containers, for their max_size() bounds. */
#define GABOW_CXX_ROW_SIZE (3 * sizeof(void*))
#define GABOW_CXX_FRAME_SIZE (2 * sizeof(size_t))
#define GABOW_CXX_EVENT_SIZE (4 * sizeof(void*) + 4 * sizeof(int) + 5 * GABOW_CXX_ROW_SIZE)

static datamunge_status gabow_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gabow count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status gabow_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gabow count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status gabow_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Gabow: out of memory"); }

static datamunge_status gabow_validate(int n, scc_adj adj, size_t* out) {
  if (n < 0 || adj.count != (size_t)n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gabow requires n exact adjacency rows");
  size_t edges = 0, x = 0, four = 0;
  for (size_t u = 0; u < adj.count; ++u) {
    DATAMUNGE_TRY(gabow_add(edges, adj.widths[u], &edges));
    for (size_t k = 0; k < adj.widths[u]; ++k) {
      const int v = adj.rows[u][k];
      if (v < 0 || v >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gabow endpoint out of range");
    }
  }
  DATAMUNGE_TRY(gabow_mul(4, (size_t)n, &four));
  DATAMUNGE_TRY(gabow_add(edges, four, &x));
  *out = edges;
  return DATAMUNGE_OK;
}

static datamunge_status gabow_labels_valid(const int* labels, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (labels[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SCC labels must be nonnegative");
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_gabow_event_kind_name(datamunge_algorithms_GabowEventKind kind) {
  switch (kind) {
    case DATAMUNGE_ALGORITHMS_GABOW_ENTER: return "enter";
    case DATAMUNGE_ALGORITHMS_GABOW_EDGE: return "edge";
    case DATAMUNGE_ALGORITHMS_GABOW_COLLAPSE: return "collapse";
    case DATAMUNGE_ALGORITHMS_GABOW_CLOSE_ROOT: return "close-root";
    case DATAMUNGE_ALGORITHMS_GABOW_ASSIGN: return "assign";
    case DATAMUNGE_ALGORITHMS_GABOW_FINISH: return "finish";
  }
  return "";
}

void datamunge_algorithms_GabowResult_free(datamunge_algorithms_GabowResult* r) {
  if (!r) return;
  datamunge_free(r->components);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_GabowTrace_free(datamunge_algorithms_GabowTrace* t) {
  if (!t) return;
  datamunge_algorithms_GabowResult_free(&t->result);
  datamunge_free(t->adjacency);
  datamunge_free(t->adjacency_offsets);
  for (size_t e = 0; e < t->event_count; ++e) datamunge_free(t->events[e].stack);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_SccSummary_free(datamunge_algorithms_SccSummary* s) {
  if (!s) return;
  datamunge_free(s->labels);
  datamunge_free(s->group_offsets);
  datamunge_free(s->group_vertices);
  datamunge_free(s->adjacency_offsets);
  datamunge_free(s->adjacency);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_gabow_scc_trace_entries(int n, size_t edges, size_t* out) {
  if (n < 0 || (n == 0 && edges)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gabow virtual graph dimensions");
  const size_t vertices = (size_t)n;
  size_t four = 0, events = 0, five = 0, per = 0, a = 0, b = 0;
  DATAMUNGE_TRY(gabow_mul(4, vertices, &four));
  DATAMUNGE_TRY(gabow_add(edges, four, &events));
  if (vertices > (size_t)PTRDIFF_MAX / sizeof(int) || vertices > (size_t)PTRDIFF_MAX / GABOW_CXX_FRAME_SIZE ||
      vertices > (size_t)PTRDIFF_MAX / GABOW_CXX_ROW_SIZE || events > (size_t)PTRDIFF_MAX / GABOW_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gabow trace vector capacity");
  DATAMUNGE_TRY(gabow_mul(5, vertices, &five));
  DATAMUNGE_TRY(gabow_add(1, five, &per));
  DATAMUNGE_TRY(gabow_mul(events, per, &b));
  DATAMUNGE_TRY(gabow_add(vertices, edges, &a));
  return gabow_add(a, b, out);
}

/** @brief Kernel state. */
typedef struct gabow_state {
  int* comp;
  int* preorder;
  int* path;
  size_t path_count;
  int* roots;
  size_t root_count;
  gabow_frame* stack;
  size_t stack_count;
  int counter;
  int ncomp;
  size_t n;
  datamunge_algorithms_GabowWork work;
  datamunge_algorithms_GabowTrace* trace; /* NULL unless capturing */
  size_t event_cap;
} gabow_state;

static datamunge_status gabow_observe(gabow_state* s, datamunge_algorithms_GabowEventKind kind, int u, int v) {
  ++s->work.event_count;
  datamunge_algorithms_GabowTrace* t = s->trace;
  if (!t) return DATAMUNGE_OK;
  size_t count = 1;
  DATAMUNGE_TRY(gabow_add(count, s->n, &count));
  DATAMUNGE_TRY(gabow_add(count, s->n, &count));
  DATAMUNGE_TRY(gabow_add(count, s->path_count, &count));
  DATAMUNGE_TRY(gabow_add(count, s->root_count, &count));
  DATAMUNGE_TRY(gabow_add(count, s->stack_count, &count));
  DATAMUNGE_TRY(gabow_add(t->captured_entries, count, &t->captured_entries));
  if (t->event_count == s->event_cap) {
    const size_t next = s->event_cap ? s->event_cap * 2 : 64;
    datamunge_algorithms_GabowEvent* p =
        (datamunge_algorithms_GabowEvent*)datamunge_realloc(t->events, next * sizeof *p);
    if (!p) return gabow_oom();
    t->events = p;
    s->event_cap = next;
  }
  const size_t ints = 2 * s->n + s->path_count + s->root_count;
  char* block = (char*)datamunge_alloc(s->stack_count * sizeof(gabow_frame) + ints * sizeof(int) + 1);
  if (!block) return gabow_oom();
  datamunge_algorithms_GabowEvent* e = &t->events[t->event_count++];
  e->kind = kind;
  e->u = u;
  e->v = v;
  e->counter = s->counter;
  e->ncomp = s->ncomp;
  e->stack = (gabow_frame*)(void*)block;
  e->stack_count = s->stack_count;
  e->comp = (int*)(void*)(block + s->stack_count * sizeof(gabow_frame));
  e->preorder = e->comp + s->n;
  e->path = e->preorder + s->n;
  e->path_count = s->path_count;
  e->roots = e->path + s->path_count;
  e->root_count = s->root_count;
  if (s->stack_count) memcpy(e->stack, s->stack, s->stack_count * sizeof(gabow_frame));
  if (s->n) {
    memcpy(e->comp, s->comp, s->n * sizeof(int));
    memcpy(e->preorder, s->preorder, s->n * sizeof(int));
  }
  if (s->path_count) memcpy(e->path, s->path, s->path_count * sizeof(int));
  if (s->root_count) memcpy(e->roots, s->roots, s->root_count * sizeof(int));
  return DATAMUNGE_OK;
}

static void gabow_push_frame(gabow_state* s, int u) {
  s->stack[s->stack_count].vertex = u;
  s->stack[s->stack_count].next = 0;
  ++s->stack_count;
  ++s->work.dfs_pushes;
  if (s->work.peak_dfs < s->stack_count) s->work.peak_dfs = s->stack_count;
}

static datamunge_status gabow_kernel(int n, scc_adj adj, gabow_state* s) {
  for (int start = 0; start < n; ++start) {
    if (s->preorder[start] != 0) continue;
    gabow_push_frame(s, start);
    while (s->stack_count) {
      gabow_frame* top = &s->stack[s->stack_count - 1];
      const int u = top->vertex;
      if (top->next == 0) {
        s->preorder[u] = ++s->counter;
        ++s->work.visited_vertices;
        s->path[s->path_count++] = u;
        ++s->work.open_pushes;
        s->roots[s->root_count++] = u;
        ++s->work.root_pushes;
        if (s->work.peak_open < s->path_count) s->work.peak_open = s->path_count;
        if (s->work.peak_roots < s->root_count) s->work.peak_roots = s->root_count;
        DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_ENTER, u, -1));
      }
      if (top->next < adj.widths[u]) {
        const int v = adj.rows[u][top->next];
        ++top->next;
        ++s->work.edges_examined;
        DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_EDGE, u, v));
        if (s->preorder[v] == 0) {
          ++s->work.tree_edges;
          gabow_push_frame(s, v);
        } else if (s->comp[v] == -1) {
          ++s->work.open_edges;
          while (s->root_count && s->preorder[s->roots[s->root_count - 1]] > s->preorder[v]) {
            --s->root_count;
            ++s->work.root_pops;
            ++s->work.root_collapses;
            DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_COLLAPSE, u, v));
          }
        } else
          ++s->work.closed_edges;
      } else {
        if (s->root_count && s->roots[s->root_count - 1] == u) {
          --s->root_count;
          ++s->work.root_pops;
          DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_CLOSE_ROOT, u, -1));
          int w;
          do {
            w = s->path[--s->path_count];
            ++s->work.open_pops;
            s->comp[w] = s->ncomp;
            ++s->work.assignments;
            DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_ASSIGN, u, w));
          } while (w != u);
          ++s->ncomp;
          ++s->work.component_closures;
        }
        --s->stack_count;
        ++s->work.dfs_pops;
        DATAMUNGE_TRY(gabow_observe(s, DATAMUNGE_ALGORITHMS_GABOW_FINISH, u, -1));
      }
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status gabow_run(int n, scc_adj adj, bool capture, size_t max_entries,
                                  datamunge_algorithms_GabowTrace* result) {
  size_t edges = 0;
  DATAMUNGE_TRY(gabow_validate(n, adj, &edges));
  if (capture) {
    size_t count = 0;
    DATAMUNGE_TRY(datamunge_algorithms_gabow_scc_trace_entries(n, edges, &count));
    if (max_entries && count > max_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Gabow trace admission quota");
  }
  const size_t nn = (size_t)n;
  datamunge_algorithms_GabowTrace out;
  memset(&out, 0, sizeof out);
  gabow_state s;
  memset(&s, 0, sizeof s);
  s.n = nn;
  datamunge_status st = DATAMUNGE_OK;
  if (capture) {
    s.trace = &out;
    out.adjacency = (int*)datamunge_alloc((edges ? edges : 1) * sizeof(int));
    out.adjacency_offsets = (size_t*)datamunge_alloc((nn + 1) * sizeof(size_t));
    if (!out.adjacency || !out.adjacency_offsets) {
      st = gabow_oom();
      goto done;
    }
    size_t at = 0;
    for (size_t u = 0; u < nn; ++u) {
      out.adjacency_offsets[u] = at;
      if (adj.widths[u]) memcpy(out.adjacency + at, adj.rows[u], adj.widths[u] * sizeof(int));
      at += adj.widths[u];
    }
    out.adjacency_offsets[nn] = at;
    out.captured_entries = nn + edges;
  }
  s.comp = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  s.preorder = (int*)datamunge_calloc(nn ? nn : 1, sizeof(int));
  s.path = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  s.roots = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  s.stack = (gabow_frame*)datamunge_alloc((nn ? nn : 1) * sizeof(gabow_frame));
  if (!s.comp || !s.preorder || !s.path || !s.roots || !s.stack) {
    st = gabow_oom();
    goto done;
  }
  for (size_t i = 0; i < nn; ++i) s.comp[i] = -1;
  st = gabow_kernel(n, adj, &s);
done:
  datamunge_free(s.path);
  datamunge_free(s.roots);
  datamunge_free(s.stack);
  datamunge_free(s.preorder);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.comp);
    datamunge_algorithms_GabowTrace_free(&out);
    return st;
  }
  out.result.components = s.comp;
  out.result.n = nn;
  out.result.work = s.work;
  *result = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gabow_scc_work(int n, scc_adj adj, datamunge_algorithms_GabowResult* out) {
  datamunge_algorithms_GabowTrace t;
  DATAMUNGE_TRY(gabow_run(n, adj, false, 0, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gabow_scc_trace(int n, scc_adj adj, size_t max_entries,
                                                      datamunge_algorithms_GabowTrace* out) {
  return gabow_run(n, adj, true, max_entries, out);
}

typedef struct gabow_pair {
  int first, second;
} gabow_pair;

static int gabow_pair_cmp(const void* x, const void* y) {
  const gabow_pair* a = (const gabow_pair*)x;
  const gabow_pair* b = (const gabow_pair*)y;
  if (a->first != b->first) return a->first < b->first ? -1 : 1;
  if (a->second != b->second) return a->second < b->second ? -1 : 1;
  return 0;
}

/** @brief Whether first -> second is a function on the sorted pairs. */
static bool gabow_functional(gabow_pair* p, size_t count) {
  if (count) qsort(p, count, sizeof *p, gabow_pair_cmp);
  for (size_t i = 1; i < count; ++i)
    if (p[i].first == p[i - 1].first && p[i].second != p[i - 1].second) return false;
  return true;
}

datamunge_status datamunge_algorithms_scc_same_partition(const int* a, size_t na, const int* b, size_t nb, bool* out) {
  DATAMUNGE_TRY(gabow_labels_valid(a, na));
  DATAMUNGE_TRY(gabow_labels_valid(b, nb));
  if (na != nb) {
    *out = false;
    return DATAMUNGE_OK;
  }
  gabow_pair* p = (gabow_pair*)datamunge_alloc((na ? na : 1) * sizeof *p);
  if (!p) return gabow_oom();
  for (size_t i = 0; i < na; ++i) p[i].first = a[i], p[i].second = b[i];
  bool same = gabow_functional(p, na);
  if (same) {
    for (size_t i = 0; i < na; ++i) p[i].first = b[i], p[i].second = a[i];
    same = gabow_functional(p, na);
  }
  datamunge_free(p);
  *out = same;
  return DATAMUNGE_OK;
}

static int gabow_int_cmp(const void* x, const void* y) {
  const int a = *(const int*)x, b = *(const int*)y;
  return (a > b) - (a < b);
}

/** @brief Dense index of @p label in the sorted unique @p labels. */
static size_t gabow_index(const int* labels, size_t count, int label) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (labels[mid] < label) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

datamunge_status datamunge_algorithms_scc_summary(scc_adj adj, const int* components, size_t count,
                                                  datamunge_algorithms_SccSummary* result) {
  if (adj.count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SCC vertex IDs exceed int");
  size_t edges = 0;
  DATAMUNGE_TRY(gabow_validate((int)adj.count, adj, &edges));
  DATAMUNGE_TRY(gabow_labels_valid(components, count));
  if (count != adj.count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SCC labels must match vertex count");
  const size_t n = count;
  datamunge_algorithms_SccSummary s;
  memset(&s, 0, sizeof s);
  s.reverse_topological = true;
  datamunge_status st = DATAMUNGE_OK;
  size_t* fill = NULL;
  s.labels = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!s.labels) return gabow_oom();
  if (n) memcpy(s.labels, components, n * sizeof(int));
  if (n) qsort(s.labels, n, sizeof(int), gabow_int_cmp);
  size_t g = 0;
  for (size_t i = 0; i < n; ++i)
    if (!g || s.labels[g - 1] != s.labels[i]) s.labels[g++] = s.labels[i];
  s.group_count = g;
  s.group_offsets = (size_t*)datamunge_calloc(g + 1, sizeof(size_t));
  s.group_vertices = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  s.adjacency_offsets = (size_t*)datamunge_calloc(g + 1, sizeof(size_t));
  fill = (size_t*)datamunge_alloc((g + 1) * sizeof(size_t));
  if (!s.group_offsets || !s.group_vertices || !s.adjacency_offsets || !fill) {
    st = gabow_oom();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) ++s.group_offsets[gabow_index(s.labels, g, components[i]) + 1];
  for (size_t k = 0; k < g; ++k) s.group_offsets[k + 1] += s.group_offsets[k];
  memcpy(fill, s.group_offsets, (g + 1) * sizeof(size_t));
  for (size_t i = 0; i < n; ++i) s.group_vertices[fill[gabow_index(s.labels, g, components[i])]++] = (int)i;
  /* Count cross entries per source group, then fill, sort and deduplicate each row. */
  for (size_t u = 0; u < n; ++u)
    for (size_t k = 0; k < adj.widths[u]; ++k) {
      const int v = adj.rows[u][k];
      if (components[u] == components[v]) ++s.internal_edges;
      else {
        ++s.cross_edges;
        ++s.adjacency_offsets[gabow_index(s.labels, g, components[u]) + 1];
        if (components[u] <= components[v]) s.reverse_topological = false;
      }
    }
  for (size_t k = 0; k < g; ++k) s.adjacency_offsets[k + 1] += s.adjacency_offsets[k];
  s.adjacency = (int*)datamunge_alloc((s.cross_edges ? s.cross_edges : 1) * sizeof(int));
  if (!s.adjacency) {
    st = gabow_oom();
    goto done;
  }
  memcpy(fill, s.adjacency_offsets, (g + 1) * sizeof(size_t));
  for (size_t u = 0; u < n; ++u)
    for (size_t k = 0; k < adj.widths[u]; ++k) {
      const int v = adj.rows[u][k];
      if (components[u] != components[v])
        s.adjacency[fill[gabow_index(s.labels, g, components[u])]++] = (int)gabow_index(s.labels, g, components[v]);
    }
  size_t at = 0;
  for (size_t k = 0; k < g; ++k) {
    const size_t begin = s.adjacency_offsets[k], end = s.adjacency_offsets[k + 1];
    if (end > begin) qsort(s.adjacency + begin, end - begin, sizeof(int), gabow_int_cmp);
    s.adjacency_offsets[k] = at;
    for (size_t i = begin; i < end; ++i)
      if (i == begin || s.adjacency[i] != s.adjacency[i - 1]) s.adjacency[at++] = s.adjacency[i];
    s.unique_cross_edges += at - s.adjacency_offsets[k];
  }
  s.adjacency_offsets[g] = at;
done:
  datamunge_free(fill);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SccSummary_free(&s);
    return st;
  }
  *result = s;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_gabow_scc_example_graph(size_t* widths, int* neighbors) {
  static const size_t w[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_VERTICES] = {1, 2, 1, 1, 2, 1, 2, 0};
  static const int e[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_EDGES] = {1, 0, 2, 3, 4, 2, 5, 6, 5, 7};
  memcpy(widths, w, sizeof w);
  memcpy(neighbors, e, sizeof e);
}
