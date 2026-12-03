/** @file graph_coloring.c
 *  @brief Degree-ordered first-fit coloring with optional events (graph_coloring.h). */
#include <datamunge/algorithms/graph_coloring.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#define UNCOLORED SIZE_MAX
/* libstdc++ vector max_size() bounds of the C++ API. */
#define ADJ_MAX ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))
#define EVENTS_MAX ((size_t)PTRDIFF_MAX / 40)

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "graph coloring: out of memory"); }

typedef struct sorter {
  const size_t* degree;
  size_t* comparisons;
} sorter;

/* Descending degree, then ascending ID; counts every call. */
static datamunge_status before(const sorter* s, size_t u, size_t v, int* out) {
  DATAMUNGE_TRY(add(*s->comparisons, 1, s->comparisons));
  *out = s->degree[u] != s->degree[v] ? s->degree[u] > s->degree[v] : u < v;
  return DATAMUNGE_OK;
}

/* Stable top-down merge sort of a[0..n) using tmp. */
static datamunge_status merge_sort(const sorter* s, size_t* a, size_t* tmp, size_t n) {
  size_t mid, i, j, k;
  if (n < 2) return DATAMUNGE_OK;
  mid = n / 2;
  DATAMUNGE_TRY(merge_sort(s, a, tmp, mid));
  DATAMUNGE_TRY(merge_sort(s, a + mid, tmp, n - mid));
  i = 0;
  j = mid;
  k = 0;
  while (i < mid && j < n) {
    int b = 0;
    DATAMUNGE_TRY(before(s, a[j], a[i], &b));
    tmp[k++] = b ? a[j++] : a[i++];
  }
  while (i < mid) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof(size_t));
  return DATAMUNGE_OK;
}

typedef struct events {
  datamunge_algorithms_ColoringEvent* data;
  size_t size, cap, quota;
} events;

static datamunge_status admit(const events* e) {
  if (e && ((e->quota && e->size >= e->quota) || e->size >= EVENTS_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring event quota");
  return DATAMUNGE_OK;
}

static datamunge_status record(events* e, datamunge_algorithms_ColoringAction action, size_t vertex, size_t neighbor,
                               size_t color, int colored, int flag) {
  datamunge_algorithms_ColoringEvent* x;
  if (!e) return DATAMUNGE_OK;
  if (e->size == e->cap) {
    size_t nc = e->cap ? 2 * e->cap : 64;
    datamunge_algorithms_ColoringEvent* d =
        (datamunge_algorithms_ColoringEvent*)datamunge_realloc(e->data, nc * sizeof(*d));
    if (!d) return nomem();
    e->data = d;
    e->cap = nc;
  }
  x = &e->data[e->size++];
  x->action = action;
  x->vertex = vertex;
  x->neighbor = neighbor;
  x->color = color;
  x->colored = colored;
  x->flag = flag;
  return DATAMUNGE_OK;
}

static datamunge_status execute(size_t n, const size_t* edges, size_t m, datamunge_algorithms_ColoringOptions o,
                                datamunge_algorithms_ColoringAnalysis* a, events* ev) {
  size_t *off = NULL, *fill = NULL, *adj = NULL, *tmp = NULL, e, v, total = 0;
  char* used = NULL;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_ColoringWork* work = &a->work;
  sorter srt;
  for (e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "greedy_coloring: edge endpoint out of range (must be < n)");
  if ((o.max_vertices && n > o.max_vertices) || (o.max_edges && m > o.max_edges) || n > ADJ_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring complete input limit");
  work->vertices = n;
  work->edge_records = m;
  a->n = n;
  for (e = 0; e < m; ++e) {
    if (edges[2 * e] == edges[2 * e + 1]) {
      DATAMUNGE_TRY(add(work->ignored_loops, 1, &work->ignored_loops));
      continue;
    }
    DATAMUNGE_TRY(add(work->adjacency_entries, 2, &work->adjacency_entries));
    total += 2;
  }
  off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  fill = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  adj = (size_t*)datamunge_alloc(total * sizeof(size_t) + 1);
  tmp = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  if (n) {
    a->color = (size_t*)datamunge_alloc(n * sizeof(size_t));
    a->degree = (size_t*)datamunge_alloc(n * sizeof(size_t));
    a->order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  }
  if (!off || !fill || !adj || !tmp || (n && (!a->color || !a->degree || !a->order))) {
    st = nomem();
    goto done;
  }
  for (e = 0; e < m; ++e) {
    const size_t x = edges[2 * e], y = edges[2 * e + 1];
    if (x == y) continue;
    ++off[x + 1];
    ++off[y + 1];
  }
  for (v = 0; v < n; ++v) off[v + 1] += off[v];
  if (n) memcpy(fill, off, n * sizeof(size_t));
  for (e = 0; e < m; ++e) {
    const size_t x = edges[2 * e], y = edges[2 * e + 1];
    if (x == y) continue;
    adj[fill[x]++] = y;
    adj[fill[y]++] = x;
  }
  for (v = 0; v < n; ++v) {
    a->degree[v] = off[v + 1] - off[v];
    if (work->max_degree < a->degree[v]) work->max_degree = a->degree[v];
    a->order[v] = v;
    a->color[v] = UNCOLORED;
  }
  srt.degree = a->degree;
  srt.comparisons = &work->sort_comparisons;
  if ((st = merge_sort(&srt, a->order, tmp, n)) != DATAMUNGE_OK) goto done;
  if (n) {
    used = (char*)datamunge_alloc(work->max_degree + 1);
    if (!used) {
      st = nomem();
      goto done;
    }
  }
  for (v = 0; v < n; ++v) {
    const size_t x = a->order[v];
    size_t slots = 0, j, c;
    if ((st = add(a->degree[x], 1, &slots)) != DATAMUNGE_OK) goto done;
    if ((st = add(work->marker_slots, slots, &work->marker_slots)) != DATAMUNGE_OK) goto done;
    memset(used, 0, slots);
    for (j = off[x]; j < off[x + 1]; ++j) {
      const size_t w = adj[j];
      size_t cw;
      int colored, marked;
      if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
      if ((st = add(work->neighbor_visits, 1, &work->neighbor_visits)) != DATAMUNGE_OK) goto done;
      cw = a->color[w];
      colored = cw != UNCOLORED;
      marked = colored && cw < slots;
      if (marked) {
        if ((st = add(work->marker_writes, 1, &work->marker_writes)) != DATAMUNGE_OK) goto done;
        used[cw] = 1;
      }
      if ((st = record(ev, DATAMUNGE_ALGORITHMS_COLORING_NEIGHBOR, x, w, colored ? cw : 0, colored, marked)) !=
          DATAMUNGE_OK)
        goto done;
    }
    c = 0;
    while (c < slots) {
      int blocked;
      if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
      if ((st = add(work->color_probes, 1, &work->color_probes)) != DATAMUNGE_OK) goto done;
      blocked = used[c] != 0;
      if ((st = record(ev, DATAMUNGE_ALGORITHMS_COLORING_PROBE, x, 0, c, 0, blocked)) != DATAMUNGE_OK) goto done;
      if (!blocked) break;
      ++c;
    }
    if ((st = admit(ev)) != DATAMUNGE_OK) goto done;
    if ((st = add(work->assignments, 1, &work->assignments)) != DATAMUNGE_OK) goto done;
    a->color[x] = c;
    if ((st = record(ev, DATAMUNGE_ALGORITHMS_COLORING_ASSIGN, x, 0, c, 0, 0)) != DATAMUNGE_OK) goto done;
  }
  if (n) {
    size_t mx = a->color[0];
    for (v = 1; v < n; ++v)
      if (mx < a->color[v]) mx = a->color[v];
    st = add(mx, 1, &a->num_colors);
  }
done:
  datamunge_free(off);
  datamunge_free(fill);
  datamunge_free(adj);
  datamunge_free(tmp);
  datamunge_free(used);
  return st;
}

datamunge_status datamunge_algorithms_greedy_coloring_analyze(size_t n, const size_t* edges, size_t edge_count,
                                                              datamunge_algorithms_ColoringOptions options,
                                                              datamunge_algorithms_ColoringAnalysis* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(n, edges, edge_count, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ColoringAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_greedy_coloring_trace(size_t n, const size_t* edges, size_t edge_count,
                                                            datamunge_algorithms_ColoringOptions options,
                                                            datamunge_algorithms_ColoringTrace* out) {
  events ev;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  ev.data = NULL;
  ev.size = 0;
  ev.cap = 0;
  ev.quota = options.max_events;
  st = execute(n, edges, edge_count, options, &out->analysis, &ev);
  if (st != DATAMUNGE_OK) {
    datamunge_free(ev.data);
    datamunge_algorithms_ColoringAnalysis_free(&out->analysis);
    return st;
  }
  out->events = ev.data;
  out->event_count = ev.size;
  return DATAMUNGE_OK;
}

int datamunge_algorithms_is_proper_coloring(size_t n, const size_t* edges, size_t edge_count, const size_t* color,
                                            size_t color_size) {
  size_t e;
  if (color_size != n) return 0;
  for (e = 0; e < edge_count; ++e) {
    const size_t u = edges[2 * e], v = edges[2 * e + 1];
    if (u >= n || v >= n) return 0;
    if (u == v) continue;
    if (color[u] == color[v]) return 0;
  }
  return 1;
}

void datamunge_algorithms_ColoringAnalysis_free(datamunge_algorithms_ColoringAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->color);
  datamunge_free(analysis->degree);
  datamunge_free(analysis->order);
  memset(analysis, 0, sizeof(*analysis));
}

void datamunge_algorithms_ColoringTrace_free(datamunge_algorithms_ColoringTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_ColoringAnalysis_free(&trace->analysis);
  datamunge_free(trace->events);
  memset(trace, 0, sizeof(*trace));
}
