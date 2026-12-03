/** @file bidirectional_search.c
 *  @brief Bidirectional BFS and Dijkstra with one-directional baselines (see bidirectional_search.h).
 */
#include <datamunge/algorithms/bidirectional_search.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define NONE SIZE_MAX

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "pair search: out of memory"); }

static datamunge_status check_terminals(size_t n, size_t s, size_t t) {
  if (s >= n || t >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pair search: start or goal out of range");
  return DATAMUNGE_OK;
}

/* Forward and reverse CSR adjacency; each list keeps insertion order. */
typedef struct csr {
  size_t* off; /* n + 1 */
  size_t* to;
  double* w;
} csr;

typedef struct graph {
  size_t n;
  csr f, b;
} graph;

static void graph_free(graph* g) {
  datamunge_free(g->f.off);
  datamunge_free(g->f.to);
  datamunge_free(g->f.w);
  datamunge_free(g->b.off);
  datamunge_free(g->b.to);
  datamunge_free(g->b.w);
  memset(g, 0, sizeof *g);
}

static datamunge_status csr_alloc(csr* c, size_t n, size_t entries) {
  c->off = datamunge_calloc(n + 2, sizeof *c->off);
  c->to = datamunge_alloc((entries ? entries : 1) * sizeof *c->to);
  c->w = datamunge_alloc((entries ? entries : 1) * sizeof *c->w);
  return c->off && c->to && c->w ? DATAMUNGE_OK : no_memory();
}

static void csr_push(csr* c, size_t* fill, size_t u, size_t v, double w) {
  const size_t k = c->off[u] + fill[u]++;
  c->to[k] = v;
  c->w[k] = w;
}

/* Builds the graph from unweighted pairs (pairs != NULL) or weighted edges. */
static datamunge_status build(graph* g, size_t n, const size_t* pairs, const datamunge_algorithms_PairSearchEdge* wedges,
                              size_t m, bool directed) {
  memset(g, 0, sizeof *g);
  g->n = n;
  for (size_t e = 0; e < m; ++e) {
    const size_t u = pairs ? pairs[2 * e] : wedges[e].u, v = pairs ? pairs[2 * e + 1] : wedges[e].v;
    if (u >= n || v >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pair search: endpoint out of range");
    if (!pairs && !(wedges[e].weight >= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pair search: weights must be non-negative");
  }
  const size_t per = directed ? 1 : 2;
  if (m > SIZE_MAX / 2 / per) return no_memory();
  datamunge_status st = csr_alloc(&g->f, n, per * m);
  if (st == DATAMUNGE_OK) st = csr_alloc(&g->b, n, per * m);
  size_t* fill_f = datamunge_calloc(n + 1, sizeof *fill_f);
  size_t* fill_b = datamunge_calloc(n + 1, sizeof *fill_b);
  if (st != DATAMUNGE_OK || !fill_f || !fill_b) {
    datamunge_free(fill_f);
    datamunge_free(fill_b);
    graph_free(g);
    return no_memory();
  }
  for (size_t e = 0; e < m; ++e) {
    const size_t u = pairs ? pairs[2 * e] : wedges[e].u, v = pairs ? pairs[2 * e + 1] : wedges[e].v;
    ++g->f.off[u + 1];
    ++g->b.off[v + 1];
    if (!directed) {
      ++g->f.off[v + 1];
      ++g->b.off[u + 1];
    }
  }
  for (size_t i = 0; i < n; ++i) {
    g->f.off[i + 1] += g->f.off[i];
    g->b.off[i + 1] += g->b.off[i];
  }
  for (size_t e = 0; e < m; ++e) {
    const size_t u = pairs ? pairs[2 * e] : wedges[e].u, v = pairs ? pairs[2 * e + 1] : wedges[e].v;
    const double w = pairs ? 1.0 : wedges[e].weight;
    csr_push(&g->f, fill_f, u, v, w);
    csr_push(&g->b, fill_b, v, u, w);
    if (!directed) {
      csr_push(&g->f, fill_f, v, u, w);
      csr_push(&g->b, fill_b, u, v, w);
    }
  }
  datamunge_free(fill_f);
  datamunge_free(fill_b);
  return DATAMUNGE_OK;
}

/* ---- growable path ---- */

typedef struct path {
  size_t* v;
  size_t n, cap;
} path;

static bool path_push(path* p, size_t x) {
  if (p->n == p->cap) {
    const size_t cap = p->cap ? 2 * p->cap : 16;
    size_t* v = datamunge_realloc(p->v, cap * sizeof *v);
    if (!v) return false;
    p->v = v;
    p->cap = cap;
  }
  p->v[p->n++] = x;
  return true;
}

static void reverse(size_t* a, size_t n) {
  for (size_t i = 0; i < n / 2; ++i) {
    const size_t t = a[i];
    a[i] = a[n - 1 - i];
    a[n - 1 - i] = t;
  }
}

/* Path start -> meet from forward parents, then meet -> goal from backward parents. */
static datamunge_status set_path(datamunge_algorithms_PairSearchResult* r, size_t meet, const size_t* parent_f,
                                 const size_t* parent_b) {
  path p = {NULL, 0, 0};
  for (size_t v = meet; v != NONE; v = parent_f[v])
    if (!path_push(&p, v)) goto oom;
  reverse(p.v, p.n);
  if (parent_b)
    for (size_t v = parent_b[meet]; v != NONE; v = parent_b[v])
      if (!path_push(&p, v)) goto oom;
  r->path = p.v;
  r->path_size = p.n;
  return DATAMUNGE_OK;
oom:
  datamunge_free(p.v);
  return no_memory();
}

static void not_found(datamunge_algorithms_PairSearchResult* r) {
  r->found = false;
  r->distance = INFINITY;
  datamunge_free(r->path);
  r->path = NULL;
  r->path_size = 0;
}

static void result_init(datamunge_algorithms_PairSearchResult* r) {
  memset(r, 0, sizeof *r);
  r->distance = 0.0;
}

void datamunge_algorithms_PairSearchResult_free(datamunge_algorithms_PairSearchResult* r) {
  if (!r) return;
  datamunge_free(r->path);
  r->path = NULL;
  r->path_size = 0;
}

/* ---- min-heap of (key, vertex), ordered lexicographically ---- */

typedef struct item {
  double d;
  size_t v;
} item;

typedef struct heap {
  item* a;
  size_t n, cap;
} heap;

static bool item_less(item x, item y) { return x.d < y.d || (!(y.d < x.d) && x.v < y.v); }

static bool heap_push(heap* h, double d, size_t v) {
  if (h->n == h->cap) {
    const size_t cap = h->cap ? 2 * h->cap : 16;
    item* a = datamunge_realloc(h->a, cap * sizeof *a);
    if (!a) return false;
    h->a = a;
    h->cap = cap;
  }
  size_t i = h->n++;
  const item x = {d, v};
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!item_less(x, h->a[p])) break;
    h->a[i] = h->a[p];
    i = p;
  }
  h->a[i] = x;
  return true;
}

static void heap_pop(heap* h) {
  const item x = h->a[--h->n];
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= h->n) break;
    if (c + 1 < h->n && item_less(h->a[c + 1], h->a[c])) ++c;
    if (!item_less(h->a[c], x)) break;
    h->a[i] = h->a[c];
    i = c;
  }
  if (h->n) h->a[i] = x;
}

/* ---- searches ---- */

datamunge_status datamunge_algorithms_bfs_pair_search(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                      size_t goal, bool directed,
                                                      datamunge_algorithms_PairSearchResult* r) {
  result_init(r);
  DATAMUNGE_TRY(check_terminals(n, start, goal));
  graph g;
  DATAMUNGE_TRY(build(&g, n, edges, NULL, edge_count, directed));
  size_t* dist = datamunge_alloc(n * sizeof *dist);
  size_t* parent = datamunge_alloc(n * sizeof *parent);
  size_t* queue = datamunge_alloc(n * sizeof *queue);
  datamunge_status st = DATAMUNGE_OK;
  if (!dist || !parent || !queue) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) dist[i] = parent[i] = NONE;
  size_t head = 0, tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const size_t u = queue[head++];
    ++r->forward_expanded;
    if (u == goal) break;
    for (size_t k = g.f.off[u]; k < g.f.off[u + 1]; ++k) {
      const size_t v = g.f.to[k];
      ++r->edges_scanned;
      if (dist[v] == NONE) dist[v] = dist[u] + 1, parent[v] = u, queue[tail++] = v;
    }
  }
  if (dist[goal] == NONE) {
    not_found(r);
  } else {
    r->found = true;
    r->distance = (double)dist[goal];
    r->meeting_vertex = goal;
    st = set_path(r, goal, parent, NULL);
  }
done:
  datamunge_free(dist);
  datamunge_free(parent);
  datamunge_free(queue);
  graph_free(&g);
  return st;
}

datamunge_status datamunge_algorithms_bidirectional_bfs(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                        size_t goal, bool directed,
                                                        datamunge_algorithms_PairSearchResult* r) {
  result_init(r);
  DATAMUNGE_TRY(check_terminals(n, start, goal));
  if (start == goal) {
    r->path = datamunge_alloc(sizeof *r->path);
    if (!r->path) return no_memory();
    r->path[0] = start;
    r->path_size = 1;
    r->found = true;
    r->meeting_vertex = start;
    return DATAMUNGE_OK;
  }
  graph g;
  DATAMUNGE_TRY(build(&g, n, edges, NULL, edge_count, directed));
  datamunge_status st = DATAMUNGE_OK;
  size_t* buf = datamunge_alloc(8 * n * sizeof *buf);
  if (!buf) {
    graph_free(&g);
    return no_memory();
  }
  size_t *dist_f = buf, *dist_b = buf + n, *parent_f = buf + 2 * n, *parent_b = buf + 3 * n;
  for (size_t i = 0; i < 4 * n; ++i) buf[i] = NONE;
  /* Frontiers hold distinct vertices (each labelled once), so n entries suffice. */
  size_t *front_f = buf + 4 * n, *front_b = buf + 5 * n, *next_f = buf + 6 * n, *next_b = buf + 7 * n;
  size_t size_f = 1, size_b = 1;
  dist_f[start] = 0;
  dist_b[goal] = 0;
  front_f[0] = start;
  front_b[0] = goal;
  size_t best = NONE, meet = NONE;
  while (size_f && size_b && best == NONE) {
    const bool forward = size_f <= size_b;
    size_t* frontier = forward ? front_f : front_b;
    size_t* next = forward ? next_f : next_b;
    size_t* dist = forward ? dist_f : dist_b;
    const size_t* other = forward ? dist_b : dist_f;
    size_t* parent = forward ? parent_f : parent_b;
    const csr* adj = forward ? &g.f : &g.b;
    const size_t fsize = forward ? size_f : size_b;
    size_t nsize = 0;
    for (size_t t = 0; t < fsize; ++t) {
      const size_t u = frontier[t];
      if (forward) ++r->forward_expanded;
      else ++r->backward_expanded;
      for (size_t k = adj->off[u]; k < adj->off[u + 1]; ++k) {
        const size_t v = adj->to[k];
        ++r->edges_scanned;
        if (dist[v] == NONE) dist[v] = dist[u] + 1, parent[v] = u, next[nsize++] = v;
        if (other[v] != NONE && dist[u] + 1 + other[v] < best) {
          best = dist[u] + 1 + other[v];
          meet = v;
          parent[v] = u;
        }
      }
    }
    if (forward) {
      front_f = next;
      next_f = frontier;
      size_f = nsize;
    } else {
      front_b = next;
      next_b = frontier;
      size_b = nsize;
    }
  }
  if (best == NONE) {
    not_found(r);
  } else {
    r->found = true;
    r->distance = (double)best;
    r->meeting_vertex = meet;
    st = set_path(r, meet, parent_f, parent_b);
  }
  datamunge_free(buf);
  graph_free(&g);
  return st;
}

datamunge_status datamunge_algorithms_dijkstra_pair_search(size_t n, const datamunge_algorithms_PairSearchEdge* edges,
                                                           size_t edge_count, size_t s, size_t t,
                                                           datamunge_algorithms_PairSearchResult* r) {
  result_init(r);
  DATAMUNGE_TRY(check_terminals(n, s, t));
  graph g;
  DATAMUNGE_TRY(build(&g, n, NULL, edges, edge_count, true));
  datamunge_status st = DATAMUNGE_OK;
  double* dist = datamunge_alloc(n * sizeof *dist);
  size_t* parent = datamunge_alloc(n * sizeof *parent);
  bool* done = datamunge_calloc(n, sizeof *done);
  heap h = {NULL, 0, 0};
  if (!dist || !parent || !done) {
    st = no_memory();
    goto out;
  }
  for (size_t i = 0; i < n; ++i) dist[i] = INFINITY, parent[i] = NONE;
  dist[s] = 0;
  if (!heap_push(&h, 0.0, s)) {
    st = no_memory();
    goto out;
  }
  while (h.n) {
    const item top = h.a[0];
    heap_pop(&h);
    const size_t u = top.v;
    if (done[u]) continue;
    done[u] = true;
    ++r->forward_expanded;
    if (u == t) break;
    for (size_t k = g.f.off[u]; k < g.f.off[u + 1]; ++k) {
      const size_t v = g.f.to[k];
      const double w = g.f.w[k];
      ++r->edges_scanned;
      if (top.d + w < dist[v]) {
        dist[v] = top.d + w, parent[v] = u;
        if (!heap_push(&h, dist[v], v)) {
          st = no_memory();
          goto out;
        }
      }
    }
  }
  if (!done[t]) {
    not_found(r);
  } else {
    r->found = true;
    r->distance = dist[t];
    r->meeting_vertex = t;
    st = set_path(r, t, parent, NULL);
  }
out:
  datamunge_free(dist);
  datamunge_free(parent);
  datamunge_free(done);
  datamunge_free(h.a);
  graph_free(&g);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PairSearchResult_free(r);
  return st;
}

static double heap_top(heap* h, const bool* done) {
  while (h->n && done[h->a[0].v]) heap_pop(h);
  return h->n ? h->a[0].d : INFINITY;
}

datamunge_status datamunge_algorithms_bidirectional_dijkstra(size_t n, const datamunge_algorithms_PairSearchEdge* edges,
                                                             size_t edge_count, size_t start, size_t goal,
                                                             datamunge_algorithms_PairSearchResult* r) {
  result_init(r);
  DATAMUNGE_TRY(check_terminals(n, start, goal));
  graph g;
  DATAMUNGE_TRY(build(&g, n, NULL, edges, edge_count, true));
  datamunge_status st = DATAMUNGE_OK;
  double* dist_f = datamunge_alloc(2 * n * sizeof *dist_f);
  size_t* parent_f = datamunge_alloc(2 * n * sizeof *parent_f);
  bool* done_f = datamunge_calloc(2 * n, sizeof *done_f);
  heap heap_f = {NULL, 0, 0}, heap_b = {NULL, 0, 0};
  if (!dist_f || !parent_f || !done_f) {
    st = no_memory();
    goto out;
  }
  double* dist_b = dist_f + n;
  size_t* parent_b = parent_f + n;
  bool* done_b = done_f + n;
  for (size_t i = 0; i < 2 * n; ++i) dist_f[i] = INFINITY, parent_f[i] = NONE;
  dist_f[start] = 0;
  dist_b[goal] = 0;
  if (!heap_push(&heap_f, 0.0, start) || !heap_push(&heap_b, 0.0, goal)) {
    st = no_memory();
    goto out;
  }
  double mu = start == goal ? 0.0 : INFINITY;
  size_t meet = start == goal ? start : NONE;
  for (;;) {
    const double kf = heap_top(&heap_f, done_f), kb = heap_top(&heap_b, done_b);
    if (kf == INFINITY || kb == INFINITY || kf + kb >= mu) break;
    const bool forward = kf <= kb;
    heap* h = forward ? &heap_f : &heap_b;
    double* dist = forward ? dist_f : dist_b;
    bool* done = forward ? done_f : done_b;
    size_t* parent = forward ? parent_f : parent_b;
    const double* other = forward ? dist_b : dist_f;
    const csr* adj = forward ? &g.f : &g.b;
    const item top = h->a[0];
    heap_pop(h);
    const size_t u = top.v;
    done[u] = true;
    if (forward) ++r->forward_expanded;
    else ++r->backward_expanded;
    for (size_t k = adj->off[u]; k < adj->off[u + 1]; ++k) {
      const size_t v = adj->to[k];
      const double w = adj->w[k];
      ++r->edges_scanned;
      if (top.d + w < dist[v]) {
        dist[v] = top.d + w, parent[v] = u;
        if (!heap_push(h, dist[v], v)) {
          st = no_memory();
          goto out;
        }
      }
      if (other[v] < INFINITY && top.d + w + other[v] < mu) {
        mu = top.d + w + other[v];
        meet = v;
      }
    }
  }
  if (meet == NONE) {
    not_found(r);
  } else {
    r->found = true;
    r->distance = dist_f[meet] + dist_b[meet];
    r->meeting_vertex = meet;
    st = set_path(r, meet, parent_f, parent_b);
  }
out:
  datamunge_free(dist_f);
  datamunge_free(parent_f);
  datamunge_free(done_f);
  datamunge_free(heap_f.a);
  datamunge_free(heap_b.a);
  graph_free(&g);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PairSearchResult_free(r);
  return st;
}

datamunge_status datamunge_algorithms_ball_sizes(size_t n, const size_t* edges, size_t edge_count, size_t source,
                                                 size_t max_radius, bool directed, size_t* counts) {
  DATAMUNGE_TRY(check_terminals(n, source, source));
  graph g;
  DATAMUNGE_TRY(build(&g, n, edges, NULL, edge_count, directed));
  size_t* dist = datamunge_alloc(n * sizeof *dist);
  size_t* queue = datamunge_alloc(n * sizeof *queue);
  if (!dist || !queue) {
    datamunge_free(dist);
    datamunge_free(queue);
    graph_free(&g);
    return no_memory();
  }
  for (size_t r = 0; r <= max_radius; ++r) counts[r] = 0;
  for (size_t i = 0; i < n; ++i) dist[i] = NONE;
  size_t head = 0, tail = 0;
  dist[source] = 0;
  queue[tail++] = source;
  while (head < tail) {
    const size_t u = queue[head++];
    if (dist[u] > max_radius) break;
    ++counts[dist[u]];
    for (size_t k = g.f.off[u]; k < g.f.off[u + 1]; ++k) {
      const size_t v = g.f.to[k];
      if (dist[v] == NONE) dist[v] = dist[u] + 1, queue[tail++] = v;
    }
  }
  for (size_t r = 1; r <= max_radius; ++r) counts[r] += counts[r - 1];
  datamunge_free(dist);
  datamunge_free(queue);
  graph_free(&g);
  return DATAMUNGE_OK;
}
