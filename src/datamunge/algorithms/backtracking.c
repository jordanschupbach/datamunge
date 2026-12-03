/** @file backtracking.c
 *  @brief Simple-path counting, Hamiltonian-path search and graph generators (see backtracking.h).
 */
#include <datamunge/algorithms/backtracking.h>
#include <datamunge/base/alloc.h>

#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "backtracking: out of memory"); }

/* ---- edge buffers ---- */

typedef struct edgebuf {
  size_t* data;
  size_t count, cap;
} edgebuf;

static int push_edge(edgebuf* b, size_t u, size_t v) {
  if (b->count == b->cap) {
    const size_t ncap = b->cap ? 2 * b->cap : 16;
    size_t* p = datamunge_realloc(b->data, 2 * ncap * sizeof *p);
    if (!p) return 0;
    b->data = p;
    b->cap = ncap;
  }
  b->data[2 * b->count] = u;
  b->data[2 * b->count + 1] = v;
  ++b->count;
  return 1;
}

static datamunge_status finish_edges(edgebuf* b, int ok, size_t** edges, size_t* count) {
  if (!ok) {
    datamunge_free(b->data);
    *edges = NULL;
    *count = 0;
    return no_memory();
  }
  *edges = b->data;
  *count = b->count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_grid_graph_edges(size_t rows, size_t cols, size_t** edges, size_t* count) {
  edgebuf b = {NULL, 0, 0};
  int ok = 1;
  for (size_t r = 0; r < rows && ok; ++r)
    for (size_t c = 0; c < cols && ok; ++c) {
      if (c + 1 < cols) ok = push_edge(&b, r * cols + c, r * cols + c + 1);
      if (ok && r + 1 < rows) ok = push_edge(&b, r * cols + c, (r + 1) * cols + c);
    }
  return finish_edges(&b, ok, edges, count);
}

datamunge_status datamunge_algorithms_knight_graph_edges(size_t rows, size_t cols, size_t** edges, size_t* count) {
  edgebuf b = {NULL, 0, 0};
  int ok = 1;
  static const int dr[4] = {1, 1, 2, 2}, dc[4] = {-2, 2, -1, 1};
  for (size_t r = 0; r < rows && ok; ++r)
    for (size_t c = 0; c < cols && ok; ++c)
      for (int k = 0; k < 4 && ok; ++k) {
        const long rr = (long)r + dr[k], cc = (long)c + dc[k];
        if (rr < (long)rows && cc >= 0 && cc < (long)cols) ok = push_edge(&b, r * cols + c, (size_t)rr * cols + (size_t)cc);
      }
  return finish_edges(&b, ok, edges, count);
}

datamunge_status datamunge_algorithms_complete_graph_edges(size_t n, size_t** edges, size_t* count) {
  edgebuf b = {NULL, 0, 0};
  int ok = 1;
  for (size_t u = 0; u < n && ok; ++u)
    for (size_t v = u + 1; v < n && ok; ++v) ok = push_edge(&b, u, v);
  return finish_edges(&b, ok, edges, count);
}

/* ---- adjacency (CSR, each list sorted and deduplicated) ---- */

typedef struct adjacency {
  size_t* offsets; /* n + 1 */
  size_t* items;
} adjacency;

static int cmp_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : (y < x ? 1 : 0);
}

static void adjacency_free(adjacency* a) {
  datamunge_free(a->offsets);
  datamunge_free(a->items);
}

static datamunge_status build_adjacency(size_t n, const size_t* edges, size_t m, bool directed, adjacency* a) {
  a->offsets = NULL;
  a->items = NULL;
  for (size_t k = 0; k < m; ++k)
    if (edges[2 * k] >= n || edges[2 * k + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backtracking: edge endpoint out of range");
  const size_t slots = directed ? m : 2 * m;
  a->offsets = datamunge_calloc(n + 1, sizeof(size_t));
  a->items = datamunge_alloc((slots ? slots : 1) * sizeof(size_t));
  size_t* fill = datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!a->offsets || !a->items || !fill) {
    datamunge_free(fill);
    adjacency_free(a);
    return no_memory();
  }
  for (size_t k = 0; k < m; ++k) {
    ++a->offsets[edges[2 * k] + 1];
    if (!directed) ++a->offsets[edges[2 * k + 1] + 1];
  }
  for (size_t v = 0; v < n; ++v) a->offsets[v + 1] += a->offsets[v];
  for (size_t v = 0; v < n; ++v) fill[v] = a->offsets[v];
  for (size_t k = 0; k < m; ++k) {
    const size_t u = edges[2 * k], v = edges[2 * k + 1];
    a->items[fill[u]++] = v;
    if (!directed) a->items[fill[v]++] = u;
  }
  /* sort, deduplicate and compact */
  size_t w = 0;
  for (size_t v = 0; v < n; ++v) {
    const size_t begin = a->offsets[v], end = a->offsets[v + 1];
    qsort(a->items + begin, end - begin, sizeof(size_t), cmp_size);
    a->offsets[v] = w;
    for (size_t i = begin; i < end; ++i)
      if (i == begin || a->items[i] != a->items[i - 1]) a->items[w++] = a->items[i];
  }
  a->offsets[n] = w;
  datamunge_free(fill);
  return DATAMUNGE_OK;
}

/* ---- simple paths ---- */

typedef struct path_ctx {
  const adjacency* a;
  char* on;
  size_t goal;
  uint64_t node_limit;
  datamunge_algorithms_SimplePathCount* out;
} path_ctx;

static void count_dfs(path_ctx* c, size_t u, size_t depth) {
  if (c->node_limit && c->out->nodes >= c->node_limit) return;
  ++c->out->nodes;
  c->out->max_depth = c->out->max_depth < depth ? depth : c->out->max_depth;
  if (u == c->goal) {
    ++c->out->paths;
    return;
  }
  c->on[u] = 1;
  bool extended = false;
  for (size_t i = c->a->offsets[u]; i < c->a->offsets[u + 1]; ++i) {
    const size_t v = c->a->items[i];
    if (!c->on[v]) {
      extended = true;
      count_dfs(c, v, depth + 1);
    }
  }
  if (!extended) ++c->out->dead_ends;
  c->on[u] = 0;
}

datamunge_status datamunge_algorithms_count_simple_paths(size_t n, const size_t* edges, size_t edge_count,
                                                         size_t start, size_t goal, bool directed, uint64_t node_limit,
                                                         datamunge_algorithms_SimplePathCount* out) {
  memset(out, 0, sizeof *out);
  if (start >= n || goal >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_simple_paths: vertex out of range");
  adjacency a;
  DATAMUNGE_TRY(build_adjacency(n, edges, edge_count, directed, &a));
  char* on = datamunge_calloc(n, 1);
  if (!on) {
    adjacency_free(&a);
    return no_memory();
  }
  path_ctx c = {&a, on, goal, node_limit, out};
  count_dfs(&c, start, 0);
  datamunge_free(on);
  adjacency_free(&a);
  return DATAMUNGE_OK;
}

/* ---- Hamiltonian path ---- */

typedef struct ham_ctx {
  const adjacency* a;
  size_t n;
  char* on;
  size_t* free_degree;
  char* seen;
  size_t* stack;
  size_t* next; /* stack of per-frame candidate lists (at most the adjacency size in all) */
  size_t next_top;
  datamunge_algorithms_BranchOrder order;
  bool prune;
  uint64_t node_limit;
  datamunge_algorithms_HamiltonianSearch* out;
} ham_ctx;

static bool completable(ham_ctx* c, size_t u, size_t remaining) {
  memset(c->seen, 0, c->n);
  size_t top = 0;
  c->stack[top++] = u;
  c->seen[u] = 1;
  size_t reached = 0;
  while (top > 0) {
    const size_t x = c->stack[--top];
    for (size_t i = c->a->offsets[x]; i < c->a->offsets[x + 1]; ++i) {
      const size_t y = c->a->items[i];
      if (!c->on[y] && !c->seen[y]) {
        c->seen[y] = 1;
        ++reached;
        c->stack[top++] = y;
      }
    }
  }
  return reached == remaining;
}

static void visit(ham_ctx* c, size_t v) {
  c->on[v] = 1;
  for (size_t i = c->a->offsets[v]; i < c->a->offsets[v + 1]; ++i) --c->free_degree[c->a->items[i]];
  c->out->path[c->out->path_size++] = v;
}

static void unvisit(ham_ctx* c, size_t v) {
  c->on[v] = 0;
  for (size_t i = c->a->offsets[v]; i < c->a->offsets[v + 1]; ++i) ++c->free_degree[c->a->items[i]];
  --c->out->path_size;
  ++c->out->backtracks;
}

static bool ham_dfs(ham_ctx* c, size_t u) {
  if (c->node_limit && c->out->nodes >= c->node_limit) {
    c->out->hit_limit = true;
    return false;
  }
  ++c->out->nodes;
  if (c->out->path_size == c->n) return true;
  if (c->prune && !completable(c, u, c->n - c->out->path_size)) {
    ++c->out->pruned;
    return false;
  }
  size_t* next = c->next + c->next_top;
  size_t count = 0;
  for (size_t i = c->a->offsets[u]; i < c->a->offsets[u + 1]; ++i)
    if (!c->on[c->a->items[i]]) next[count++] = c->a->items[i];
  if (c->order == DATAMUNGE_ALGORITHMS_BRANCH_ORDER_FEWEST_ONWARD)
    for (size_t i = 1; i < count; ++i) { /* stable insertion sort by free degree */
      const size_t x = next[i];
      size_t j = i;
      while (j > 0 && c->free_degree[x] < c->free_degree[next[j - 1]]) {
        next[j] = next[j - 1];
        --j;
      }
      next[j] = x;
    }
  c->next_top += count;
  bool result = false;
  for (size_t i = 0; i < count; ++i) {
    const size_t v = next[i];
    visit(c, v);
    if (ham_dfs(c, v)) {
      result = true;
      break;
    }
    unvisit(c, v);
    if (c->out->hit_limit) break;
  }
  c->next_top -= count;
  return result;
}

void datamunge_algorithms_HamiltonianSearch_free(datamunge_algorithms_HamiltonianSearch* s) {
  if (!s) return;
  datamunge_free(s->path);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_algorithms_hamiltonian_path(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                       datamunge_algorithms_BranchOrder order, bool prune,
                                                       uint64_t node_limit,
                                                       datamunge_algorithms_HamiltonianSearch* out) {
  memset(out, 0, sizeof *out);
  if (start >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hamiltonian_path: start out of range");
  adjacency a;
  DATAMUNGE_TRY(build_adjacency(n, edges, edge_count, false, &a));
  datamunge_status st = DATAMUNGE_OK;
  ham_ctx c;
  c.a = &a;
  c.n = n;
  c.order = order;
  c.prune = prune;
  c.node_limit = node_limit;
  c.out = out;
  c.on = datamunge_calloc(n, 1);
  c.seen = datamunge_calloc(n, 1);
  c.free_degree = datamunge_alloc(n * sizeof(size_t));
  c.stack = datamunge_alloc(n * sizeof(size_t));
  c.next = datamunge_alloc((a.offsets[n] ? a.offsets[n] : 1) * sizeof(size_t));
  c.next_top = 0;
  out->path = datamunge_alloc(n * sizeof(size_t));
  if (!c.on || !c.seen || !c.free_degree || !c.stack || !c.next || !out->path) {
    st = no_memory();
    goto done;
  }
  for (size_t v = 0; v < n; ++v) c.free_degree[v] = a.offsets[v + 1] - a.offsets[v];
  visit(&c, start);
  out->found = ham_dfs(&c, start);
  if (!out->found) {
    datamunge_free(out->path);
    out->path = NULL;
    out->path_size = 0;
  }
done:
  datamunge_free(c.on);
  datamunge_free(c.seen);
  datamunge_free(c.free_degree);
  datamunge_free(c.stack);
  datamunge_free(c.next);
  adjacency_free(&a);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HamiltonianSearch_free(out);
  return st;
}
