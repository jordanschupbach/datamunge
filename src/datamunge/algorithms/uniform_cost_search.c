/** @file uniform_cost_search.c
 *  @brief Binary-heap Dijkstra over (distance, vertex) keys with early goal exit. */
#include <datamunge/algorithms/uniform_cost_search.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

/** @brief Frontier entry, ordered by (cost, vertex). */
typedef struct item {
  double c;
  int u;
} item;

/** @brief Strict (cost, vertex) lexicographic order. */
static int less(item a, item b) { return a.c < b.c || (!(b.c < a.c) && a.u < b.u); }

/** @brief Pushes onto a min-heap. */
static void heap_push(item* h, size_t* n, item x) {
  size_t i = (*n)++;
  while (i) {
    size_t p = (i - 1) / 2;
    if (!less(x, h[p])) break;
    h[i] = h[p];
    i = p;
  }
  h[i] = x;
}

/** @brief Pops the minimum of a nonempty min-heap. */
static item heap_pop(item* h, size_t* n) {
  item top = h[0];
  item x = h[--*n];
  size_t i = 0;
  for (;;) {
    size_t l = 2 * i + 1;
    if (l >= *n) break;
    size_t m = l + 1 < *n && less(h[l + 1], h[l]) ? l + 1 : l;
    if (!less(h[m], x)) break;
    h[i] = h[m];
    i = m;
  }
  if (*n) h[i] = x;
  return top;
}

void datamunge_algorithms_UniformCostResult_free(datamunge_algorithms_UniformCostResult* r) {
  if (!r) return;
  datamunge_free(r->path);
  datamunge_free(r->settled);
  datamunge_free(r->settled_costs);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_uniform_cost_search(int n, size_t rows, const size_t* offsets,
                                                          const datamunge_algorithms_UniformCostEdge* edges, int start,
                                                          int goal, datamunge_algorithms_UniformCostResult* out) {
  memset(out, 0, sizeof *out);
  if (n <= 0 || rows != (size_t)n || start < 0 || start >= n || goal < 0 || goal >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UCS shape/endpoints");
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "UCS vertices");
  size_t count = 0;
  for (size_t u = 0; u < rows; ++u)
    for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) {
      int v = edges[e].to;
      double w = edges[e].weight;
      if (v < 0 || v >= n || !isfinite(w) || w < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UCS edge");
      if (++count > 10000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "UCS edges");
    }
  const size_t N = (size_t)n;
  datamunge_algorithms_UniformCostResult r;
  memset(&r, 0, sizeof r);
  double* dist = (double*)datamunge_alloc(N * sizeof(double));
  int* parent = (int*)datamunge_alloc(N * sizeof(int));
  unsigned char* done = (unsigned char*)datamunge_calloc(N, 1);
  /* Each vertex enters the frontier at most once per strict improvement: bounded by edges + 1. */
  item* heap = (item*)datamunge_alloc((count + 1) * sizeof(item));
  r.settled = (int*)datamunge_alloc(N * sizeof(int));
  r.settled_costs = (double*)datamunge_alloc(N * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!dist || !parent || !done || !heap || !r.settled || !r.settled_costs) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done_label;
  }
  for (size_t i = 0; i < N; ++i) {
    dist[i] = INFINITY;
    parent[i] = -1;
  }
  size_t hn = 0;
  dist[start] = 0;
  item s0 = {0, start};
  heap_push(heap, &hn, s0);
  while (hn) {
    item top = heap_pop(heap, &hn);
    double c = top.c;
    int u = top.u;
    if (done[u]) continue;
    done[u] = 1;
    ++r.expanded;
    r.settled[r.settled_size] = u;
    r.settled_costs[r.settled_size++] = c;
    if (u == goal) {
      r.found = 1;
      r.cost = c;
      size_t len = 0;
      for (int v = goal; v != -1; v = parent[v]) ++len;
      r.path = (int*)datamunge_alloc(len * sizeof(int));
      if (!r.path) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        goto done_label;
      }
      r.path_size = len;
      for (int v = goal; v != -1; v = parent[v]) r.path[--len] = v;
      goto done_label;
    }
    for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) {
      int v = edges[e].to;
      double w = edges[e].weight;
      ++r.edge_checks;
      if (!done[v]) {
        double next = c + w;
        if (!isfinite(next)) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "UCS cost overflow");
          goto done_label;
        }
        if (next < dist[v]) {
          dist[v] = next;
          parent[v] = u;
          item x = {next, v};
          heap_push(heap, &hn, x);
          ++r.relaxations;
        }
      }
    }
  }
done_label:
  datamunge_free(dist);
  datamunge_free(parent);
  datamunge_free(done);
  datamunge_free(heap);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_UniformCostResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

static const datamunge_algorithms_UniformCostExampleEdge example_edges[12] = {
    {0, 1, 2}, {0, 2, 3}, {1, 3, 2}, {2, 3, 1}, {3, 4, 4},  {3, 5, 2},
    {4, 5, 5}, {5, 6, 3}, {6, 7, 2}, {7, 8, 2}, {8, 9, 2}, {6, 9, 10}};

const datamunge_algorithms_UniformCostExampleEdge* datamunge_algorithms_uniform_cost_example_edges(size_t* count) {
  if (count) *count = 12;
  return example_edges;
}
