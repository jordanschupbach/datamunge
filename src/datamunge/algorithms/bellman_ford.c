/** @file bellman_ford.c
 *  @brief Bellman-Ford in passes and in queue form, with negative-cycle extraction.
 */
#include <datamunge/algorithms/bellman_ford.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_BellmanFordResult bf_result;
typedef datamunge_algorithms_WeightedEdge bf_edge;

#define BF_NONE DATAMUNGE_ALGORITHMS_NO_PREDECESSOR
#define BF_VECTOR_MAX "cannot create std::vector larger than max_size()"

void datamunge_algorithms_BellmanFordResult_free(bf_result* r) {
  if (!r) return;
  datamunge_free(r->distance);
  datamunge_free(r->predecessor);
  datamunge_free(r->negative_cycle);
  datamunge_free(r->relaxations_per_pass);
  memset(r, 0, sizeof *r);
}

static datamunge_status bf_validate(size_t n, const bf_edge* edges, size_t m, size_t source, const char* name) {
  if (source >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: source vertex out of range", name);
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: edge endpoint out of range", name);
  return DATAMUNGE_OK;
}

/** @brief Allocates distance/predecessor (infinity / none) and sets distance[source] = 0. */
static datamunge_status bf_init(bf_result* r, size_t n, size_t source) {
  memset(r, 0, sizeof *r);
  if (n > (size_t)PTRDIFF_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, BF_VECTOR_MAX);
  r->n = n;
  r->distance = (double*)datamunge_alloc(n * sizeof(double));
  r->predecessor = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!r->distance || !r->predecessor) return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
  for (size_t i = 0; i < n; ++i) {
    r->distance[i] = INFINITY;
    r->predecessor[i] = BF_NONE;
  }
  r->distance[source] = 0.0;
  return DATAMUNGE_OK;
}

static datamunge_status bf_push_pass(bf_result* r, size_t* cap, size_t relaxed) {
  if (r->passes == *cap) {
    const size_t next = *cap ? *cap * 2 : 8;
    size_t* p = (size_t*)datamunge_realloc(r->relaxations_per_pass, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
    r->relaxations_per_pass = p;
    *cap = next;
  }
  r->relaxations_per_pass[r->passes++] = relaxed;
  return DATAMUNGE_OK;
}

/** @brief Follows predecessors back from @p v (downstream of a negative cycle) and stores the cycle
 *         in edge order (empty if the pointers do not close a cycle). */
static datamunge_status bf_extract_cycle(const size_t* pred, size_t n, size_t v, size_t** cycle, size_t* size) {
  *cycle = NULL;
  *size = 0;
  for (size_t k = 0; k < n && pred[v] != BF_NONE; ++k) v = pred[v];
  size_t* c = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
  size_t count = 0;
  c[count++] = v;
  size_t u = pred[v];
  for (; u != v && u != BF_NONE && count <= n; u = pred[u]) c[count++] = u;
  if (u != v) {
    datamunge_free(c);
    return DATAMUNGE_OK;
  }
  for (size_t i = 0, j = count - 1; i < j; ++i, --j) {
    const size_t t = c[i];
    c[i] = c[j];
    c[j] = t;
  }
  *cycle = c;
  *size = count;
  return DATAMUNGE_OK;
}

static datamunge_status bf_passes(size_t n, const bf_edge* edges, size_t m, size_t source, bf_result* r) {
  DATAMUNGE_TRY(bf_init(r, n, source));
  size_t cap = 0;
  for (size_t iter = 1; iter < n; ++iter) {
    size_t relaxed = 0;
    for (size_t i = 0; i < m; ++i) {
      const size_t u = edges[i].u, v = edges[i].v;
      const double w = edges[i].weight;
      ++r->edge_checks;
      if (r->distance[u] != INFINITY && r->distance[u] + w < r->distance[v]) {
        r->distance[v] = r->distance[u] + w;
        r->predecessor[v] = u;
        ++relaxed;
      }
    }
    DATAMUNGE_TRY(bf_push_pass(r, &cap, relaxed));
    if (relaxed == 0) break;
  }
  for (size_t i = 0; i < m; ++i) {
    const size_t u = edges[i].u, v = edges[i].v;
    const double w = edges[i].weight;
    if (r->distance[u] != INFINITY && r->distance[u] + w < r->distance[v]) {
      r->has_negative_cycle = true;
      r->predecessor[v] = u;
      DATAMUNGE_TRY(bf_extract_cycle(r->predecessor, n, v, &r->negative_cycle, &r->negative_cycle_size));
      break;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bellman_ford(size_t n, const bf_edge* edges, size_t edge_count, size_t source,
                                                   bf_result* out) {
  DATAMUNGE_TRY(bf_validate(n, edges, edge_count, source, "bellman_ford"));
  bf_result r;
  const datamunge_status st = bf_passes(n, edges, edge_count, source, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BellmanFordResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

typedef struct bf_queue_work {
  size_t* offset; /* n + 1 CSR offsets */
  size_t* target;
  double* weight;
  size_t* depth;
  size_t* current;
  size_t* next;
  char* queued;
} bf_queue_work;

static void bf_queue_work_free(bf_queue_work* w) {
  datamunge_free(w->offset);
  datamunge_free(w->target);
  datamunge_free(w->weight);
  datamunge_free(w->depth);
  datamunge_free(w->current);
  datamunge_free(w->next);
  datamunge_free(w->queued);
}

static datamunge_status bf_queue(size_t n, const bf_edge* edges, size_t m, size_t source, bf_queue_work* w,
                                 bf_result* r) {
  /* The C++ built a vector of n adjacency vectors (24 bytes each) first. */
  if (n > (size_t)PTRDIFF_MAX / 24) return datamunge_error(DATAMUNGE_LENGTH_ERROR, BF_VECTOR_MAX);
  w->offset = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  w->target = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  w->weight = (double*)datamunge_alloc((m ? m : 1) * sizeof(double));
  if (!w->offset || !w->target || !w->weight) return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
  for (size_t i = 0; i < m; ++i) ++w->offset[edges[i].u + 1];
  for (size_t u = 0; u < n; ++u) w->offset[u + 1] += w->offset[u];
  {
    size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!fill) return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
    memcpy(fill, w->offset, n * sizeof(size_t));
    for (size_t i = 0; i < m; ++i) {
      const size_t at = fill[edges[i].u]++;
      w->target[at] = edges[i].v;
      w->weight[at] = edges[i].weight;
    }
    datamunge_free(fill);
  }
  DATAMUNGE_TRY(bf_init(r, n, source));
  w->depth = (size_t*)datamunge_calloc(n, sizeof(size_t));
  w->current = (size_t*)datamunge_alloc(n * sizeof(size_t));
  w->next = (size_t*)datamunge_alloc(n * sizeof(size_t));
  w->queued = (char*)datamunge_calloc(n, 1);
  if (!w->depth || !w->current || !w->next || !w->queued)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "bellman_ford: out of memory");
  size_t cap = 0, current_size = 1, next_size = 0;
  w->current[0] = source;
  while (current_size) {
    next_size = 0;
    size_t relaxed = 0;
    for (size_t i = 0; i < current_size; ++i) w->queued[w->current[i]] = 0;
    for (size_t i = 0; i < current_size; ++i) {
      const size_t u = w->current[i];
      for (size_t e = w->offset[u]; e < w->offset[u + 1]; ++e) {
        const size_t v = w->target[e];
        const double wt = w->weight[e];
        ++r->edge_checks;
        if (r->distance[u] + wt < r->distance[v]) {
          r->distance[v] = r->distance[u] + wt;
          r->predecessor[v] = u;
          w->depth[v] = w->depth[u] + 1;
          ++relaxed;
          if (w->depth[v] >= n) { /* a path with n edges repeats a vertex: a negative cycle */
            r->has_negative_cycle = true;
            DATAMUNGE_TRY(bf_extract_cycle(r->predecessor, n, v, &r->negative_cycle, &r->negative_cycle_size));
            if (!r->negative_cycle_size) {
              bf_result again;
              const datamunge_status st = bf_passes(n, edges, m, source, &again);
              if (st != DATAMUNGE_OK) {
                datamunge_algorithms_BellmanFordResult_free(&again);
                return st;
              }
              r->negative_cycle = again.negative_cycle;
              r->negative_cycle_size = again.negative_cycle_size;
              again.negative_cycle = NULL;
              datamunge_algorithms_BellmanFordResult_free(&again);
            }
            return bf_push_pass(r, &cap, relaxed);
          }
          if (!w->queued[v]) {
            w->queued[v] = 1;
            w->next[next_size++] = v;
          }
        }
      }
    }
    DATAMUNGE_TRY(bf_push_pass(r, &cap, relaxed));
    size_t* t = w->current;
    w->current = w->next;
    w->next = t;
    current_size = next_size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bellman_ford_queue(size_t n, const bf_edge* edges, size_t edge_count,
                                                         size_t source, bf_result* out) {
  DATAMUNGE_TRY(bf_validate(n, edges, edge_count, source, "bellman_ford_queue"));
  bf_queue_work w;
  memset(&w, 0, sizeof w);
  bf_result r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = bf_queue(n, edges, edge_count, source, &w, &r);
  bf_queue_work_free(&w);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BellmanFordResult_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bellman_ford_path_to(const double* distance, const size_t* predecessor,
                                                           size_t n, size_t target, size_t** path,
                                                           size_t* path_size) {
  if (target >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shortest_path_to: target out of range");
  *path = NULL;
  *path_size = 0;
  if (distance[target] == INFINITY) return DATAMUNGE_OK;
  size_t* p = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "shortest_path_to: out of memory");
  size_t count = 0;
  for (size_t v = target; v != BF_NONE; v = predecessor[v]) {
    p[count++] = v;
    if (count > n) { /* the tree contains a cycle */
      datamunge_free(p);
      return DATAMUNGE_OK;
    }
  }
  for (size_t i = 0, j = count - 1; i < j; ++i, --j) {
    const size_t t = p[i];
    p[i] = p[j];
    p[j] = t;
  }
  *path = p;
  *path_size = count;
  return DATAMUNGE_OK;
}
