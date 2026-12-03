/** @file floyd_warshall.c
 *  @brief Shared checked in-place sweeps, stage snapshots and bounded next-hop queries.
 */
#include <datamunge/algorithms/floyd_warshall.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#define FW_INF ((double)INFINITY)

static datamunge_status fw_product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Floyd-Warshall: product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status fw_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Floyd-Warshall: sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status fw_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Floyd-Warshall: out of memory"); }

static datamunge_status fw_prepare(size_t n, const datamunge_algorithms_FloydWarshallEdge* edges, size_t edge_count,
                                   size_t* square, size_t* cube) {
  for (size_t e = 0; e < edge_count; ++e) {
    if (edges[e].from >= n || edges[e].to >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "floyd_warshall: edge endpoint out of range");
    if (!isfinite(edges[e].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "floyd_warshall: edge weights must be finite");
  }
  DATAMUNGE_TRY(fw_product(n, n, square));
  DATAMUNGE_TRY(fw_product(*square, n, cube));
  if (n > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)) || n > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Floyd-Warshall: matrix container limit");
  return DATAMUNGE_OK;
}

/** @brief Records one stage snapshot when @p t is not NULL. */
static void fw_stage(datamunge_algorithms_FloydWarshallTrace* t, const datamunge_algorithms_AllPairsShortestPaths* r,
                     size_t square) {
  if (!t) return;
  if (square) {
    memcpy(t->stage_distance + t->stage_count * square, r->distance, square * sizeof(double));
    memcpy(t->stage_next + t->stage_count * square, r->next, square * sizeof(size_t));
  }
  ++t->stage_count;
}

static datamunge_status fw_kernel(size_t n, const datamunge_algorithms_FloydWarshallEdge* edges, size_t edge_count,
                                  size_t square, datamunge_algorithms_AllPairsShortestPaths* r,
                                  datamunge_algorithms_FloydWarshallWork* w, datamunge_algorithms_FloydWarshallTrace* t) {
  memset(r, 0, sizeof *r);
  memset(w, 0, sizeof *w);
  w->vertices = n;
  w->edges = edge_count;
  w->matrix_cells = square;
  r->n = n;
  r->distance = (double*)datamunge_alloc(square ? square * sizeof(double) : 1);
  r->next = (size_t*)datamunge_alloc(square ? square * sizeof(size_t) : 1);
  if (!r->distance || !r->next) {
    datamunge_algorithms_AllPairsShortestPaths_free(r);
    return fw_oom();
  }
  double* D = r->distance;
  size_t* N = r->next;
  for (size_t c = 0; c < square; ++c) {
    D[c] = FW_INF;
    N[c] = DATAMUNGE_ALGORITHMS_NO_VERTEX;
  }
  for (size_t i = 0; i < n; ++i) D[i * n + i] = 0.;
  for (size_t e = 0; e < edge_count; ++e) {
    const size_t from = edges[e].from, to = edges[e].to;
    if (edges[e].weight < D[from * n + to]) {
      D[from * n + to] = edges[e].weight;
      N[from * n + to] = to;
      ++w->seed_improvements;
    }
  }
  fw_stage(t, r, square);
  size_t relax_cap = 0;
  for (size_t k = 0; k < n; ++k) {
    for (size_t i = 0; i < n; ++i) {
      ++w->row_checks;
      if (D[i * n + k] == FW_INF) {
        ++w->skipped_rows;
        continue;
      }
      for (size_t j = 0; j < n; ++j) {
        ++w->column_checks;
        if (D[k * n + j] == FW_INF) {
          ++w->skipped_columns;
          continue;
        }
        const double left = D[i * n + k], right = D[k * n + j], candidate = left + right;
        if (!isfinite(candidate)) {
          datamunge_algorithms_AllPairsShortestPaths_free(r);
          return datamunge_error(DATAMUNGE_OVERFLOW, "Floyd-Warshall: nonfinite candidate sum");
        }
        ++w->candidates;
        if (candidate < D[i * n + j]) {
          const size_t hop = N[i * n + k];
          if (t) {
            if (t->relaxation_count == relax_cap) {
              const size_t next = relax_cap ? relax_cap * 2 : 64;
              datamunge_algorithms_FloydWarshallRelaxation* p =
                  (datamunge_algorithms_FloydWarshallRelaxation*)datamunge_realloc(t->relaxations, next * sizeof *p);
              if (!p) {
                datamunge_algorithms_AllPairsShortestPaths_free(r);
                return fw_oom();
              }
              t->relaxations = p;
              relax_cap = next;
            }
            datamunge_algorithms_FloydWarshallRelaxation* x = &t->relaxations[t->relaxation_count++];
            x->k = k;
            x->from = i;
            x->to = j;
            x->previous = D[i * n + j];
            x->left = left;
            x->right = right;
            x->candidate = candidate;
            x->previous_next = N[i * n + j];
            x->next = hop;
          }
          D[i * n + j] = candidate;
          N[i * n + j] = hop;
          ++w->relaxations;
        }
      }
    }
    fw_stage(t, r, square);
  }
  for (size_t i = 0; i < n; ++i) {
    ++w->diagonal_checks;
    if (D[i * n + i] < 0) {
      r->has_negative_cycle = true;
      break;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AllPairsShortestPaths_free(datamunge_algorithms_AllPairsShortestPaths* r) {
  if (!r) return;
  datamunge_free(r->distance);
  datamunge_free(r->next);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_FloydWarshallTrace_free(datamunge_algorithms_FloydWarshallTrace* t) {
  if (!t) return;
  datamunge_free(t->edges);
  datamunge_algorithms_AllPairsShortestPaths_free(&t->result);
  datamunge_free(t->stage_distance);
  datamunge_free(t->stage_next);
  datamunge_free(t->relaxations);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_floyd_warshall_work(size_t n, const datamunge_algorithms_FloydWarshallEdge* edges,
                                                          size_t edge_count,
                                                          datamunge_algorithms_AllPairsShortestPaths* result,
                                                          datamunge_algorithms_FloydWarshallWork* work) {
  size_t square = 0, cube = 0;
  DATAMUNGE_TRY(fw_prepare(n, edges, edge_count, &square, &cube));
  datamunge_algorithms_AllPairsShortestPaths r;
  datamunge_algorithms_FloydWarshallWork w;
  DATAMUNGE_TRY(fw_kernel(n, edges, edge_count, square, &r, &w, NULL));
  *result = r;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_floyd_warshall_trace_entries(size_t n, size_t edge_count, size_t* out) {
  size_t square = 0, cube = 0, two_n = 0, two_sq = 0, matrix = 0, a = 0, b = 0, c = 0, d = 0, e = 0;
  /* Checks run in the order the C++ original evaluated them with GCC (right-to-left arguments),
   * so the reported error is the same: E + M + ((n + 1)(1 + M) + n^3). */
  DATAMUNGE_TRY(fw_product(n, n, &square));
  DATAMUNGE_TRY(fw_product(square, n, &cube));
  DATAMUNGE_TRY(fw_product(2, square, &two_sq));
  DATAMUNGE_TRY(fw_product(2, n, &two_n));
  DATAMUNGE_TRY(fw_add(two_n, two_sq, &matrix));
  DATAMUNGE_TRY(fw_add(1, matrix, &c));
  DATAMUNGE_TRY(fw_add(n, 1, &b));
  DATAMUNGE_TRY(fw_product(b, c, &d));
  DATAMUNGE_TRY(fw_add(d, cube, &e));
  DATAMUNGE_TRY(fw_add(edge_count, matrix, &a));
  return fw_add(a, e, out);
}

datamunge_status datamunge_algorithms_floyd_warshall_trace(size_t n, const datamunge_algorithms_FloydWarshallEdge* edges,
                                                           size_t edge_count, size_t cap,
                                                           datamunge_algorithms_FloydWarshallTrace* out) {
  size_t square = 0, cube = 0, bound = 0, stages = 0;
  DATAMUNGE_TRY(fw_prepare(n, edges, edge_count, &square, &cube));
  DATAMUNGE_TRY(datamunge_algorithms_floyd_warshall_trace_entries(n, edge_count, &bound));
  DATAMUNGE_TRY(fw_add(n, 1, &stages));
  if ((cap && bound > cap) || stages > (size_t)PTRDIFF_MAX / 56 ||
      cube > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FloydWarshallRelaxation))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Floyd-Warshall: complete trace entry cap or container limit");
  datamunge_algorithms_FloydWarshallTrace t;
  memset(&t, 0, sizeof t);
  size_t snapshot = 0;
  if (fw_product(stages, square, &snapshot) != DATAMUNGE_OK || snapshot > (size_t)PTRDIFF_MAX / sizeof(double))
    return fw_oom();
  t.edges = (datamunge_algorithms_FloydWarshallEdge*)datamunge_alloc(edge_count ? edge_count * sizeof *edges : 1);
  t.stage_distance = (double*)datamunge_alloc(snapshot ? snapshot * sizeof(double) : 1);
  t.stage_next = (size_t*)datamunge_alloc(snapshot ? snapshot * sizeof(size_t) : 1);
  if (!t.edges || !t.stage_distance || !t.stage_next) {
    datamunge_algorithms_FloydWarshallTrace_free(&t);
    return fw_oom();
  }
  if (edge_count) memcpy(t.edges, edges, edge_count * sizeof *edges);
  t.edge_count = edge_count;
  const datamunge_status st = fw_kernel(n, edges, edge_count, square, &t.result, &t.work, &t);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FloydWarshallTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status fw_validate(const datamunge_algorithms_FloydWarshallMatrices* m, size_t* out) {
  const size_t n = m->distance_rows;
  if (m->next_rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: next matrix dimension mismatch");
  for (size_t i = 0; i < n; ++i)
    if (m->distance_widths[i] != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: distance matrix not square");
  for (size_t i = 0; i < n; ++i)
    if (m->next_widths[i] != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: next matrix not square");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double d = m->distance[i][j];
      if (!isfinite(d) && d != FW_INF)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: invalid distance");
    }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const size_t v = m->next[i][j];
      if (v != DATAMUNGE_ALGORITHMS_NO_VERTEX && v >= n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: hop out of range");
    }
  *out = n;
  return DATAMUNGE_OK;
}

static bool fw_unbounded(const datamunge_algorithms_FloydWarshallMatrices* m, size_t i, size_t j) {
  for (size_t k = 0; k < m->distance_rows; ++k)
    if (m->distance[k][k] < 0 && m->distance[i][k] != FW_INF && m->distance[k][j] != FW_INF) return true;
  return false;
}

datamunge_status datamunge_algorithms_floyd_warshall_pair_status(datamunge_algorithms_FloydWarshallMatrices m,
                                                                 size_t i, size_t j,
                                                                 datamunge_algorithms_FloydWarshallPairStatus* out) {
  size_t n = 0;
  DATAMUNGE_TRY(fw_validate(&m, &n));
  if (i >= n || j >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Floyd-Warshall: query endpoint out of range");
  if (fw_unbounded(&m, i, j)) *out = DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNBOUNDED;
  else
    *out = m.distance[i][j] == FW_INF ? DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNREACHABLE
                                      : DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_FINITE;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_floyd_warshall_unbounded_pairs(datamunge_algorithms_FloydWarshallMatrices m,
                                                                     uint8_t** mask, size_t* count) {
  size_t n = 0, square = 0;
  DATAMUNGE_TRY(fw_validate(&m, &n));
  DATAMUNGE_TRY(fw_product(n, n, &square));
  uint8_t* out = NULL;
  if (square) {
    out = (uint8_t*)datamunge_calloc(square, 1);
    if (!out) return fw_oom();
  }
  for (size_t k = 0; k < n; ++k)
    if (m.distance[k][k] < 0)
      for (size_t i = 0; i < n; ++i)
        if (m.distance[i][k] != FW_INF)
          for (size_t j = 0; j < n; ++j)
            if (m.distance[k][j] != FW_INF) out[i * n + j] = 1;
  *mask = out;
  *count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_reconstruct_path(datamunge_algorithms_FloydWarshallMatrices m, size_t i,
                                                       size_t j, size_t** path, size_t* count) {
  size_t n = 0;
  DATAMUNGE_TRY(fw_validate(&m, &n));
  if (i >= n || j >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: endpoint out of range");
  if (fw_unbounded(&m, i, j))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "reconstruct_path: negative-cycle unbounded pair");
  *path = NULL;
  *count = 0;
  if (m.distance[i][j] == FW_INF) return DATAMUNGE_OK;
  if (i != j && m.next[i][j] == DATAMUNGE_ALGORITHMS_NO_VERTEX) return DATAMUNGE_OK;
  size_t* p = (size_t*)datamunge_alloc((n + 1) * sizeof *p);
  if (!p) return fw_oom();
  size_t len = 0;
  p[len++] = i;
  if (i == j) {
    *path = p;
    *count = len;
    return DATAMUNGE_OK;
  }
  size_t current = i;
  for (size_t moves = 0; moves < n; ++moves) {
    current = m.next[current][j];
    if (current == DATAMUNGE_ALGORITHMS_NO_VERTEX) {
      datamunge_free(p);
      return DATAMUNGE_OK;
    }
    p[len++] = current;
    if (current == j) {
      *path = p;
      *count = len;
      return DATAMUNGE_OK;
    }
  }
  datamunge_free(p);
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruct_path: cyclic next-hop chain");
}

void datamunge_algorithms_floyd_warshall_example_edges(datamunge_algorithms_FloydWarshallEdge* out) {
  static const datamunge_algorithms_FloydWarshallEdge example[DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_EXAMPLE_EDGES] = {
      {0, 1, 3}, {0, 2, 8}, {0, 4, -4}, {1, 3, 1}, {1, 4, 7}, {2, 1, 4}, {3, 0, 2}, {3, 2, -5}, {4, 3, 6}};
  memcpy(out, example, sizeof example);
}
