/** @file discovery.c
 *  @brief Native Gaussian conditional independence and PC-stable discovery. */
#include <datamunge/causal/discovery.h>

#include "dag_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Temporary matrices and vectors for conditional independence calculations. */
typedef struct CIWork {
  double* matrices; /**< Conditioning block followed by its lower Cholesky factor. */
  double* vectors;  /**< Two correlation vectors followed by their two solutions. */
} CIWork;

/** @brief Records allocation failure in a discovery routine. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "causal discovery: out of memory");
}

/** @brief Allocates workspace for the largest conditioning set under evaluation. */
static datamunge_status ci_create(CIWork* work, size_t capacity) {
  if (!capacity) return DATAMUNGE_OK;
  work->matrices = datamunge_calloc(capacity * capacity, 2 * sizeof(double));
  work->vectors = datamunge_calloc(capacity, 4 * sizeof(double));
  return work->matrices && work->vectors ? DATAMUNGE_OK : no_memory();
}

/** @brief Releases both temporary allocations, including a partially initialized workspace. */
static void ci_free(CIWork* work) {
  datamunge_free(work->matrices);
  datamunge_free(work->vectors);
}

/** @brief Clips roundoff beyond the two correlation endpoints. */
static double clamp_correlation(double value) {
  return value < -1.0 ? -1.0 : value > 1.0 ? 1.0 : value;
}

/** @brief Forms the Pearson matrix for selected columns, or every column when indices are NULL. */
static datamunge_status correlations(datamunge_cmat_f64 data, const size_t* columns, size_t n, double* result) {
  for (size_t i = 0; i < data.rows; ++i)
    for (size_t j = 0; j < data.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(data, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "causal model: nonfinite matrix entry");

  double* standardized = datamunge_calloc(data.rows, n * sizeof(double));
  if (!standardized) return no_memory();
  for (size_t j = 0; j < n; ++j) {
    const size_t col = columns ? columns[j] : j;
    long double sum = 0;
    for (size_t i = 0; i < data.rows; ++i) sum += datamunge_cmat_f64_get(data, i, col);
    const long double mean = sum / data.rows;
    long double ss = 0;
    for (size_t i = 0; i < data.rows; ++i) {
      const long double centered = datamunge_cmat_f64_get(data, i, col) - mean;
      ss += centered * centered;
    }
    if (!(ss > 0) || !isfinite(ss)) {
      datamunge_free(standardized);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI requires nonconstant columns");
    }
    const long double scale = sqrtl(ss);
    for (size_t i = 0; i < data.rows; ++i)
      standardized[i * n + j] = (double)((datamunge_cmat_f64_get(data, i, col) - mean) / scale);
  }
  for (size_t j = 0; j < n; ++j) {
    result[j * n + j] = 1.0;
    for (size_t k = 0; k < j; ++k) {
      double dot = 0;
      for (size_t i = 0; i < data.rows; ++i) dot += standardized[i * n + j] * standardized[i * n + k];
      result[j * n + k] = result[k * n + j] = clamp_correlation(dot);
    }
  }
  datamunge_free(standardized);
  return DATAMUNGE_OK;
}

/** @brief Computes an inner product in the original summation order. */
static double inner(const double* a, const double* b, size_t count) {
  double sum = 0;
  for (size_t i = 0; i < count; ++i) sum += a[i] * b[i];
  return sum;
}

/** @brief Tests partial correlation using the Schur complement of a conditioning block. */
static datamunge_status test_correlation(const double* r, size_t n, size_t rows, size_t x, size_t y,
    const size_t* given, size_t k, CIWork* work, datamunge_causal_GaussianCITest* out) {
  double partial = r[x * n + y];
  if (k) {
    double* block = work->matrices;
    double* lower = block + k * k;
    double* rx = work->vectors;
    double* ry = rx + k;
    double* bx = ry + k;
    double* by = bx + k;
    for (size_t i = 0; i < k; ++i) {
      rx[i] = r[x * n + given[i]];
      ry[i] = r[y * n + given[i]];
      for (size_t j = 0; j < k; ++j) block[i * k + j] = r[given[i] * n + given[j]];
    }
    int ok = 0;
    DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(block, k, k),
        datamunge_mat_f64_of(lower, k, k), &ok));
    const datamunge_cmat_f64 l = datamunge_cmat_f64_of(lower, k, k);
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(l, ok, datamunge_cvec_f64_of(rx, k), datamunge_vec_f64_of(bx, k)));
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(l, ok, datamunge_cvec_f64_of(ry, k), datamunge_vec_f64_of(by, k)));
    const double vx = 1 - inner(rx, bx, k), vy = 1 - inner(ry, by, k);
    if ((vy < vx ? vy : vx) <= 32 * DBL_EPSILON)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Gaussian CI has singular conditional variance");
    partial = (partial - inner(rx, by, k)) / sqrt(vx * vy);
  }
  partial = clamp_correlation(partial);
  const double z = fabs(atanh(partial)) * sqrt((double)(rows - k - 3));
  *out = (datamunge_causal_GaussianCITest){partial, erfc(z / 0x1.6a09e667f3bcdp+0)};
  return DATAMUNGE_OK;
}

/** @brief Checks that the square correlation matrix fits into a single object. */
static bool square_fits(size_t n) {
  return n > 0 && n <= (SIZE_MAX / sizeof(double)) / n;
}

/** @brief Validates distinct conditioning columns and copies their original ordering. */
static datamunge_status ci_columns(datamunge_cmat_f64 data, size_t x, size_t y, const size_t* given,
                                    size_t k, size_t* columns, size_t* conditional) {
  columns[0] = x;
  columns[1] = y;
  if (k) memcpy(columns + 2, given, k * sizeof(*given));
  const size_t n = k + 2;
  memcpy(conditional, columns, n * sizeof(*columns));
  qsort(conditional, n, sizeof(*conditional), dag_compare_nodes);
  if (conditional[n - 1] >= data.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI needs distinct valid columns");
  for (size_t i = 1; i < n; ++i)
    if (conditional[i - 1] == conditional[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI needs distinct valid columns");
  for (size_t i = 0; i < k; ++i) conditional[i] = i + 2;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_gaussian_ci_test(datamunge_cmat_f64 data, size_t x, size_t y,
    const size_t* given, size_t n_given, datamunge_causal_GaussianCITest* out) {
  if (data.rows < 4 || n_given >= data.rows - 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI needs more rows than the conditioning size plus three");
  const size_t n = n_given + 2;
  if (x == y || x >= data.cols || y >= data.cols || n > data.cols || (n_given && !given))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI needs distinct valid columns");
  if (!data.data || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Gaussian CI needs data and an output");
  if (!square_fits(n)) return no_memory();
  size_t* columns = datamunge_calloc(n, 2 * sizeof(size_t));
  if (!columns) return no_memory();

  datamunge_status status = ci_columns(data, x, y, given, n_given, columns, columns + n);
  if (status == DATAMUNGE_OK) {
    CIWork work = {0};
    double* r = datamunge_calloc(n * n, sizeof(double));
    status = r ? correlations(data, columns, n, r) : no_memory();
    if (status == DATAMUNGE_OK) status = ci_create(&work, n_given);
    if (status == DATAMUNGE_OK)
      status = test_correlation(r, n, data.rows, 0, 1, columns + n, n_given, &work, out);
    ci_free(&work);
    datamunge_free(r);
  }
  datamunge_free(columns);
  return status;
}

/** @brief Separator recorded when deleting one unordered edge. */
typedef struct Separator {
  size_t* members; /**< Sorted conditioning vertices. */
  size_t count;    /**< Number of members. */
} Separator;

/** @brief Scratch for skeleton search, orientation, and test statistics. */
typedef struct Search {
  datamunge_cmat_f64 data; /**< Input observations, borrowed. */
  size_t n;               /**< Number of vertices. */
  size_t cells;           /**< Number of cells in a square graph matrix. */
  double* r;              /**< Pearson correlation matrix. */
  unsigned char* edges;   /**< Directed adjacency and backing storage for four matrices. */
  unsigned char* frozen;  /**< Snapshot at the current conditioning depth. */
  unsigned char* proposals; /**< Candidate edge directions for a round. */
  unsigned char* conflicts; /**< Upper-triangular orientation conflicts. */
  Separator* separators;    /**< Upper-triangular conditioning sets for removed edges. */
  size_t* neighbors;        /**< Neighbor or common parent buffer, owning three arrays. */
  size_t* index;            /**< Lexicographic subset positions. */
  size_t* subset;           /**< Selected conditioning columns, or the orientation DFS stack. */
  unsigned char* seen;      /**< Visited mask for the orientation DFS. */
  CIWork ci;                /**< Conditional independence scratch. */
  size_t tests;             /**< Number of tests performed. */
  size_t orientation_conflicts; /**< Number of conflicting unordered edges. */
} Search;

/** @brief Allocates the fixed-size scratch arrays shared across search and orientation. */
static datamunge_status search_create(Search* s, size_t conditioning) {
  const size_t n = s->n, cells = s->cells;
  s->r = datamunge_calloc(cells, sizeof(double));
  s->edges = datamunge_calloc(cells, 4);
  s->separators = datamunge_calloc(cells, sizeof(Separator));
  s->neighbors = datamunge_calloc(n, 3 * sizeof(size_t));
  s->seen = datamunge_calloc(n, 1);
  if (!s->r || !s->edges || !s->separators || !s->neighbors || !s->seen) return no_memory();
  s->frozen = s->edges + cells;
  s->proposals = s->frozen + cells;
  s->conflicts = s->proposals + cells;
  s->index = s->neighbors + n;
  s->subset = s->index + n;
  return ci_create(&s->ci, conditioning);
}

/** @brief Releases workspace after either a completed fit or an early failure. */
static void search_free(Search* s) {
  if (s->separators)
    for (size_t i = 0; i < s->cells; ++i) datamunge_free(s->separators[i].members);
  datamunge_free(s->separators);
  datamunge_free(s->r);
  datamunge_free(s->edges);
  datamunge_free(s->neighbors);
  datamunge_free(s->seen);
  ci_free(&s->ci);
}

/** @brief Tests lexicographic subsets for one endpoint until the edge is removed or all fail. */
static datamunge_status test_subsets(Search* s, size_t i, size_t j, size_t k, size_t neighbors,
                                     datamunge_causal_PCOptions options, bool* removed) {
  for (size_t p = 0; p < k; ++p) s->index[p] = p;
  *removed = false;
  do {
    if (s->tests == options.max_tests)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PC-stable test budget exhausted");
    ++s->tests;
    for (size_t p = 0; p < k; ++p) s->subset[p] = s->neighbors[s->index[p]];
    datamunge_causal_GaussianCITest test;
    DATAMUNGE_TRY(test_correlation(s->r, s->n, s->data.rows, i, j, s->subset, k, &s->ci, &test));
    if (test.p_value <= options.alpha) continue;
    size_t* indices = k ? datamunge_alloc(k * sizeof(size_t)) : NULL;
    if (k && !indices) return no_memory();
    if (k) memcpy(indices, s->subset, k * sizeof(size_t));
    s->separators[i * s->n + j] = (Separator){indices, k};
    s->edges[i * s->n + j] = s->edges[j * s->n + i] = 0;
    *removed = true;
    break;
  } while (dag_next_subset(s->index, k, neighbors));
  return DATAMUNGE_OK;
}

/** @brief Removes edges using a frozen skeleton at each conditioning depth. */
static datamunge_status skeleton(Search* s, size_t depth, datamunge_causal_PCOptions options) {
  const size_t n = s->n;
  memset(s->edges, 1, s->cells);
  for (size_t i = 0; i < n; ++i) s->edges[i * n + i] = 0;
  for (size_t k = 0; k <= depth; ++k) {
    memcpy(s->frozen, s->edges, s->cells);
    bool eligible = false;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i + 1; j < n; ++j) {
        if (!s->frozen[i * n + j]) continue;
        const size_t endpoints[] = {i, j};
        for (size_t p = 0; p < (k ? 2u : 1u); ++p) {
          size_t count = 0;
          for (size_t c = 0; c < n; ++c)
            if (c != i && c != j && s->frozen[endpoints[p] * n + c]) s->neighbors[count++] = c;
          if (count < k) continue;
          eligible = true;
          bool removed;
          DATAMUNGE_TRY(test_subsets(s, i, j, k, count, options, &removed));
          if (removed) break;
        }
      }
    if (!eligible) break;
  }
  return DATAMUNGE_OK;
}

/** @brief Tests for a directed-only path, reusing the orientation worklist. */
static bool directed_path(Search* s, size_t start, size_t end) {
  const size_t n = s->n;
  memset(s->seen, 0, n);
  size_t count = 0;
  s->subset[count++] = start;
  s->seen[start] = 1;
  while (count) {
    const size_t u = s->subset[--count];
    if (u == end) return true;
    for (size_t v = 0; v < n; ++v)
      if (s->edges[u * n + v] && !s->edges[v * n + u] && !s->seen[v]) {
        s->seen[v] = 1;
        s->subset[count++] = v;
      }
  }
  return false;
}

/** @brief Applies arrow proposals in pair order, preserving conflicts as undirected edges. */
static bool apply_arrows(Search* s) {
  const size_t n = s->n;
  bool changed = false;
  for (size_t a = 0; a < n; ++a)
    for (size_t b = a + 1; b < n; ++b) {
      const size_t ab = a * n + b, ba = b * n + a;
      if (!s->edges[ab] || !s->edges[ba] || s->conflicts[ab]) continue;
      const bool forward = s->proposals[ab], backward = s->proposals[ba];
      if (!forward && !backward) continue;
      if ((forward && backward) || directed_path(s, forward ? b : a, forward ? a : b)) {
        s->conflicts[ab] = s->conflicts[ba] = 1;
        ++s->orientation_conflicts;
        continue;
      }
      s->edges[forward ? ba : ab] = 0;
      changed = true;
    }
  return changed;
}

/** @brief Checks Meek's R1, directed-path R2 and two-parent R3 rules. */
static bool meek_arrow(Search* s, size_t a, size_t b) {
  const unsigned char* edges = s->edges;
  const size_t n = s->n;
  if (directed_path(s, a, b)) return true;
  size_t count = 0;
  for (size_t c = 0; c < n; ++c) {
    if (edges[c * n + a] && !edges[a * n + c] && !edges[c * n + b] && !edges[b * n + c]) return true;
    if (edges[a * n + c] && edges[c * n + a] && edges[c * n + b] && !edges[b * n + c]) {
      for (size_t i = 0; i < count; ++i) {
        const size_t d = s->neighbors[i];
        if (!edges[c * n + d] && !edges[d * n + c]) return true;
      }
      s->neighbors[count++] = c;
    }
  }
  return false;
}

/** @brief Tests membership in a sorted separating set. */
static bool separator_contains(const Separator* set, size_t member) {
  return dag_parent_slot(datamunge_cvec_sz_of(set->members, set->count), member) != SIZE_MAX;
}

/** @brief Proposes unshielded colliders, then applies Meek rules until the graph stabilizes. */
static void orient(Search* s) {
  const size_t n = s->n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      if (s->edges[i * n + j]) continue;
      const Separator* set = &s->separators[i * n + j];
      for (size_t m = 0; m < n; ++m)
        if (s->edges[i * n + m] && s->edges[j * n + m] && !separator_contains(set, m))
          s->proposals[i * n + m] = s->proposals[j * n + m] = 1;
    }
  apply_arrows(s);
  do {
    memset(s->proposals, 0, s->cells);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        if (s->edges[i * n + j] && s->edges[j * n + i] && !s->conflicts[i * n + j])
          s->proposals[i * n + j] = meek_arrow(s, i, j);
  } while (apply_arrows(s));
}

/** @brief Extracts the identified arrows and remaining undirected pairs in vertex order. */
static datamunge_status make_result(const Search* s, datamunge_causal_PCResult* out) {
  const size_t n = s->n;
  size_t directed = 0, undirected = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (s->edges[i * n + j]) {
        if (!s->edges[j * n + i]) ++directed;
        else if (i < j) ++undirected;
      }
  datamunge_causal_PCResult result = {n, NULL, directed, NULL, undirected, s->tests, s->orientation_conflicts};
  if (directed) result.directed = datamunge_calloc(directed, sizeof(*result.directed));
  if (undirected) result.undirected = datamunge_calloc(undirected, sizeof(*result.undirected));
  if ((directed && !result.directed) || (undirected && !result.undirected)) {
    datamunge_causal_PCResult_free(&result);
    return no_memory();
  }
  directed = undirected = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (s->edges[i * n + j]) {
        if (!s->edges[j * n + i]) result.directed[directed++] = (datamunge_causal_DagEdge){i, j};
        else if (i < j) result.undirected[undirected++] = (datamunge_causal_DagEdge){i, j};
      }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_causal_PCOptions datamunge_causal_PCOptions_default(void) {
  return (datamunge_causal_PCOptions){0.01, 3, 100000};
}

void datamunge_causal_PCResult_free(datamunge_causal_PCResult* result) {
  if (!result) return;
  datamunge_free(result->directed);
  datamunge_free(result->undirected);
  *result = (datamunge_causal_PCResult){0};
}

datamunge_status datamunge_causal_pc_stable(datamunge_cmat_f64 data, const datamunge_causal_PCOptions* options,
                                          datamunge_causal_PCResult* out) {
  const datamunge_causal_PCOptions opts = options ? *options : datamunge_causal_PCOptions_default();
  if (data.rows < 4 || !data.cols || !data.data || !out || !(opts.alpha > 0 && opts.alpha < 1) || !opts.max_tests)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PC-stable needs at least four rows, variables and valid search options");
  const size_t n = data.cols;
  if (!square_fits(n)) return no_memory();
  size_t depth = opts.max_conditioning;
  if (depth > data.rows - 4) depth = data.rows - 4;
  if (depth > n - 1) depth = n - 1;
  Search search = {.data = data, .n = n, .cells = n * n};
  datamunge_status status = search_create(&search, depth);
  if (status == DATAMUNGE_OK) status = correlations(data, NULL, n, search.r);
  if (status == DATAMUNGE_OK) status = skeleton(&search, depth, opts);
  if (status == DATAMUNGE_OK) {
    orient(&search);
    status = make_result(&search, out);
  }
  search_free(&search);
  return status;
}

datamunge_status datamunge_causal_pc_diagram(size_t nodes,
    const datamunge_causal_DagEdge* directed, size_t n_directed, const datamunge_causal_DagEdge* undirected,
    size_t n_undirected, const datamunge_plot_DiagramPoint* positions, size_t n_positions,
    const datamunge_text* labels, size_t n_labels, datamunge_plot_Diagram** out) {
  datamunge_causal_DAG* graph = NULL;
  DATAMUNGE_TRY(datamunge_causal_DAG_create(nodes, directed, n_directed, &graph));
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status status = datamunge_causal_DAG_diagram(graph, positions, n_positions, labels, n_labels, &diagram);
  datamunge_causal_DAG_free(graph);
  if (status == DATAMUNGE_OK && (!out || (n_undirected && !undirected)))
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PC diagram: missing input or output");
  for (size_t i = 0; status == DATAMUNGE_OK && i < n_undirected; ++i) {
    char from[DAG_NODE_ID_SIZE], to[DAG_NODE_ID_SIZE];
    status = datamunge_plot_Diagram_link(diagram, dag_node_id(from, undirected[i].from),
                                       dag_node_id(to, undirected[i].to), datamunge_text_of(NULL), NULL);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(diagram);
    return status;
  }
  *out = diagram;
  return DATAMUNGE_OK;
}
