/** @file christofides.c
 *  @brief Checked Christofides kernel, metric check and distance builders (see christofides.h).
 */
#include <datamunge/algorithms/christofides.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_ChristofidesTrace_free(datamunge_algorithms_ChristofidesTrace* t) {
  if (!t) return;
  datamunge_algorithms_TourResult_free(&t->result);
  datamunge_free(t->tree);
  datamunge_free(t->odd_vertices);
  datamunge_free(t->matching);
  datamunge_free(t->euler_vertices);
  datamunge_free(t->euler_edge_ids);
  datamunge_free(t->kept_positions);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Christofides: out of memory"); }

static datamunge_status validate(const double* const* rows, const size_t* widths, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (widths[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSP: distance matrix must be square");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double value = rows[i][j];
      if (!isfinite(value) || value < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSP: invalid distance");
    }
  return DATAMUNGE_OK;
}

static datamunge_status add(long double a, long double b, long double* out) {
  const long double sum = a + b;
  if (!isfinite(sum)) return datamunge_error(DATAMUNGE_OVERFLOW, "Christofides: accumulated cost overflow");
  *out = sum;
  return DATAMUNGE_OK;
}

static datamunge_status narrow(long double value, double* out) {
  if (!isfinite(value) || value > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "TSP: cost exceeds double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status count(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Christofides: counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

static size_t find(size_t* parent, size_t v) {
  while (parent[v] != v) {
    parent[v] = parent[parent[v]];
    v = parent[v];
  }
  return v;
}

static bool join(size_t* parent, size_t* rank, size_t u, size_t v) {
  u = find(parent, u);
  v = find(parent, v);
  if (u == v) return false;
  if (rank[u] < rank[v]) {
    const size_t t = u;
    u = v;
    v = t;
  }
  parent[v] = u;
  if (rank[u] == rank[v]) ++rank[u];
  return true;
}

/* Strict (weight, u, v) order; keys are distinct, so the sorted order is unique. */
static bool edge_less(const datamunge_algorithms_WeightedEdge* a, const datamunge_algorithms_WeightedEdge* b) {
  if (a->weight < b->weight) return true;
  if (b->weight < a->weight) return false;
  if (a->u < b->u) return true;
  if (b->u < a->u) return false;
  return a->v < b->v;
}

/* Bottom-up stable merge sort of n edges using scratch tmp of the same size. */
static void sort_edges(datamunge_algorithms_WeightedEdge* e, datamunge_algorithms_WeightedEdge* tmp, size_t n) {
  datamunge_algorithms_WeightedEdge* src = e;
  datamunge_algorithms_WeightedEdge* dst = tmp;
  for (size_t width = 1; width < n; width = width > SIZE_MAX / 2 ? n : 2 * width) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo < width ? n : lo + width;
      const size_t hi = n - mid < width ? n : mid + width;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) dst[k++] = edge_less(&src[j], &src[i]) ? src[j++] : src[i++];
      while (i < mid) dst[k++] = src[i++];
      while (j < hi) dst[k++] = src[j++];
      if (2 * width > n - lo) break;
    }
    datamunge_algorithms_WeightedEdge* t = src;
    src = dst;
    dst = t;
  }
  if (src != e) memcpy(e, src, n * sizeof *e);
}

static int ctz(size_t v) {
  int k = 0;
  while (!(v & 1u)) {
    v >>= 1;
    ++k;
  }
  return k;
}

static int popcount(size_t v) {
  int k = 0;
  while (v) {
    v &= v - 1;
    ++k;
  }
  return k;
}

#define NO_EDGE SIZE_MAX

static datamunge_status run(const double* const* d, const size_t* widths, size_t n, size_t start,
                            datamunge_algorithms_ChristofidesOptions options, bool record,
                            datamunge_algorithms_ChristofidesTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(d, widths, n));
  if (options.max_odd_vertices > 22)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Christofides: odd cap must be at most 22");
  if (!n) return DATAMUNGE_OK;
  if (start >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Christofides: start outside matrix");
  if (n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Christofides: input count overflow");
  out->work.input_entries = n * n;
  size_t a = n, b = n - 1;
  if (a % 2 == 0)
    a /= 2;
  else
    b /= 2;
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Christofides: edge count overflow");
  const size_t m = a * b;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_WeightedEdge *edges = NULL, *scratch = NULL, *tree = NULL, *matching = NULL, *multi = NULL;
  size_t *parent = NULL, *rank = NULL, *degrees = NULL, *odd = NULL, *adj_v = NULL, *adj_id = NULL, *off = NULL,
         *len = NULL, *stack_v = NULL, *stack_e = NULL, *circuit = NULL, *edge_ids = NULL, *kept = NULL, *tour = NULL;
  long double* dp = NULL;
  unsigned char *choice = NULL, *used = NULL, *seen = NULL;
  size_t tree_count = 0, odd_count = 0, matching_count = 0, circuit_size = 0, edge_id_count = 0, kept_count = 0,
         tour_size = 0;
  edges = datamunge_calloc(m ? m : 1, sizeof *edges);
  scratch = datamunge_calloc(m ? m : 1, sizeof *scratch);
  parent = datamunge_calloc(n, sizeof *parent);
  rank = datamunge_calloc(n, sizeof *rank);
  degrees = datamunge_calloc(n, sizeof *degrees);
  tree = datamunge_calloc(n, sizeof *tree);
  odd = datamunge_calloc(n, sizeof *odd);
  if (!edges || !scratch || !parent || !rank || !degrees || !tree || !odd) goto oom;
  {
    size_t k = 0;
    for (size_t u = 0; u < n; ++u)
      for (size_t v = u + 1; v < n; ++v) {
        edges[k].u = u;
        edges[k].v = v;
        edges[k].weight = d[u][v];
        ++k;
      }
  }
  out->work.complete_edges = m;
  sort_edges(edges, scratch, m);
  datamunge_free(scratch);
  scratch = NULL;
  for (size_t v = 0; v < n; ++v) parent[v] = v;
  for (size_t k = 0; k < m; ++k) {
    if (tree_count == n - 1) break;
    if ((st = count(&out->work.kruskal_candidates)) != DATAMUNGE_OK) goto done;
    const datamunge_algorithms_WeightedEdge edge = edges[k];
    if (join(parent, rank, edge.u, edge.v)) {
      tree[tree_count++] = edge;
      ++degrees[edge.u];
      ++degrees[edge.v];
      if ((st = add(out->tree_cost, edge.weight, &out->tree_cost)) != DATAMUNGE_OK) goto done;
    }
  }
  for (size_t v = 0; v < n; ++v)
    if (degrees[v] % 2) odd[odd_count++] = v;
  if (odd_count > options.max_odd_vertices) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Christofides: odd vertices exceed exact matching cap");
    goto done;
  }
  {
    const size_t entries = (size_t)1 << odd_count, full = entries - 1;
    if (options.max_matching_states && entries > options.max_matching_states) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Christofides: matching table cap exceeded");
      goto done;
    }
    out->work.matching_table_entries = entries;
    dp = datamunge_alloc(entries * sizeof *dp);
    choice = datamunge_calloc(entries, 1);
    matching = datamunge_calloc(odd_count / 2 + 1, sizeof *matching);
    if (!dp || !choice || !matching) goto oom;
    for (size_t s = 0; s < entries; ++s) dp[s] = INFINITY;
    dp[0] = 0;
    for (size_t mask = 1; mask <= full; ++mask) {
      if (popcount(mask) % 2) continue;
      if ((st = count(&out->work.matching_masks)) != DATAMUNGE_OK) goto done;
      const int i = ctz(mask);
      for (size_t j = (size_t)i + 1; j < odd_count; ++j)
        if (mask & ((size_t)1 << j)) {
          if ((st = count(&out->work.matching_candidates)) != DATAMUNGE_OK) goto done;
          const size_t rest = mask ^ ((size_t)1 << i) ^ ((size_t)1 << j);
          long double candidate = 0;
          if ((st = add(dp[rest], d[odd[i]][odd[j]], &candidate)) != DATAMUNGE_OK) goto done;
          if (candidate < dp[mask]) {
            dp[mask] = candidate;
            choice[mask] = (unsigned char)j;
          }
        }
    }
    for (size_t mask = full; mask;) {
      const int i = ctz(mask);
      const size_t j = choice[mask];
      matching[matching_count].u = odd[i];
      matching[matching_count].v = odd[j];
      matching[matching_count].weight = d[odd[i]][odd[j]];
      ++matching_count;
      if ((st = add(out->matching_cost, d[odd[i]][odd[j]], &out->matching_cost)) != DATAMUNGE_OK) goto done;
      mask ^= ((size_t)1 << i) | ((size_t)1 << j);
    }
  }
  datamunge_free(dp);
  dp = NULL;
  datamunge_free(choice);
  choice = NULL;
  {
    const size_t me = tree_count + matching_count;
    multi = datamunge_calloc(me ? me : 1, sizeof *multi);
    off = datamunge_calloc(n + 1, sizeof *off);
    len = datamunge_calloc(n, sizeof *len);
    adj_v = datamunge_calloc(2 * me + 1, sizeof *adj_v);
    adj_id = datamunge_calloc(2 * me + 1, sizeof *adj_id);
    used = datamunge_calloc(me + 1, 1);
    stack_v = datamunge_calloc(me + 1, sizeof *stack_v);
    stack_e = datamunge_calloc(me + 1, sizeof *stack_e);
    circuit = datamunge_calloc(me + 1, sizeof *circuit);
    edge_ids = datamunge_calloc(me + 1, sizeof *edge_ids);
    kept = datamunge_calloc(me + 1, sizeof *kept);
    seen = datamunge_calloc(n, 1);
    tour = datamunge_calloc(n + 1, sizeof *tour);
    if (!multi || !off || !len || !adj_v || !adj_id || !used || !stack_v || !stack_e || !circuit || !edge_ids ||
        !kept || !seen || !tour)
      goto oom;
    if (tree_count) memcpy(multi, tree, tree_count * sizeof *multi);
    if (matching_count) memcpy(multi + tree_count, matching, matching_count * sizeof *multi);
    for (size_t id = 0; id < me; ++id) {
      ++off[multi[id].u + 1];
      ++off[multi[id].v + 1];
    }
    for (size_t v = 0; v < n; ++v) off[v + 1] += off[v];
    for (size_t id = 0; id < me; ++id) {
      const size_t u = multi[id].u, v = multi[id].v;
      adj_v[off[u] + len[u]] = v;
      adj_id[off[u] + len[u]++] = id;
      adj_v[off[v] + len[v]] = u;
      adj_id[off[v] + len[v]++] = id;
    }
    size_t top = 0;
    stack_v[top] = start;
    stack_e[top++] = NO_EDGE;
    while (top) {
      const size_t u = stack_v[top - 1];
      while (len[u] && used[adj_id[off[u] + len[u] - 1]]) --len[u];
      if (!len[u]) {
        circuit[circuit_size++] = u;
        if (record && stack_e[top - 1] != NO_EDGE) edge_ids[edge_id_count++] = stack_e[top - 1];
        --top;
      } else {
        const size_t v = adj_v[off[u] + len[u] - 1], id = adj_id[off[u] + len[u] - 1];
        --len[u];
        used[id] = 1;
        if ((st = count(&out->work.euler_edge_visits)) != DATAMUNGE_OK) goto done;
        stack_v[top] = v;
        stack_e[top++] = id;
      }
    }
    for (size_t i = 0, j = circuit_size; i + 1 < j; ++i, --j) {
      const size_t t = circuit[i];
      circuit[i] = circuit[j - 1];
      circuit[j - 1] = t;
    }
    for (size_t i = 0, j = edge_id_count; i + 1 < j; ++i, --j) {
      const size_t t = edge_ids[i];
      edge_ids[i] = edge_ids[j - 1];
      edge_ids[j - 1] = t;
    }
    long double cost = 0;
    for (size_t position = 0; position < circuit_size; ++position) {
      if ((st = count(&out->work.shortcut_vertices)) != DATAMUNGE_OK) goto done;
      const size_t v = circuit[position];
      if (position && (st = add(out->euler_cost, d[circuit[position - 1]][v], &out->euler_cost)) != DATAMUNGE_OK)
        goto done;
      if (!seen[v]) {
        seen[v] = 1;
        if (record) kept[kept_count++] = position;
        if (tour_size && (st = add(cost, d[tour[tour_size - 1]][v], &cost)) != DATAMUNGE_OK) goto done;
        tour[tour_size++] = v;
      }
    }
    if ((st = add(cost, d[tour[tour_size - 1]][start], &cost)) != DATAMUNGE_OK) goto done;
    tour[tour_size++] = start;
    if ((st = narrow(cost, &out->result.cost)) != DATAMUNGE_OK) goto done;
  }
  out->result.tour = tour;
  out->result.tour_size = tour_size;
  tour = NULL;
  if (record) {
    out->tree = tree;
    out->tree_count = tree_count;
    tree = NULL;
    out->odd_vertices = odd;
    out->odd_count = odd_count;
    odd = NULL;
    out->matching = matching;
    out->matching_count = matching_count;
    matching = NULL;
    out->euler_vertices = circuit;
    out->euler_vertex_count = circuit_size;
    circuit = NULL;
    out->euler_edge_ids = edge_ids;
    out->euler_edge_id_count = edge_id_count;
    edge_ids = NULL;
    out->kept_positions = kept;
    out->kept_position_count = kept_count;
    kept = NULL;
  }
  goto done;
oom:
  st = no_memory();
done:
  datamunge_free(edges);
  datamunge_free(scratch);
  datamunge_free(tree);
  datamunge_free(matching);
  datamunge_free(multi);
  datamunge_free(parent);
  datamunge_free(rank);
  datamunge_free(degrees);
  datamunge_free(odd);
  datamunge_free(adj_v);
  datamunge_free(adj_id);
  datamunge_free(off);
  datamunge_free(len);
  datamunge_free(stack_v);
  datamunge_free(stack_e);
  datamunge_free(circuit);
  datamunge_free(edge_ids);
  datamunge_free(kept);
  datamunge_free(tour);
  datamunge_free(dp);
  datamunge_free(choice);
  datamunge_free(used);
  datamunge_free(seen);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ChristofidesTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_is_tsp_metric(const double* const* d, const size_t* widths, size_t n,
                                                    double tolerance, bool* out) {
  DATAMUNGE_TRY(validate(d, widths, n));
  if (!isfinite(tolerance) || tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSP: invalid metric tolerance");
  *out = false;
  for (size_t i = 0; i < n; ++i) {
    if (d[i][i] > tolerance) return DATAMUNGE_OK;
    for (size_t j = 0; j < n; ++j) {
      if (fabsl((long double)d[i][j] - d[j][i]) > tolerance) return DATAMUNGE_OK;
      for (size_t k = 0; k < n; ++k)
        if ((long double)d[i][j] - d[i][k] - d[k][j] > tolerance) return DATAMUNGE_OK;
    }
  }
  *out = true;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_euclidean_tsp_distances(const double* points, size_t n, double* out) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[2 * i]) || !isfinite(points[2 * i + 1]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSP: nonfinite coordinate");
  for (size_t i = 0; i < n * n; ++i) out[i] = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const long double dx = (long double)points[2 * i] - points[2 * j];
      const long double dy = (long double)points[2 * i + 1] - points[2 * j + 1];
      double value = 0;
      DATAMUNGE_TRY(narrow(hypotl(dx, dy), &value));
      out[i * n + j] = out[j * n + i] = value;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hub_tsp_distances(size_t leaves, double spoke, double rim, double** out,
                                                        size_t* out_n) {
  *out = NULL;
  *out_n = 0;
  if (!isfinite(spoke) || spoke < 0 || !isfinite(rim) || rim < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSP: invalid hub/leaf cost");
  if (leaves == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "TSP: hub vertex count overflow");
  const size_t n = leaves + 1;
  if (n > SIZE_MAX / n || n * n > SIZE_MAX / sizeof(double)) return no_memory();
  double* m = datamunge_alloc(n * n * sizeof *m);
  if (!m) return no_memory();
  for (size_t i = 0; i < n * n; ++i) m[i] = rim;
  for (size_t v = 0; v < n; ++v) {
    m[v * n + v] = 0;
    if (v) m[v] = m[v * n] = spoke;
  }
  *out = m;
  *out_n = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_christofides_tsp(const double* const* rows, const size_t* widths, size_t n,
                                                       size_t start, datamunge_algorithms_ChristofidesOptions options,
                                                       datamunge_algorithms_TourResult* out) {
  datamunge_algorithms_ChristofidesTrace t;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(rows, widths, n, start, options, false, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_christofides_trace(const double* const* rows, const size_t* widths, size_t n,
                                                         size_t start, datamunge_algorithms_ChristofidesOptions options,
                                                         datamunge_algorithms_ChristofidesTrace* out) {
  return run(rows, widths, n, start, options, true, out);
}
