/** @file dag_longest_path.c
 *  @brief Checked FIFO Kahn ordering and longest-path relaxations, trace capture, witness
 *         recovery and forward band generation.
 */
#include <datamunge/algorithms/dag_longest_path.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Largest element count of a C++ vector of @p size byte elements (libstdc++ max_size). */
#define DAG_MAX_ELEMENTS(size) ((size_t)PTRDIFF_MAX / (size))

void datamunge_algorithms_LongestPathResult_free(datamunge_algorithms_LongestPathResult* r) {
  if (!r) return;
  datamunge_free(r->distance);
  datamunge_free(r->predecessor);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_DagLongestPathTrace_free(datamunge_algorithms_DagLongestPathTrace* t) {
  if (!t) return;
  datamunge_free(t->edges);
  datamunge_algorithms_LongestPathResult_free(&t->result);
  datamunge_free(t->predecessor_edge);
  datamunge_free(t->topological_order);
  datamunge_free(t->relaxations);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_DagPath_free(datamunge_algorithms_DagPath* p) {
  if (!p) return;
  datamunge_free(p->vertices);
  datamunge_free(p->edge_indices);
  memset(p, 0, sizeof *p);
}

/** @brief Records an allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "DAG longest paths: out of memory"); }

/** @brief Checks all edges, then the source.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status validate(size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t m, size_t source) {
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG longest paths: invalid edge");
  if (source >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG longest paths: source out of range");
  return DATAMUNGE_OK;
}

/** @brief Increments a counter without wrapping.
 *  @param count The counter.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW. */
static datamunge_status tick(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "DAG longest paths: work overflow");
  ++*count;
  return DATAMUNGE_OK;
}

/** @brief Kahn ordering then maximum relaxations.
 *  @param n Vertex count (validated).
 *  @param edges Validated edges.
 *  @param m Edge count.
 *  @param source Validated source.
 *  @param r Receives the result.
 *  @param trace Optional trace (fields other than result are filled).
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status run(size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t m, size_t source,
                            datamunge_algorithms_LongestPathResult* r, datamunge_algorithms_DagLongestPathTrace* trace) {
  if (n > DAG_MAX_ELEMENTS(3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  datamunge_status s = DATAMUNGE_OK;
  /* CSR adjacency: outgoing edges of u, in input order. */
  size_t* start = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* adjacency = (size_t*)datamunge_calloc(m, sizeof(size_t));
  size_t* indegree = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* order = (size_t*)datamunge_calloc(n, sizeof(size_t));
  double* distance = (double*)datamunge_calloc(n, sizeof(double));
  size_t* predecessor = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!start || !adjacency || !indegree || !order || !distance || !predecessor) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0; i < m; ++i) {
    ++start[edges[i].u + 1];
    ++indegree[edges[i].v];
  }
  for (size_t u = 0; u < n; ++u) start[u + 1] += start[u];
  {
    size_t* fill = order; /* reused as a cursor before ordering */
    for (size_t u = 0; u < n; ++u) fill[u] = start[u];
    for (size_t i = 0; i < m; ++i) adjacency[fill[edges[i].u]++] = i;
  }
  size_t count = 0;
  for (size_t u = 0; u < n; ++u)
    if (!indegree[u]) order[count++] = u;
  for (size_t head = 0; head < count; ++head) {
    const size_t u = order[head];
    if (trace && (s = tick(&trace->work.topological_pops)) != DATAMUNGE_OK) goto done;
    for (size_t k = start[u]; k < start[u + 1]; ++k) {
      if (trace && (s = tick(&trace->work.topological_edge_visits)) != DATAMUNGE_OK) goto done;
      const size_t v = edges[adjacency[k]].v;
      if (--indegree[v] == 0) order[count++] = v;
    }
  }
  if (count != n) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG longest paths: graph contains a cycle");
    goto done;
  }
  for (size_t u = 0; u < n; ++u) {
    distance[u] = -INFINITY;
    predecessor[u] = n;
  }
  distance[source] = 0;
  if (trace) {
    trace->source = source;
    trace->edges = (datamunge_algorithms_WeightedEdge*)datamunge_calloc(m, sizeof *edges);
    trace->predecessor_edge = (size_t*)datamunge_calloc(n, sizeof(size_t));
    trace->relaxations =
        (datamunge_algorithms_DagRelaxation*)datamunge_calloc(m, sizeof(datamunge_algorithms_DagRelaxation));
    if (!trace->edges || !trace->predecessor_edge || !trace->relaxations) {
      s = no_memory();
      goto done;
    }
    if (m) memcpy(trace->edges, edges, m * sizeof *edges);
    trace->edge_count = m;
    for (size_t u = 0; u < n; ++u) trace->predecessor_edge[u] = m;
  }
  for (size_t h = 0; h < n; ++h) {
    const size_t u = order[h];
    if (!isfinite(distance[u])) continue;
    if (trace && (s = tick(&trace->work.reachable_vertices)) != DATAMUNGE_OK) goto done;
    for (size_t k = start[u]; k < start[u + 1]; ++k) {
      const size_t edge = adjacency[k];
      const size_t v = edges[edge].v;
      const double candidate = distance[u] + edges[edge].weight;
      if (!isfinite(candidate)) {
        s = datamunge_error(DATAMUNGE_OVERFLOW, "DAG longest paths: nonfinite reachable candidate");
        goto done;
      }
      const bool improved = candidate > distance[v];
      if (trace) {
        if ((s = tick(&trace->work.relaxation_attempts)) != DATAMUNGE_OK) goto done;
        datamunge_algorithms_DagRelaxation* x = &trace->relaxations[trace->relaxation_count++];
        x->edge_index = edge;
        x->from_distance = distance[u];
        x->previous_distance = distance[v];
        x->candidate = candidate;
        x->improved = improved;
      }
      if (improved) {
        distance[v] = candidate;
        predecessor[v] = u;
        if (trace) {
          trace->predecessor_edge[v] = edge;
          if ((s = tick(&trace->work.improvements)) != DATAMUNGE_OK) goto done;
        }
      }
    }
  }
  r->distance = distance;
  r->predecessor = predecessor;
  r->n = n;
  distance = NULL;
  predecessor = NULL;
  if (trace) {
    trace->topological_order = order;
    order = NULL;
  }
done:
  datamunge_free(start);
  datamunge_free(adjacency);
  datamunge_free(indegree);
  datamunge_free(order);
  datamunge_free(distance);
  datamunge_free(predecessor);
  return s;
}

datamunge_status datamunge_algorithms_dag_longest_paths(size_t n, const datamunge_algorithms_WeightedEdge* edges,
                                                       size_t m, size_t source,
                                                       datamunge_algorithms_LongestPathResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(n, edges, m, source));
  return run(n, edges, m, source, out, NULL);
}

datamunge_status datamunge_algorithms_dag_longest_paths_trace(size_t n, const datamunge_algorithms_WeightedEdge* edges,
                                                             size_t m, size_t source, size_t max_vertices,
                                                             size_t max_edges,
                                                             datamunge_algorithms_DagLongestPathTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(n, edges, m, source));
  if ((max_vertices && n > max_vertices) || (max_edges && m > max_edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG longest paths: complete input cap exceeded");
  datamunge_algorithms_DagLongestPathTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status s = run(n, edges, m, source, &t.result, &t);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_DagLongestPathTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dag_longest_path_to(size_t source, const datamunge_algorithms_WeightedEdge* edges,
                                                         size_t m, const double* distance, size_t n,
                                                         const size_t* predecessor, size_t predecessor_count,
                                                         const size_t* predecessor_edge,
                                                         size_t predecessor_edge_count, size_t target,
                                                         datamunge_algorithms_DagPath* out) {
  memset(out, 0, sizeof *out);
  out->weight = -INFINITY;
  if (target >= n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "DAG path: target out of range");
  if (source >= n || predecessor_count != n || predecessor_edge_count != n || distance[source] != 0 ||
      predecessor[source] != n || predecessor_edge[source] != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: malformed result/source");
  const double weight = distance[target];
  if (weight == -INFINITY) {
    if (predecessor[target] != n || predecessor_edge[target] != m)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: inconsistent unreachable markers");
    return DATAMUNGE_OK;
  }
  if (!isfinite(weight)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: nonfinite reachable distance");
  size_t* vertices = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* edge_ids = (size_t*)datamunge_calloc(n, sizeof(size_t));
  datamunge_status s = DATAMUNGE_OK;
  if (!vertices || !edge_ids) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "DAG path: out of memory");
    goto fail;
  }
  size_t nv = 0, ne = 0, v = target;
  for (size_t steps = 0;; ++steps) {
    if (steps >= n) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: predecessor cycle");
      goto fail;
    }
    vertices[nv++] = v;
    if (v == source) break;
    const size_t u = predecessor[v], edge = predecessor_edge[v];
    if (u >= n || edge >= m) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: missing predecessor edge");
      goto fail;
    }
    const datamunge_algorithms_WeightedEdge* e = &edges[edge];
    const double w = e->weight;
    if (e->u != u || e->v != v || !isfinite(w) || !isfinite(distance[u])) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: inconsistent predecessor edge");
      goto fail;
    }
    const double candidate = distance[u] + w;
    if (!isfinite(candidate) || candidate != distance[v]) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG path: inconsistent distance recurrence");
      goto fail;
    }
    edge_ids[ne++] = edge;
    v = u;
  }
  for (size_t i = 0, j = nv; i + 1 < j; ++i, --j) {
    const size_t x = vertices[i];
    vertices[i] = vertices[j - 1];
    vertices[j - 1] = x;
  }
  for (size_t i = 0, j = ne; i + 1 < j; ++i, --j) {
    const size_t x = edge_ids[i];
    edge_ids[i] = edge_ids[j - 1];
    edge_ids[j - 1] = x;
  }
  out->found = true;
  out->vertices = vertices;
  out->vertex_count = nv;
  out->edge_indices = edge_ids;
  out->edge_count = ne;
  out->weight = weight;
  return DATAMUNGE_OK;
fail:
  datamunge_free(vertices);
  datamunge_free(edge_ids);
  return s;
}

/** @brief Multiplies edge-count factors without wrapping.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG band: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dag_forward_band_edges(size_t n, size_t width, double weight, size_t max_edges,
                                                            datamunge_algorithms_WeightedEdge** out, size_t* count) {
  *out = NULL;
  *count = 0;
  if (!isfinite(weight)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG band: nonfinite weight");
  const size_t cap = n ? n - 1 : 0;
  width = cap < width ? cap : width;
  size_t rectangle = 0, triangle = 0;
  DATAMUNGE_TRY(product(width, n - width, &rectangle));
  size_t a = width, b = width ? width - 1 : 0;
  if (a % 2 == 0)
    a /= 2;
  else
    b /= 2;
  DATAMUNGE_TRY(product(a, b, &triangle));
  if (triangle > SIZE_MAX - rectangle) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG band: count sum overflow");
  const size_t total = rectangle + triangle;
  if (max_edges && total > max_edges) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG band: complete edge cap exceeded");
  if (!total) return DATAMUNGE_OK;
  if (total > DAG_MAX_ELEMENTS(2 * sizeof(size_t) + sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  datamunge_algorithms_WeightedEdge* edges =
      (datamunge_algorithms_WeightedEdge*)datamunge_calloc(total, sizeof(datamunge_algorithms_WeightedEdge));
  if (!edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "DAG band: out of memory");
  size_t k = 0;
  for (size_t u = 0; u < n - 1; ++u) {
    const size_t limit = n - 1 - u < width ? n - 1 - u : width;
    for (size_t d = 1; d <= limit; ++d) {
      edges[k].u = u;
      edges[k].v = u + d;
      edges[k].weight = weight;
      ++k;
    }
  }
  *out = edges;
  *count = k;
  return DATAMUNGE_OK;
}
