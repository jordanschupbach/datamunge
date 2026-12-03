/** @file dinic.c
 *  @brief Iterative current-arc Dinic, checked residual pairs, flow/cut certificates and
 *         generated path networks.
 */
#include <datamunge/algorithms/dinic.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Largest element count of a C++ vector of @p size byte elements (libstdc++ max_size). */
#define DINIC_MAX_ELEMENTS(size) ((size_t)PTRDIFF_MAX / (size))
/** @brief sizeof the C++ residual Arc {size_t, size_t, double} and of CapacityEdge. */
#define DINIC_TRIPLE_SIZE (2 * sizeof(size_t) + sizeof(double))

typedef datamunge_algorithms_FlowEdge Edge;

/** @brief One oriented residual arc; its opposite is index XOR one. */
typedef struct Arc {
  size_t from;     /**< Residual tail. */
  size_t to;       /**< Residual head. */
  double residual; /**< Remaining capacity. */
} Arc;

void datamunge_algorithms_FlowNetwork_free(datamunge_algorithms_FlowNetwork* g) {
  if (!g) return;
  datamunge_free(g->edges);
  memset(g, 0, sizeof *g);
}

void datamunge_algorithms_DinicTrace_free(datamunge_algorithms_DinicTrace* t) {
  if (!t) return;
  datamunge_algorithms_FlowNetwork_free(&t->network);
  datamunge_algorithms_MaxFlowResult_free(&t->result);
  datamunge_free(t->phases);
  datamunge_free(t->levels);
  datamunge_free(t->augmentations);
  datamunge_free(t->path_arcs);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_FlowCertificate_free(datamunge_algorithms_FlowCertificate* c) {
  if (!c) return;
  datamunge_free(c->crossing_edges);
  memset(c, 0, sizeof *c);
}

/** @brief Records an allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Dinic: out of memory"); }

/** @brief Checks terminals and edges.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status validate(size_t n, const Edge* edges, size_t m, size_t source, size_t sink) {
  if (source >= n || sink >= n || source == sink)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dinic: distinct valid terminals required");
  for (size_t i = 0; i < m; ++i)
    if (edges[i].from >= n || edges[i].to >= n || !isfinite(edges[i].capacity) || edges[i].capacity < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Dinic: invalid finite capacity edge");
  return DATAMUNGE_OK;
}

/** @brief Checked size addition.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dinic: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked size multiplication.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dinic: count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Increments a counter by one (checked).  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status bump(size_t* count) { return add(*count, 1, count); }

/** @brief Reserves history entries before a search or push (only when capturing).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status budget(bool capture, size_t* used, size_t increment, size_t cap) {
  if (!capture) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(add(*used, increment, &next));
  if (cap && next > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dinic: actual history entry cap exceeded");
  *used = next;
  return DATAMUNGE_OK;
}

/** @brief Checked positive addition progress.
 *  @return DATAMUNGE_OK, DATAMUNGE_OVERFLOW or DATAMUNGE_RUNTIME_ERROR. */
static datamunge_status increase(double before, double amount, double* out) {
  const double after = before + amount;
  if (!isfinite(after)) return datamunge_error(DATAMUNGE_OVERFLOW, "Dinic: flow/residual sum overflow");
  if (after <= before) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Dinic: lost positive addition progress");
  *out = after;
  return DATAMUNGE_OK;
}

/** @brief Grows an array to hold @p need elements (doubling).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status reserve(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 4;
  while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
  if (cap > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, cap * elem);
  if (!p) return no_memory();
  *data = p;
  *capacity = cap;
  return DATAMUNGE_OK;
}

/** @brief Trace capacities while growing. */
typedef struct Growth {
  size_t phases;        /**< Capacity of phases. */
  size_t levels;        /**< Capacity of levels (entries). */
  size_t augmentations; /**< Capacity of augmentations. */
  size_t path_arcs;     /**< Capacity of path_arcs. */
} Growth;

/** @brief BFS phases and DFS pushes.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status run(size_t n, const Edge* edges, size_t m, size_t source, size_t sink,
                            datamunge_algorithms_DinicTrace* trace, size_t cap,
                            datamunge_algorithms_MaxFlowResult* result) {
  if (m > DINIC_MAX_ELEMENTS(DINIC_TRIPLE_SIZE) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Dinic: residual pool capacity");
  if (n > DINIC_MAX_ELEMENTS(3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const bool capture = trace != NULL;
  datamunge_status s = DATAMUNGE_OK;
  Growth growth = {0, 0, 0, 0};
  Arc* arcs = (Arc*)datamunge_calloc(2 * m, sizeof(Arc));
  size_t* start = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* adjacency = (size_t*)datamunge_calloc(2 * m, sizeof(size_t));
  size_t* level = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* current = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* queue = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* vertices = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* path = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  double* bottleneck = (double*)datamunge_calloc(n + 1, sizeof(double));
  double* edge_flow = (double*)datamunge_calloc(m, sizeof(double));
  if (!arcs || !start || !adjacency || !level || !current || !queue || !vertices || !path || !bottleneck ||
      !edge_flow) {
    s = no_memory();
    goto done;
  }
  for (size_t i = 0; i < m; ++i) {
    arcs[2 * i].from = edges[i].from;
    arcs[2 * i].to = edges[i].to;
    arcs[2 * i].residual = edges[i].capacity;
    arcs[2 * i + 1].from = edges[i].to;
    arcs[2 * i + 1].to = edges[i].from;
    arcs[2 * i + 1].residual = 0;
    ++start[edges[i].from + 1];
    ++start[edges[i].to + 1];
  }
  for (size_t u = 0; u < n; ++u) start[u + 1] += start[u];
  for (size_t u = 0; u < n; ++u) current[u] = start[u];
  for (size_t i = 0; i < m; ++i) {
    adjacency[current[edges[i].from]++] = 2 * i;
    adjacency[current[edges[i].to]++] = 2 * i + 1;
  }
  datamunge_algorithms_DinicWork work;
  memset(&work, 0, sizeof work);
  double flow = 0;
  size_t entries = 0, queue_size = 0;
  for (;;) {
    size_t inc = 0;
    if (capture && (s = add(n, 1, &inc)) != DATAMUNGE_OK) goto done;
    if ((s = budget(capture, &entries, inc, cap)) != DATAMUNGE_OK) goto done;
    const size_t bfs_before = work.bfs_arc_inspections, dfs_before = work.dfs_arc_inspections,
                 advance_before = work.current_arc_advances;
    if ((s = bump(&work.bfs_calls)) != DATAMUNGE_OK) goto done;
    for (size_t u = 0; u < n; ++u) level[u] = n;
    level[source] = 0;
    queue_size = 0;
    queue[queue_size++] = source;
    for (size_t h = 0; h < queue_size; ++h) {
      const size_t u = queue[h];
      for (size_t k = start[u]; k < start[u + 1]; ++k) {
        if ((s = bump(&work.bfs_arc_inspections)) != DATAMUNGE_OK) goto done;
        const Arc* a = &arcs[adjacency[k]];
        if (a->residual > 0 && level[a->to] == n) {
          level[a->to] = level[u] + 1;
          queue[queue_size++] = a->to;
        }
      }
    }
    const size_t phase = capture ? trace->phase_count : 0;
    if (capture) {
      if ((s = reserve((void**)&trace->phases, &growth.phases, trace->phase_count + 1,
                       sizeof(datamunge_algorithms_DinicPhase))) != DATAMUNGE_OK)
        goto done;
      if ((s = reserve((void**)&trace->levels, &growth.levels, (trace->phase_count + 1) * n, sizeof(size_t))) !=
          DATAMUNGE_OK)
        goto done;
      if (n) memcpy(trace->levels + trace->phase_count * n, level, n * sizeof(size_t));
      datamunge_algorithms_DinicPhase* p = &trace->phases[trace->phase_count++];
      p->sink_level = level[sink];
      p->augmentation_begin = trace->augmentation_count;
      p->augmentation_count = 0;
      p->flow_before = flow;
      p->flow_after = flow;
      p->bfs_arc_inspections = work.bfs_arc_inspections - bfs_before;
      p->dfs_arc_inspections = 0;
      p->current_arc_advances = 0;
    }
    if (level[sink] == n) break;
    if ((s = bump(&work.blocking_phases)) != DATAMUNGE_OK) goto done;
    for (size_t u = 0; u < n; ++u) current[u] = 0;
    for (;;) {
      size_t nv = 0, np = 0;
      vertices[nv] = source;
      bottleneck[nv] = INFINITY;
      ++nv;
      while (nv > 0 && vertices[nv - 1] != sink) {
        const size_t u = vertices[nv - 1];
        bool descend = false;
        while (current[u] < start[u + 1] - start[u]) {
          const size_t ai = adjacency[start[u] + current[u]];
          const Arc* a = &arcs[ai];
          if ((s = bump(&work.dfs_arc_inspections)) != DATAMUNGE_OK) goto done;
          if (a->residual > 0 && level[a->to] == level[u] + 1) {
            path[np++] = ai;
            vertices[nv] = a->to;
            bottleneck[nv] = a->residual < bottleneck[nv - 1] ? a->residual : bottleneck[nv - 1];
            ++nv;
            descend = true;
            break;
          }
          ++current[u];
          if ((s = bump(&work.current_arc_advances)) != DATAMUNGE_OK) goto done;
        }
        if (!descend) {
          --nv;
          if (np > 0) {
            --np;
            ++current[vertices[nv - 1]];
            if ((s = bump(&work.current_arc_advances)) != DATAMUNGE_OK) goto done;
          }
        }
      }
      if (nv == 0) break;
      if (capture && (s = add(np, 1, &inc)) != DATAMUNGE_OK) goto done;
      if ((s = budget(capture, &entries, capture ? inc : 0, cap)) != DATAMUNGE_OK) goto done;
      const double amount = bottleneck[nv - 1];
      double next_flow = 0;
      if ((s = increase(flow, amount, &next_flow)) != DATAMUNGE_OK) goto done;
      /* Validate the complete path update before mutating any residual pair. */
      for (size_t k = 0; k < np; ++k) {
        const Arc* a = &arcs[path[k]];
        const double next = a->residual - amount;
        if (!isfinite(next) || next < 0) {
          s = datamunge_error(DATAMUNGE_OVERFLOW, "Dinic: invalid residual subtraction");
          goto done;
        }
        if (next >= a->residual) {
          s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Dinic: lost positive subtraction progress");
          goto done;
        }
        double unused = 0;
        if ((s = increase(arcs[path[k] ^ 1].residual, amount, &unused)) != DATAMUNGE_OK) goto done;
      }
      if (capture) {
        if ((s = reserve((void**)&trace->augmentations, &growth.augmentations, trace->augmentation_count + 1,
                         sizeof(datamunge_algorithms_DinicAugmentation))) != DATAMUNGE_OK)
          goto done;
        if ((s = reserve((void**)&trace->path_arcs, &growth.path_arcs, trace->path_arc_count + np,
                         sizeof(datamunge_algorithms_DinicPathArc))) != DATAMUNGE_OK)
          goto done;
      }
      const size_t path_begin = capture ? trace->path_arc_count : 0;
      for (size_t k = 0; k < np; ++k) {
        const size_t ai = path[k];
        Arc* a = &arcs[ai];
        Arc* paired = &arcs[ai ^ 1];
        if (capture) {
          datamunge_algorithms_DinicPathArc* r = &trace->path_arcs[trace->path_arc_count++];
          r->input_edge = ai / 2;
          r->from = a->from;
          r->to = a->to;
          r->reverse = (ai % 2) != 0;
          r->residual_before = a->residual;
          r->residual_after = a->residual - amount;
          r->paired_before = paired->residual;
          r->paired_after = paired->residual + amount;
        }
        a->residual -= amount;
        paired->residual += amount;
      }
      if (capture) {
        datamunge_algorithms_DinicAugmentation* ev = &trace->augmentations[trace->augmentation_count++];
        ev->phase = phase;
        ev->amount = amount;
        ev->flow_before = flow;
        ev->flow_after = next_flow;
        ev->path_begin = path_begin;
        ev->path_count = np;
      }
      flow = next_flow;
      if ((s = bump(&work.augmentations)) != DATAMUNGE_OK) goto done;
      if ((s = add(work.path_arc_updates, np, &work.path_arc_updates)) != DATAMUNGE_OK) goto done;
      work.max_path_edges = work.max_path_edges < np ? np : work.max_path_edges;
      if (capture) {
        datamunge_algorithms_DinicPhase* p = &trace->phases[trace->phase_count - 1];
        ++p->augmentation_count;
        p->flow_after = flow;
      }
    }
    if (capture) {
      datamunge_algorithms_DinicPhase* p = &trace->phases[trace->phase_count - 1];
      p->dfs_arc_inspections = work.dfs_arc_inspections - dfs_before;
      p->current_arc_advances = work.current_arc_advances - advance_before;
    }
  }
  for (size_t i = 0; i < m; ++i) edge_flow[i] = arcs[2 * i + 1].residual;
  result->max_flow = flow;
  result->edge_flow = edge_flow;
  result->edge_count = m;
  result->min_cut_source_side = queue;
  result->min_cut_size = queue_size;
  edge_flow = NULL;
  queue = NULL;
  if (capture) trace->work = work;
done:
  datamunge_free(arcs);
  datamunge_free(start);
  datamunge_free(adjacency);
  datamunge_free(level);
  datamunge_free(current);
  datamunge_free(queue);
  datamunge_free(vertices);
  datamunge_free(path);
  datamunge_free(bottleneck);
  datamunge_free(edge_flow);
  return s;
}

datamunge_status datamunge_algorithms_dinic_max_flow(size_t vertex_count, const datamunge_algorithms_FlowEdge* edges,
                                                    size_t edge_count, size_t source, size_t sink,
                                                    datamunge_algorithms_MaxFlowResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(vertex_count, edges, edge_count, source, sink));
  return run(vertex_count, edges, edge_count, source, sink, NULL, 0, out);
}

datamunge_status datamunge_algorithms_dinic_max_flow_trace(size_t vertex_count,
                                                          const datamunge_algorithms_FlowEdge* edges,
                                                          size_t edge_count, size_t source, size_t sink,
                                                          size_t max_trace_entries,
                                                          datamunge_algorithms_DinicTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(vertex_count, edges, edge_count, source, sink));
  datamunge_algorithms_DinicTrace t;
  memset(&t, 0, sizeof t);
  t.network.edges = (Edge*)datamunge_calloc(edge_count, sizeof(Edge));
  if (!t.network.edges) return no_memory();
  if (edge_count) memcpy(t.network.edges, edges, edge_count * sizeof(Edge));
  t.network.vertex_count = vertex_count;
  t.network.edge_count = edge_count;
  t.network.source = source;
  t.network.sink = sink;
  const datamunge_status s = run(vertex_count, edges, edge_count, source, sink, &t, max_trace_entries, &t.result);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_DinicTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

/** @brief Narrows a wide diagnostic to a finite double.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW. */
static datamunge_status narrow(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "flow certificate: summary overflow");
  *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_max_flow_certificate(size_t vertex_count,
                                                          const datamunge_algorithms_FlowEdge* edges,
                                                          size_t edge_count, size_t source, size_t sink,
                                                          double max_flow, const double* edge_flow,
                                                          size_t edge_flow_count, const size_t* cut, size_t cut_count,
                                                          double tolerance, datamunge_algorithms_FlowCertificate* out) {
  memset(out, 0, sizeof *out);
  const size_t n = vertex_count;
  DATAMUNGE_TRY(validate(n, edges, edge_count, source, sink));
  if (!isfinite(tolerance) || tolerance < 0 || !isfinite(max_flow) || edge_flow_count != edge_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow certificate: invalid controls/result");
  bool* side = (bool*)datamunge_calloc(n, sizeof(bool));
  long double* net = (long double*)datamunge_calloc(n, sizeof(long double));
  datamunge_algorithms_FlowCertificate c;
  memset(&c, 0, sizeof c);
  datamunge_status s = DATAMUNGE_OK;
  if (!side || !net) {
    s = no_memory();
    goto fail;
  }
  for (size_t i = 0; i < cut_count; ++i) {
    const size_t v = cut[i];
    if (v >= n || side[v]) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow certificate: invalid/duplicate cut vertex");
      goto fail;
    }
    side[v] = true;
  }
  c.crossing_edges = (size_t*)datamunge_calloc(edge_count, sizeof(size_t));
  if (!c.crossing_edges) {
    s = no_memory();
    goto fail;
  }
  long double capacity_error = 0, cut_capacity = 0, conservation = 0;
  for (size_t e = 0; e < edge_count; ++e) {
    const size_t u = edges[e].from, v = edges[e].to;
    const double capacity = edges[e].capacity;
    const long double f = edge_flow[e];
    if (!isfinite(f)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow certificate: nonfinite edge flow");
      goto fail;
    }
    /* std::max({capacity_error, -f, f - capacity}): the first largest. */
    long double worst = capacity_error;
    if (worst < -f) worst = -f;
    if (worst < f - capacity) worst = f - capacity;
    capacity_error = worst;
    if (u != v) {
      net[u] += f;
      net[v] -= f;
    }
    if (side[u] && !side[v]) {
      cut_capacity += capacity;
      c.crossing_edges[c.crossing_count++] = e;
    }
  }
  for (size_t v = 0; v < n; ++v)
    if (v != source && v != sink) {
      const long double a = fabsl(net[v]);
      conservation = conservation < a ? a : conservation;
    }
  if ((s = narrow(cut_capacity, &c.cut_capacity)) != DATAMUNGE_OK) goto fail;
  if ((s = narrow(capacity_error, &c.max_capacity_violation)) != DATAMUNGE_OK) goto fail;
  if ((s = narrow(conservation, &c.max_conservation_error)) != DATAMUNGE_OK) goto fail;
  if ((s = narrow(net[source], &c.source_net_flow)) != DATAMUNGE_OK) goto fail;
  if ((s = narrow(-net[sink], &c.sink_net_flow)) != DATAMUNGE_OK) goto fail;
  {
    const long double b1 = fabsl(net[source] - max_flow), b2 = fabsl(-net[sink] - max_flow);
    if ((s = narrow(b1 < b2 ? b2 : b1, &c.value_balance_error)) != DATAMUNGE_OK) goto fail;
  }
  if ((s = narrow(cut_capacity - max_flow, &c.duality_gap)) != DATAMUNGE_OK) goto fail;
  c.cut_separates = side[source] && !side[sink];
  c.feasible = c.max_capacity_violation <= tolerance && c.max_conservation_error <= tolerance &&
               c.value_balance_error <= tolerance && max_flow >= -tolerance;
  c.optimal_within_tolerance = c.feasible && c.cut_separates && fabs(c.duality_gap) <= tolerance;
  datamunge_free(side);
  datamunge_free(net);
  *out = c;
  return DATAMUNGE_OK;
fail:
  datamunge_free(side);
  datamunge_free(net);
  datamunge_algorithms_FlowCertificate_free(&c);
  return s;
}

/** @brief Checks generated counts and capacity.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status generated_counts(size_t n, size_t m, double capacity, size_t cap) {
  if (!isfinite(capacity) || capacity < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow paths: finite nonnegative capacity required");
  if ((cap && m > cap) || m > DINIC_MAX_ELEMENTS(DINIC_TRIPLE_SIZE) || n > DINIC_MAX_ELEMENTS(sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flow paths: complete network count limit");
  return DATAMUNGE_OK;
}

/** @brief Emits the paths.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status generate(size_t paths, size_t length, double capacity, bool staircase, size_t n, size_t m,
                                 datamunge_algorithms_FlowNetwork* out) {
  Edge* edges = (Edge*)datamunge_calloc(m, sizeof(Edge));
  if (!edges) return no_memory();
  size_t next = 2, k = 0;
  for (size_t p = 0; p < paths; ++p) {
    const size_t len = staircase ? p + 1 : length;
    size_t from = 0;
    for (size_t e = 0; e < len; ++e) {
      const size_t to = e + 1 == len ? 1 : next++;
      edges[k].from = from;
      edges[k].to = to;
      edges[k].capacity = capacity;
      ++k;
      from = to;
    }
  }
  out->vertex_count = n;
  out->edges = edges;
  out->edge_count = k;
  out->source = 0;
  out->sink = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dinic_disjoint_paths(size_t paths, size_t length, double capacity,
                                                          size_t max_edges, datamunge_algorithms_FlowNetwork* out) {
  memset(out, 0, sizeof *out);
  if (!length || !isfinite(capacity) || capacity < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow paths: invalid length/capacity");
  size_t m = 0, inner = 0, n = 0;
  DATAMUNGE_TRY(multiply(paths, length, &m));
  DATAMUNGE_TRY(multiply(paths, length - 1, &inner));
  DATAMUNGE_TRY(add(2, inner, &n));
  DATAMUNGE_TRY(generated_counts(n, m, capacity, max_edges));
  return generate(paths, length, capacity, false, n, m, out);
}

datamunge_status datamunge_algorithms_dinic_staircase_paths(size_t paths, size_t max_edges,
                                                           datamunge_algorithms_FlowNetwork* out) {
  memset(out, 0, sizeof *out);
  size_t a = paths, b = 0, m = 0, n = 0;
  DATAMUNGE_TRY(add(paths, 1, &b));
  if (a % 2 == 0)
    a /= 2;
  else
    b /= 2;
  DATAMUNGE_TRY(multiply(a, b, &m));
  DATAMUNGE_TRY(add(2, m - paths, &n));
  DATAMUNGE_TRY(generated_counts(n, m, 1, max_edges));
  return generate(paths, 0, 1, true, n, m, out);
}
