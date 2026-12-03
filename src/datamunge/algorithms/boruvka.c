/** @file boruvka.c
 *  @brief Shared deterministic Boruvka forest kernel with optional phase recording.
 */
#include <datamunge/algorithms/boruvka.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_WeightedEdge bv_edge;
typedef datamunge_algorithms_BoruvkaPhase bv_phase;

#define BV_OOM "boruvka: out of memory"

static void bv_phase_free(bv_phase* p) {
  datamunge_free(p->component_labels);
  datamunge_free(p->choices);
  datamunge_free(p->accepted_edge_indices);
}

void datamunge_algorithms_BoruvkaTrace_free(datamunge_algorithms_BoruvkaTrace* t) {
  if (!t) return;
  datamunge_free(t->forest.edges);
  for (size_t i = 0; i < t->phase_count; ++i) bv_phase_free(&t->phases[i]);
  datamunge_free(t->phases);
  memset(t, 0, sizeof *t);
}

static size_t bv_find(size_t* parent, size_t v) {
  while (parent[v] != v) {
    parent[v] = parent[parent[v]];
    v = parent[v];
  }
  return v;
}

static int bv_join(size_t* parent, size_t* rank, size_t u, size_t v) {
  u = bv_find(parent, u);
  v = bv_find(parent, v);
  if (u == v) return 0;
  if (rank[u] < rank[v]) {
    const size_t t = u;
    u = v;
    v = t;
  }
  parent[v] = u;
  if (rank[u] == rank[v]) ++rank[u];
  return 1;
}

typedef struct bv_work {
  size_t* parent;
  size_t* rank;
  size_t* best;
  size_t* minimum;
  bv_phase phase; /* phase under construction (owned until appended) */
} bv_work;

static datamunge_status bv_run(size_t n, const bv_edge* edges, size_t m, int record, bv_work* w,
                               datamunge_algorithms_BoruvkaTrace* out) {
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "boruvka: invalid edge");
  out->vertex_count = n;
  out->component_count = n;
  const size_t nn = n ? n : 1;
  w->parent = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  w->rank = (size_t*)datamunge_calloc(nn, sizeof(size_t));
  w->best = (size_t*)datamunge_alloc(nn * sizeof(size_t));
  if (!w->parent || !w->rank || !w->best) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
  if (record) {
    w->minimum = (size_t*)datamunge_alloc(nn * sizeof(size_t));
    if (!w->minimum) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
  }
  for (size_t i = 0; i < n; ++i) w->parent[i] = i;
  size_t forest_cap = 0, phase_cap = 0;
  long double total = 0;
  while (out->component_count > 1) {
    bv_phase* phase = &w->phase;
    memset(phase, 0, sizeof *phase);
    size_t choice_cap = 0, accepted_cap = 0;
    if (record) {
      phase->component_labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
      if (!phase->component_labels) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
      for (size_t v = 0; v < n; ++v) w->minimum[v] = n;
      for (size_t v = 0; v < n; ++v) {
        const size_t root = bv_find(w->parent, v);
        if (v < w->minimum[root]) w->minimum[root] = v;
      }
      for (size_t v = 0; v < n; ++v) phase->component_labels[v] = w->minimum[bv_find(w->parent, v)];
      phase->components_before = out->component_count;
      phase->edges_scanned = m;
    }
    for (size_t v = 0; v < n; ++v) w->best[v] = m;
    for (size_t i = 0; i < m; ++i) {
      const double wt = edges[i].weight;
      const size_t a = bv_find(w->parent, edges[i].u), b = bv_find(w->parent, edges[i].v);
      if (a == b) continue;
      if (w->best[a] == m || wt < edges[w->best[a]].weight) w->best[a] = i;
      if (w->best[b] == m || wt < edges[w->best[b]].weight) w->best[b] = i;
    }
    out->edge_scans += m;
    const size_t previous = out->component_count;
    for (size_t root = 0; root < n; ++root)
      if (w->best[root] < m) {
        const size_t i = w->best[root];
        if (record) {
          if (phase->choice_count == choice_cap) {
            const size_t next = choice_cap ? choice_cap * 2 : 8;
            datamunge_algorithms_BoruvkaChoice* p =
                (datamunge_algorithms_BoruvkaChoice*)datamunge_realloc(phase->choices, next * sizeof *p);
            if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
            phase->choices = p;
            choice_cap = next;
          }
          phase->choices[phase->choice_count].component_label = phase->component_labels[root];
          phase->choices[phase->choice_count].edge_index = i;
          ++phase->choice_count;
        }
        if (bv_join(w->parent, w->rank, edges[i].u, edges[i].v)) {
          if (out->forest.edge_count == forest_cap) {
            const size_t next = forest_cap ? forest_cap * 2 : 16;
            bv_edge* p = (bv_edge*)datamunge_realloc(out->forest.edges, next * sizeof *p);
            if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
            out->forest.edges = p;
            forest_cap = next;
          }
          out->forest.edges[out->forest.edge_count++] = edges[i];
          total += (long double)edges[i].weight;
          --out->component_count;
          if (record) {
            if (phase->accepted_count == accepted_cap) {
              const size_t next = accepted_cap ? accepted_cap * 2 : 8;
              size_t* p = (size_t*)datamunge_realloc(phase->accepted_edge_indices, next * sizeof *p);
              if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
              phase->accepted_edge_indices = p;
              accepted_cap = next;
            }
            phase->accepted_edge_indices[phase->accepted_count++] = i;
          }
        }
      }
    if (record) {
      phase->components_after = out->component_count;
      if (out->phase_count == phase_cap) {
        const size_t next = phase_cap ? phase_cap * 2 : 8;
        bv_phase* p = (bv_phase*)datamunge_realloc(out->phases, next * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
        out->phases = p;
        phase_cap = next;
      }
      out->phases[out->phase_count++] = *phase;
      memset(phase, 0, sizeof *phase);
    }
    if (out->component_count == previous) break;
  }
  if (!isfinite(total) || fabsl(total) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "boruvka: total weight exceeds finite double range");
  out->forest.total_weight = (double)total;
  out->forest.is_connected = n <= 1 || out->component_count == 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_boruvka_trace(size_t n, const bv_edge* edges, size_t edge_count, int record,
                                                    datamunge_algorithms_BoruvkaTrace* out) {
  datamunge_algorithms_BoruvkaTrace t;
  memset(&t, 0, sizeof t);
  bv_work w;
  memset(&w, 0, sizeof w);
  const datamunge_status st = bv_run(n, edges, edge_count, record, &w, &t);
  datamunge_free(w.parent);
  datamunge_free(w.rank);
  datamunge_free(w.best);
  datamunge_free(w.minimum);
  bv_phase_free(&w.phase);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BoruvkaTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dyadic_path_edges(size_t n, bv_edge** out) {
  *out = NULL;
  if (n < 2) return DATAMUNGE_OK;
  /* The C++ reserved a vector of n - 1 edge tuples (same size as the C record). */
  if (n - 1 > (size_t)PTRDIFF_MAX / sizeof(bv_edge)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  bv_edge* e = (bv_edge*)datamunge_alloc((n - 1) * sizeof *e);
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, BV_OOM);
  for (size_t i = 1; i < n; ++i) {
    int tz = 0;
    for (size_t x = i; !(x & 1u); x >>= 1) ++tz;
    e[i - 1].u = i - 1;
    e[i - 1].v = i;
    e[i - 1].weight = (double)(1 + tz);
  }
  *out = e;
  return DATAMUNGE_OK;
}
