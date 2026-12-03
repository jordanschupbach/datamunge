/** @file edmonds_karp.c
 *  @brief Shortest-path BFS, checked residual pairs and Edmonds-Karp evidence (see edmonds_karp.h). */
#include <datamunge/algorithms/edmonds_karp.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_FlowEdge ek_edge;
typedef datamunge_algorithms_EdmondsKarpTrace ek_trace;

/** @brief Checked sum. */
static datamunge_status ek_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Edmonds-Karp: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Terminal and edge checks. */
static datamunge_status ek_validate(size_t n, const ek_edge* e, size_t m, size_t source, size_t sink) {
  if (source >= n || sink >= n || source == sink)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Edmonds-Karp: distinct valid terminals required");
  for (size_t i = 0; i < m; ++i)
    if (e[i].from >= n || e[i].to >= n || !isfinite(e[i].capacity) || e[i].capacity < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Edmonds-Karp: invalid finite capacity edge");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_edmonds_karp_trace_base_entries(size_t n, size_t m, size_t* out) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Edmonds-Karp: at least two vertices required");
  size_t arcs = 0, a = 0, b = 0;
  DATAMUNGE_TRY(ek_add(m, m, &arcs));
  if (arcs > (size_t)PTRDIFF_MAX / 24 || n > (size_t)PTRDIFF_MAX / 24 || n > (size_t)PTRDIFF_MAX / 8 ||
      m > (size_t)PTRDIFF_MAX / 8)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Edmonds-Karp: graph exceeds container geometry");
  DATAMUNGE_TRY(ek_add(m, 2, &a));
  DATAMUNGE_TRY(ek_add(n, n, &b));
  return ek_add(a, b, out);
}

/** @brief Reserves retained entries. */
static datamunge_status ek_capture(ek_trace* t, size_t entries, size_t cap) {
  if (!t) return DATAMUNGE_OK;
  size_t total = 0;
  DATAMUNGE_TRY(ek_add(t->captured_entries, entries, &total));
  if (cap && total > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Edmonds-Karp: capture limit exceeded");
  t->captured_entries = total;
  return DATAMUNGE_OK;
}

/** @brief Checked increase. */
static datamunge_status ek_increase(double before, double amount, double* out) {
  const double after = before + amount;
  if (!isfinite(after)) return datamunge_error(DATAMUNGE_OVERFLOW, "Edmonds-Karp: positive sum overflow");
  if (after <= before) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Edmonds-Karp: lost positive addition progress");
  *out = after;
  return DATAMUNGE_OK;
}

/** @brief Checked decrease. */
static datamunge_status ek_decrease(double before, double amount, double* out) {
  const double after = before - amount;
  if (!isfinite(after) || after < 0 || after >= before)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Edmonds-Karp: lost residual subtraction progress");
  *out = after;
  return DATAMUNGE_OK;
}

/** @brief Growable array helper. */
static datamunge_status ek_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? 2 * *cap : 8;
  while (next < need) next *= 2;
  void* q = datamunge_realloc(*p, next * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

/** @brief Kernel buffers. */
typedef struct ek_buf {
  size_t *afrom, *ato, *head_off, *head, *levels, *parents, *queue, *path;
  double* res;
} ek_buf;

/** @brief Releases kernel buffers. */
static void ek_buf_free(ek_buf* b) {
  datamunge_free(b->afrom);
  datamunge_free(b->ato);
  datamunge_free(b->head_off);
  datamunge_free(b->head);
  datamunge_free(b->levels);
  datamunge_free(b->parents);
  datamunge_free(b->queue);
  datamunge_free(b->path);
  datamunge_free(b->res);
}

/** @brief The shared kernel. */
static datamunge_status ek_core(size_t n, const ek_edge* edges, size_t m, size_t source, size_t sink, ek_trace* t, size_t cap,
                                datamunge_algorithms_MaxFlowResult* out, datamunge_algorithms_EdmondsKarpWork* w) {
  const size_t arcs = 2 * m;
  ek_buf b;
  memset(&b, 0, sizeof b);
  b.afrom = datamunge_alloc((arcs + 1) * sizeof(size_t));
  b.ato = datamunge_alloc((arcs + 1) * sizeof(size_t));
  b.res = datamunge_alloc((arcs + 1) * sizeof(double));
  b.head_off = datamunge_calloc(n + 1, sizeof(size_t));
  b.head = datamunge_alloc((arcs + 1) * sizeof(size_t));
  b.levels = datamunge_alloc(n * sizeof(size_t));
  b.parents = datamunge_alloc(n * sizeof(size_t));
  b.queue = datamunge_alloc(n * sizeof(size_t));
  b.path = datamunge_alloc(n * sizeof(size_t));
  out->edge_flow = datamunge_alloc((m ? m : 1) * sizeof(double));
  out->min_cut_source_side = datamunge_alloc(n * sizeof(size_t));
  if (!b.afrom || !b.ato || !b.res || !b.head_off || !b.head || !b.levels || !b.parents || !b.queue || !b.path ||
      !out->edge_flow || !out->min_cut_source_side) {
    ek_buf_free(&b);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t i = 0; i < m; ++i) {
    b.afrom[2 * i] = edges[i].from;
    b.ato[2 * i] = edges[i].to;
    b.res[2 * i] = edges[i].capacity;
    b.afrom[2 * i + 1] = edges[i].to;
    b.ato[2 * i + 1] = edges[i].from;
    b.res[2 * i + 1] = 0;
    ++b.head_off[edges[i].from + 1];
    ++b.head_off[edges[i].to + 1];
  }
  for (size_t v = 0; v < n; ++v) b.head_off[v + 1] += b.head_off[v];
  {
    size_t* pos = b.queue; /* reuse as fill cursors */
    for (size_t v = 0; v < n; ++v) pos[v] = b.head_off[v];
    for (size_t i = 0; i < m; ++i) {
      b.head[pos[edges[i].from]++] = 2 * i;
      b.head[pos[edges[i].to]++] = 2 * i + 1;
    }
  }
  size_t search_cap = 0, aug_cap = 0, arc_cap = 0;
  datamunge_status s = DATAMUNGE_OK;
  for (;;) {
    size_t entries = 0;
    s = ek_add(n, n, &entries);
    if (s == DATAMUNGE_OK) s = ek_add(1, entries, &entries);
    if (s == DATAMUNGE_OK) s = ek_capture(t, entries, cap);
    if (s == DATAMUNGE_OK) s = ek_add(w->bfs_calls, 1, &w->bfs_calls);
    if (s != DATAMUNGE_OK) break;
    for (size_t v = 0; v < n; ++v) {
      b.levels[v] = n;
      b.parents[v] = SIZE_MAX;
    }
    b.levels[source] = 0;
    size_t qn = 0, inspections = 0;
    b.queue[qn++] = source;
    for (size_t q = 0; q < qn && s == DATAMUNGE_OK; ++q) {
      const size_t u = b.queue[q];
      for (size_t k = b.head_off[u]; k < b.head_off[u + 1]; ++k) {
        s = ek_add(inspections, 1, &inspections);
        if (s != DATAMUNGE_OK) break;
        const size_t id = b.head[k];
        if (b.res[id] > 0 && b.levels[b.ato[id]] == n) {
          b.levels[b.ato[id]] = b.levels[u] + 1;
          b.parents[b.ato[id]] = id;
          b.queue[qn++] = b.ato[id];
        }
      }
    }
    if (s == DATAMUNGE_OK) s = ek_add(w->bfs_arc_inspections, inspections, &w->bfs_arc_inspections);
    if (s != DATAMUNGE_OK) break;
    const size_t search = w->bfs_calls - 1;
    if (t) {
      s = ek_grow((void**)&t->searches, &search_cap, t->search_count + 1, sizeof *t->searches);
      if (s == DATAMUNGE_OK && search_cap * n > 0) {
        size_t* lv = datamunge_realloc(t->search_levels, search_cap * n * sizeof(size_t));
        if (lv) t->search_levels = lv;
        size_t* pr = lv ? datamunge_realloc(t->search_parents, search_cap * n * sizeof(size_t)) : NULL;
        if (pr) t->search_parents = pr;
        if (!pr) s = DATAMUNGE_NO_MEMORY;
      }
      if (s != DATAMUNGE_OK) break;
      memcpy(t->search_levels + t->search_count * n, b.levels, n * sizeof(size_t));
      memcpy(t->search_parents + t->search_count * n, b.parents, n * sizeof(size_t));
      t->searches[t->search_count].flow_before = out->max_flow;
      t->searches[t->search_count].bfs_arc_inspections = inspections;
      ++t->search_count;
    }
    if (b.levels[sink] == n) {
      for (size_t v = 0; v < n; ++v)
        if (b.levels[v] != n) out->min_cut_source_side[out->min_cut_size++] = v;
      break;
    }
    size_t plen = 0;
    for (size_t v = sink; v != source; v = b.afrom[b.parents[v]]) b.path[plen++] = b.parents[v];
    for (size_t i = 0, j = plen - 1; i < j; ++i, --j) {
      const size_t tmp = b.path[i];
      b.path[i] = b.path[j];
      b.path[j] = tmp;
    }
    s = ek_add(1, plen, &entries);
    if (s == DATAMUNGE_OK) s = ek_capture(t, entries, cap);
    if (s != DATAMUNGE_OK) break;
    double amount = INFINITY;
    for (size_t i = 0; i < plen; ++i)
      if (b.res[b.path[i]] < amount) amount = b.res[b.path[i]];
    double next_flow = 0;
    s = ek_increase(out->max_flow, amount, &next_flow);
    if (s != DATAMUNGE_OK) break;
    if (t) {
      s = ek_grow((void**)&t->augmentations, &aug_cap, t->augmentation_count + 1, sizeof *t->augmentations);
      if (s == DATAMUNGE_OK) s = ek_grow((void**)&t->path_arcs, &arc_cap, t->path_arc_count + plen, sizeof *t->path_arcs);
      if (s != DATAMUNGE_OK) break;
    }
    const size_t path_begin = t ? t->path_arc_count : 0;
    for (size_t i = 0; i < plen && s == DATAMUNGE_OK; ++i) {
      const size_t id = b.path[i];
      double after = 0, paired = 0;
      s = ek_decrease(b.res[id], amount, &after);
      if (s == DATAMUNGE_OK) s = ek_increase(b.res[id ^ 1], amount, &paired);
      if (s != DATAMUNGE_OK) break;
      if (t) {
        datamunge_algorithms_EdmondsKarpPathArc* pa = &t->path_arcs[t->path_arc_count++];
        pa->input_edge = id / 2;
        pa->from = b.afrom[id];
        pa->to = b.ato[id];
        pa->reverse = (id & 1) != 0;
        pa->residual_before = b.res[id];
        pa->residual_after = after;
        pa->paired_before = b.res[id ^ 1];
        pa->paired_after = paired;
      }
      b.res[id] = after;
      b.res[id ^ 1] = paired;
    }
    if (s != DATAMUNGE_OK) break;
    if (t) {
      datamunge_algorithms_EdmondsKarpAugmentation* a = &t->augmentations[t->augmentation_count++];
      a->search = search;
      a->amount = amount;
      a->flow_before = out->max_flow;
      a->flow_after = next_flow;
      a->path_begin = path_begin;
      a->path_count = plen;
    }
    out->max_flow = next_flow;
    s = ek_add(w->augmentations, 1, &w->augmentations);
    if (s == DATAMUNGE_OK) s = ek_add(w->path_arc_updates, plen, &w->path_arc_updates);
    if (s != DATAMUNGE_OK) break;
    if (w->max_path_edges < plen) w->max_path_edges = plen;
  }
  if (s == DATAMUNGE_OK) {
    for (size_t i = 0; i < m; ++i) out->edge_flow[i] = b.res[2 * i + 1];
    out->edge_count = m;
  }
  ek_buf_free(&b);
  return s;
}

void datamunge_algorithms_MaxFlowResult_free(datamunge_algorithms_MaxFlowResult* r) {
  if (!r) return;
  datamunge_free(r->edge_flow);
  datamunge_free(r->min_cut_source_side);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_EdmondsKarpTrace_free(ek_trace* t) {
  if (!t) return;
  datamunge_free(t->edges);
  datamunge_algorithms_MaxFlowResult_free(&t->result);
  datamunge_free(t->searches);
  datamunge_free(t->search_levels);
  datamunge_free(t->search_parents);
  datamunge_free(t->augmentations);
  datamunge_free(t->path_arcs);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_edmonds_karp(size_t n, const ek_edge* edges, size_t m, size_t source, size_t sink,
                                                   datamunge_algorithms_MaxFlowResult* out,
                                                   datamunge_algorithms_EdmondsKarpWork* work) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_EdmondsKarpWork w;
  memset(&w, 0, sizeof w);
  size_t base = 0;
  DATAMUNGE_TRY(ek_validate(n, edges, m, source, sink));
  DATAMUNGE_TRY(datamunge_algorithms_edmonds_karp_trace_base_entries(n, m, &base));
  const datamunge_status s = ek_core(n, edges, m, source, sink, NULL, 0, out, &w);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_MaxFlowResult_free(out);
    return s;
  }
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_edmonds_karp_trace(size_t n, const ek_edge* edges, size_t m, size_t source, size_t sink,
                                                         size_t max_entries, ek_trace* out) {
  memset(out, 0, sizeof *out);
  size_t minimum = 0;
  DATAMUNGE_TRY(ek_validate(n, edges, m, source, sink));
  DATAMUNGE_TRY(datamunge_algorithms_edmonds_karp_trace_base_entries(n, m, &minimum));
  if (max_entries && minimum > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Edmonds-Karp: initial capture limit exceeded");
  out->vertex_count = n;
  out->source = source;
  out->sink = sink;
  out->edges = datamunge_alloc((m ? m : 1) * sizeof(ek_edge));
  if (!out->edges) return DATAMUNGE_NO_MEMORY;
  if (m) memcpy(out->edges, edges, m * sizeof(ek_edge));
  out->edge_count = m;
  datamunge_status s = ek_add(m, 1, &out->captured_entries);
  if (s == DATAMUNGE_OK) s = ek_core(n, edges, m, source, sink, out, max_entries, &out->result, &out->work);
  if (s != DATAMUNGE_OK) datamunge_algorithms_EdmondsKarpTrace_free(out);
  return s;
}
