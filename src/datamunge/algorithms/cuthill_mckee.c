/** @file cuthill_mckee.c
 *  @brief Canonical normalized Cuthill-McKee queue kernel and symmetric-pattern utilities (see cuthill_mckee.h). */
#include <datamunge/algorithms/cuthill_mckee.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked size sum. */
static datamunge_status cm_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CM: size overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Rejects vertex counts beyond int ids. */
static datamunge_status cm_vertex_count(size_t n) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CM: too many vertices");
  return DATAMUNGE_OK;
}

/** @brief Allocates @p n elements of @p size bytes (at least one byte). */
static void* cm_alloc(size_t n, size_t size) {
  if (n && n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n ? n * size : 1);
}

/** @brief Checks every endpoint; returns the raw entry count. */
static datamunge_status cm_validate_raw(const datamunge_algorithms_SparsePattern* a, size_t* count) {
  DATAMUNGE_TRY(cm_vertex_count(a->vertex_count));
  size_t c = 0;
  for (size_t i = 0; i < a->vertex_count; ++i) {
    DATAMUNGE_TRY(cm_add(c, a->offsets[i + 1] - a->offsets[i], &c));
    for (size_t k = a->offsets[i]; k < a->offsets[i + 1]; ++k) {
      const int v = a->entries[k];
      if (v < 0 || (size_t)v >= a->vertex_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CM: invalid endpoint");
    }
  }
  if (count) *count = c;
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of ints, by (key[v], v) when @p key is given, else by value. */
static void cm_sort(int* v, size_t n, int* tmp, const int* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        const int a = v[i], b = v[j];
        int b_first;
        if (key) b_first = key[b] != key[a] ? key[b] < key[a] : b < a;
        else b_first = b < a;
        tmp[k++] = b_first ? v[j++] : v[i++];
      }
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof(int));
  }
}

/** @brief Whether sorted @p row contains @p x. */
static int cm_contains(const int* row, size_t n, int x) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (row[mid] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo < n && row[lo] == x;
}

/** @brief Copies a validated graph without loops or duplicates (rows sorted) and checks symmetry. */
static datamunge_status cm_normalize(const datamunge_algorithms_SparsePattern* a, datamunge_algorithms_SparsePattern* g) {
  const size_t n = a->vertex_count, total = a->offsets[n];
  memset(g, 0, sizeof *g);
  g->vertex_count = n;
  g->offsets = cm_alloc(n + 1, sizeof(size_t));
  g->entries = cm_alloc(total, sizeof(int));
  int* tmp = cm_alloc(total, sizeof(int));
  if (!g->offsets || !g->entries || !tmp) {
    datamunge_free(tmp);
    datamunge_algorithms_SparsePattern_free(g);
    return DATAMUNGE_NO_MEMORY;
  }
  size_t out = 0;
  g->offsets[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    int* row = g->entries + out;
    size_t m = 0;
    for (size_t k = a->offsets[i]; k < a->offsets[i + 1]; ++k)
      if (a->entries[k] != (int)i) row[m++] = a->entries[k];
    cm_sort(row, m, tmp, NULL);
    size_t u = 0;
    for (size_t k = 0; k < m; ++k)
      if (u == 0 || row[k] != row[u - 1]) row[u++] = row[k];
    out += u;
    g->offsets[i + 1] = out;
  }
  datamunge_free(tmp);
  for (size_t i = 0; i < n; ++i)
    for (size_t k = g->offsets[i]; k < g->offsets[i + 1]; ++k) {
      const int v = g->entries[k];
      if (!cm_contains(g->entries + g->offsets[v], g->offsets[v + 1] - g->offsets[v], (int)i)) {
        datamunge_algorithms_SparsePattern_free(g);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CM: asymmetric pattern");
      }
    }
  return DATAMUNGE_OK;
}

/** @brief One degree/id-prioritized BFS forest into @p order, optionally traced. */
static datamunge_status cm_traverse(const datamunge_algorithms_SparsePattern* g, bool reverse, int* order,
                                    datamunge_algorithms_CuthillMcKeeTrace* trace) {
  const size_t n = g->vertex_count;
  int* degree = cm_alloc(n, sizeof(int));
  int* seeds = cm_alloc(n, sizeof(int));
  int* queue = cm_alloc(n, sizeof(int));
  int* tmp = cm_alloc(n, sizeof(int));
  unsigned char* seen = cm_alloc(n, 1);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (!degree || !seeds || !queue || !tmp || !seen) goto done;
  for (size_t i = 0; i < n; ++i) {
    degree[i] = (int)(g->offsets[i + 1] - g->offsets[i]);
    seeds[i] = (int)i;
    seen[i] = 0;
  }
  cm_sort(seeds, n, tmp, degree);
  if (trace) {
    trace->vertex_count = n;
    trace->degree = cm_alloc(n, sizeof(int));
    trace->parent = cm_alloc(n, sizeof(int));
    trace->level = cm_alloc(n, sizeof(int));
    trace->roots = cm_alloc(n, sizeof(int));
    trace->steps = cm_alloc(n, sizeof *trace->steps);
    trace->enqueued = cm_alloc(n, sizeof(int));
    trace->forward_order = cm_alloc(n, sizeof(int));
    if (!trace->degree || !trace->parent || !trace->level || !trace->roots || !trace->steps || !trace->enqueued ||
        !trace->forward_order)
      goto done;
    if (n) memcpy(trace->degree, degree, n * sizeof(int));
  }
  size_t emitted = 0;
  for (size_t s = 0; s < n; ++s) {
    const int root = seeds[s];
    if (seen[root]) continue;
    size_t tail = 0;
    queue[tail++] = root;
    seen[root] = 1;
    if (trace) {
      trace->roots[trace->root_count++] = root;
      trace->parent[root] = root;
      trace->level[root] = 0;
    }
    for (size_t head = 0; head < tail; ++head) {
      const int u = queue[head];
      order[emitted++] = u;
      int* fresh = queue + tail;
      size_t m = 0;
      for (size_t k = g->offsets[u]; k < g->offsets[u + 1]; ++k)
        if (!seen[g->entries[k]]) fresh[m++] = g->entries[k];
      cm_sort(fresh, m, tmp, degree);
      for (size_t k = 0; k < m; ++k) {
        const int v = fresh[k];
        seen[v] = 1;
        if (trace) {
          trace->parent[v] = u;
          trace->level[v] = trace->level[u] + 1;
        }
      }
      tail += m;
      if (trace) {
        const size_t scanned = g->offsets[u + 1] - g->offsets[u];
        if (cm_add(trace->adjacency_scans, scanned, &trace->adjacency_scans) != DATAMUNGE_OK) {
          status = DATAMUNGE_LENGTH_ERROR;
          goto done;
        }
        const datamunge_algorithms_CuthillMcKeeStep step = {u, trace->neighbor_enqueues, m};
        if (m) memcpy(trace->enqueued + trace->neighbor_enqueues, fresh, m * sizeof(int));
        trace->steps[emitted - 1] = step;
        trace->neighbor_enqueues += m;
      }
    }
  }
  if (trace && n) memcpy(trace->forward_order, order, n * sizeof(int));
  if (reverse)
    for (size_t i = 0, j = n; i + 1 < j; ++i, --j) {
      const int t = order[i];
      order[i] = order[j - 1];
      order[j - 1] = t;
    }
  status = DATAMUNGE_OK;
done:
  datamunge_free(degree);
  datamunge_free(seeds);
  datamunge_free(queue);
  datamunge_free(tmp);
  datamunge_free(seen);
  return status;
}

datamunge_status datamunge_algorithms_cuthill_mckee(const datamunge_algorithms_SparsePattern* graph, bool reverse,
                                                    int* order) {
  DATAMUNGE_TRY(cm_validate_raw(graph, NULL));
  datamunge_algorithms_SparsePattern g;
  DATAMUNGE_TRY(cm_normalize(graph, &g));
  datamunge_status s = cm_traverse(&g, reverse, order, NULL);
  datamunge_algorithms_SparsePattern_free(&g);
  return s;
}

datamunge_status datamunge_algorithms_inverse_ordering(const int* order, size_t n, int* position) {
  DATAMUNGE_TRY(cm_vertex_count(n));
  for (size_t k = 0; k < n; ++k) position[k] = -1;
  for (size_t k = 0; k < n; ++k) {
    const int v = order[k];
    if (v < 0 || (size_t)v >= n || position[v] != -1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CM: invalid permutation");
    position[v] = (int)k;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cuthill_mckee_trace(const datamunge_algorithms_SparsePattern* graph, bool reverse,
                                                          size_t max_vertices, size_t max_adjacency_entries,
                                                          datamunge_algorithms_CuthillMcKeeTrace* out) {
  memset(out, 0, sizeof *out);
  size_t count = 0;
  DATAMUNGE_TRY(cm_validate_raw(graph, &count));
  if ((max_vertices && graph->vertex_count > max_vertices) || (max_adjacency_entries && count > max_adjacency_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CM: complete trace cap exceeded");
  datamunge_algorithms_SparsePattern g;
  DATAMUNGE_TRY(cm_normalize(graph, &g));
  const size_t n = graph->vertex_count;
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  out->order = cm_alloc(n, sizeof(int));
  out->position = cm_alloc(n, sizeof(int));
  if (out->order && out->position) s = cm_traverse(&g, reverse, out->order, out);
  if (s == DATAMUNGE_OK) s = datamunge_algorithms_inverse_ordering(out->order, n, out->position);
  datamunge_algorithms_SparsePattern_free(&g);
  if (s != DATAMUNGE_OK) datamunge_algorithms_CuthillMcKeeTrace_free(out);
  return s;
}

void datamunge_algorithms_CuthillMcKeeTrace_free(datamunge_algorithms_CuthillMcKeeTrace* t) {
  if (!t) return;
  datamunge_free(t->order);
  datamunge_free(t->position);
  datamunge_free(t->forward_order);
  datamunge_free(t->degree);
  datamunge_free(t->parent);
  datamunge_free(t->level);
  datamunge_free(t->roots);
  datamunge_free(t->steps);
  datamunge_free(t->enqueued);
  memset(t, 0, sizeof *t);
}

/** @brief Validates, inverts @p order and normalizes, in the C++ error order. */
static datamunge_status cm_prepare(const datamunge_algorithms_SparsePattern* a, const int* order, size_t order_size,
                                   int** pos, datamunge_algorithms_SparsePattern* g) {
  *pos = NULL;
  DATAMUNGE_TRY(cm_validate_raw(a, NULL));
  if (order_size != a->vertex_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CM: order size mismatch");
  DATAMUNGE_TRY(cm_vertex_count(order_size));
  int* p = cm_alloc(order_size, sizeof(int));
  if (!p) return DATAMUNGE_NO_MEMORY;
  datamunge_status s = datamunge_algorithms_inverse_ordering(order, order_size, p);
  if (s == DATAMUNGE_OK) s = cm_normalize(a, g);
  if (s != DATAMUNGE_OK) {
    datamunge_free(p);
    return s;
  }
  *pos = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_permute_symmetric_pattern(const datamunge_algorithms_SparsePattern* a,
                                                                const int* order, size_t order_size,
                                                                datamunge_algorithms_SparsePattern* out) {
  memset(out, 0, sizeof *out);
  int* pos;
  datamunge_algorithms_SparsePattern g;
  DATAMUNGE_TRY(cm_prepare(a, order, order_size, &pos, &g));
  const size_t n = g.vertex_count;
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  int* tmp = cm_alloc(g.offsets[n], sizeof(int));
  out->vertex_count = n;
  out->offsets = cm_alloc(n + 1, sizeof(size_t));
  out->entries = cm_alloc(g.offsets[n], sizeof(int));
  if (tmp && out->offsets && out->entries) {
    /* Row pos[i] of the output is row i of g relabelled. */
    out->offsets[0] = 0;
    for (size_t r = 0; r < n; ++r) {
      const int i = order[r];
      out->offsets[r + 1] = out->offsets[r] + (g.offsets[i + 1] - g.offsets[i]);
    }
    for (size_t i = 0; i < n; ++i) {
      int* row = out->entries + out->offsets[pos[i]];
      size_t m = 0;
      for (size_t k = g.offsets[i]; k < g.offsets[i + 1]; ++k) row[m++] = pos[g.entries[k]];
      cm_sort(row, m, tmp, NULL);
    }
    s = DATAMUNGE_OK;
  }
  datamunge_free(tmp);
  datamunge_free(pos);
  datamunge_algorithms_SparsePattern_free(&g);
  if (s != DATAMUNGE_OK) datamunge_algorithms_SparsePattern_free(out);
  return s;
}

datamunge_status datamunge_algorithms_symmetric_pattern_metrics(const datamunge_algorithms_SparsePattern* a,
                                                                const int* order, size_t order_size,
                                                                datamunge_algorithms_SymmetricPatternMetrics* m) {
  memset(m, 0, sizeof *m);
  int* pos;
  datamunge_algorithms_SparsePattern g;
  DATAMUNGE_TRY(cm_prepare(a, order, order_size, &pos, &g));
  const size_t n = g.vertex_count;
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  m->lower_width = cm_alloc(n, sizeof(size_t));
  m->upper_width = cm_alloc(n, sizeof(size_t));
  if (m->lower_width && m->upper_width) {
    m->size = n;
    for (size_t i = 0; i < n; ++i) m->lower_width[i] = m->upper_width[i] = 0;
    s = DATAMUNGE_OK;
    for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i)
      for (size_t k = g.offsets[i]; k < g.offsets[i + 1]; ++k) {
        const size_t row = (size_t)pos[i], col = (size_t)pos[g.entries[k]];
        if (col < row) {
          if (m->lower_width[row] < row - col) m->lower_width[row] = row - col;
          s = cm_add(m->edges, 1, &m->edges);
          if (s != DATAMUNGE_OK) break;
        } else if (m->upper_width[row] < col - row) {
          m->upper_width[row] = col - row;
        }
      }
    for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
      if (m->bandwidth < m->lower_width[i]) m->bandwidth = m->lower_width[i];
      if (m->bandwidth < m->upper_width[i]) m->bandwidth = m->upper_width[i];
      s = cm_add(m->lower_profile, m->lower_width[i], &m->lower_profile);
      if (s == DATAMUNGE_OK) s = cm_add(m->upper_profile, m->upper_width[i], &m->upper_profile);
    }
  }
  datamunge_free(pos);
  datamunge_algorithms_SparsePattern_free(&g);
  if (s != DATAMUNGE_OK) datamunge_algorithms_SymmetricPatternMetrics_free(m);
  return s;
}

void datamunge_algorithms_SymmetricPatternMetrics_free(datamunge_algorithms_SymmetricPatternMetrics* metrics) {
  if (!metrics) return;
  datamunge_free(metrics->lower_width);
  datamunge_free(metrics->upper_width);
  memset(metrics, 0, sizeof *metrics);
}

datamunge_status datamunge_algorithms_symmetric_pattern_coordinates(const datamunge_algorithms_SparsePattern* a,
                                                                    const int* order, size_t order_size,
                                                                    bool include_diagonal,
                                                                    datamunge_algorithms_SymmetricPatternCoordinates* p) {
  memset(p, 0, sizeof *p);
  datamunge_algorithms_SparsePattern g;
  DATAMUNGE_TRY(datamunge_algorithms_permute_symmetric_pattern(a, order, order_size, &g));
  const size_t n = g.vertex_count;
  size_t count = include_diagonal ? n : 0;
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) s = cm_add(count, g.offsets[i + 1] - g.offsets[i], &count);
  if (s == DATAMUNGE_OK) {
    p->row = cm_alloc(count, sizeof(double));
    p->column = cm_alloc(count, sizeof(double));
    if (!p->row || !p->column) s = DATAMUNGE_NO_MEMORY;
  }
  if (s == DATAMUNGE_OK) {
    size_t e = 0;
    for (size_t i = 0; i < n; ++i) {
      bool emitted = !include_diagonal;
      for (size_t k = g.offsets[i]; k < g.offsets[i + 1]; ++k) {
        const int v = g.entries[k];
        if (!emitted && (size_t)v > i) {
          p->row[e] = (double)i;
          p->column[e++] = (double)i;
          emitted = true;
        }
        p->row[e] = (double)i;
        p->column[e++] = v;
      }
      if (!emitted) {
        p->row[e] = (double)i;
        p->column[e++] = (double)i;
      }
    }
    p->size = e;
  }
  datamunge_algorithms_SparsePattern_free(&g);
  if (s != DATAMUNGE_OK) datamunge_algorithms_SymmetricPatternCoordinates_free(p);
  return s;
}

void datamunge_algorithms_SymmetricPatternCoordinates_free(datamunge_algorithms_SymmetricPatternCoordinates* c) {
  if (!c) return;
  datamunge_free(c->row);
  datamunge_free(c->column);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_algorithms_symmetric_band_pattern(size_t n, size_t width, size_t max_entries,
                                                             datamunge_algorithms_SparsePattern* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(cm_vertex_count(n));
  const size_t cap = n ? n - 1 : 0;
  if (cap < width) width = cap;
  size_t factor = 0;
  if (n) DATAMUNGE_TRY(cm_add(n, n - width - 1, &factor));
  if (width && factor > SIZE_MAX / width) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CM: pattern count overflow");
  const size_t entries = width * factor;
  if (max_entries && entries > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CM: complete pattern cap exceeded");
  out->vertex_count = n;
  out->offsets = cm_alloc(n + 1, sizeof(size_t));
  out->entries = cm_alloc(entries, sizeof(int));
  if (!out->offsets || !out->entries) {
    datamunge_algorithms_SparsePattern_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  size_t e = 0;
  out->offsets[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t right = n - 1 - i;
    const size_t lo = i > width ? i - width : 0, hi = i + (right < width ? right : width);
    for (size_t j = lo; j < i; ++j) out->entries[e++] = (int)j;
    for (size_t j = i + 1; j <= hi; ++j) out->entries[e++] = (int)j;
    out->offsets[i + 1] = e;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SparsePattern_free(datamunge_algorithms_SparsePattern* pattern) {
  if (!pattern) return;
  datamunge_free(pattern->offsets);
  datamunge_free(pattern->entries);
  memset(pattern, 0, sizeof *pattern);
}
