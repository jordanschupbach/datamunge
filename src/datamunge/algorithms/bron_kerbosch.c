/** @file bron_kerbosch.c
 *  @brief Pivoted Bron-Kerbosch over an adjacency matrix with optional frame records. */
#include <datamunge/algorithms/bron_kerbosch.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Bron-Kerbosch: out of memory"); }

static int reserve(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 16;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Bron-Kerbosch counter exceeds size_t");
  ++*value;
  return DATAMUNGE_OK;
}

/* Copies n ints into a new array (non-NULL even when n is 0). */
static int* copy_ints(const int* data, size_t n) {
  int* out = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (out && n) memcpy(out, data, n * sizeof(int));
  return out;
}

typedef struct search {
  const unsigned char* matrix; /* n x n, row-major. */
  size_t n;
  bool record;
  size_t max_calls;
  datamunge_algorithms_BronKerboschTrace* trace;
  size_t member_capacity, offset_capacity, node_capacity;
} search;

static int compare_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

static datamunge_status emit_clique(search* s, const int* r, size_t rn) {
  datamunge_algorithms_BronKerboschTrace* t = s->trace;
  const size_t start = t->clique_count ? t->clique_offsets[t->clique_count] : 0;
  if (!reserve((void**)&t->clique_members, &s->member_capacity, start + rn, sizeof(int)) ||
      !reserve((void**)&t->clique_offsets, &s->offset_capacity, t->clique_count + 2, sizeof(size_t)))
    return no_memory();
  if (rn) memcpy(t->clique_members + start, r, rn * sizeof(int));
  t->clique_offsets[t->clique_count] = start;
  t->clique_offsets[++t->clique_count] = start + rn;
  return DATAMUNGE_OK;
}

static datamunge_status record_node(search* s, size_t id, size_t parent, int via, const int* r, size_t rn, const int* p,
                                    size_t pn, const int* x, size_t xn, int pivot, int degree, const int* branch,
                                    size_t bn, bool reported) {
  datamunge_algorithms_BronKerboschTrace* t = s->trace;
  if (!reserve((void**)&t->nodes, &s->node_capacity, t->node_count + 1, sizeof *t->nodes)) return no_memory();
  datamunge_algorithms_BronKerboschNode* node = &t->nodes[t->node_count++];
  memset(node, 0, sizeof *node);
  node->id = id;
  node->parent = parent;
  node->via_vertex = via;
  node->pivot = pivot;
  node->pivot_degree = degree;
  node->reported = reported;
  node->r = copy_ints(r, rn);
  node->p = copy_ints(p, pn);
  node->x = copy_ints(x, xn);
  node->branch_vertices = copy_ints(branch, bn);
  if (!node->r || !node->p || !node->x || !node->branch_vertices) return no_memory();
  node->r_count = rn;
  node->p_count = pn;
  node->x_count = xn;
  node->branch_count = bn;
  return DATAMUNGE_OK;
}

/* One frame. Takes ownership of r, p and x; x has room for xn + pn entries. */
static datamunge_status visit(search* s, int* r, size_t rn, int* p, size_t pn, int* x, size_t xn, size_t parent, int via) {
  datamunge_algorithms_BronKerboschTrace* t = s->trace;
  const unsigned char* m = s->matrix;
  const size_t n = s->n;
  datamunge_status status = DATAMUNGE_OK;
  int* candidates = NULL;
  if (s->max_calls && t->recursive_calls >= s->max_calls) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Bron-Kerbosch call budget exhausted");
    goto done;
  }
  const size_t id = t->recursive_calls;
  if ((status = increment(&t->recursive_calls)) != DATAMUNGE_OK) goto done;
  if (t->max_depth < rn) t->max_depth = rn;
  if (pn == 0 && xn == 0) {
    if (s->record) {
      if ((status = record_node(s, id, parent, via, r, rn, p, pn, x, xn, -1, 0, NULL, 0, true)) != DATAMUNGE_OK) goto done;
      if ((status = increment(&t->clique_size_counts[rn])) != DATAMUNGE_OK) goto done;
    }
    status = emit_clique(s, r, rn);
    goto done;
  }
  int pivot = -1, best = -1;
  for (size_t i = 0; i < pn; ++i) {
    const int u = p[i];
    if ((status = increment(&t->pivot_candidates)) != DATAMUNGE_OK) goto done;
    int degree = 0;
    for (size_t k = 0; k < pn; ++k) {
      if ((status = increment(&t->pivot_tests)) != DATAMUNGE_OK) goto done;
      if (m[(size_t)u * n + (size_t)p[k]]) ++degree;
    }
    if (degree > best) {
      best = degree;
      pivot = u;
    }
  }
  for (size_t i = 0; i < xn; ++i) {
    const int u = x[i];
    if ((status = increment(&t->pivot_candidates)) != DATAMUNGE_OK) goto done;
    int degree = 0;
    for (size_t k = 0; k < pn; ++k) {
      if ((status = increment(&t->pivot_tests)) != DATAMUNGE_OK) goto done;
      if (m[(size_t)u * n + (size_t)p[k]]) ++degree;
    }
    if (degree > best) {
      best = degree;
      pivot = u;
    }
  }
  candidates = (int*)datamunge_alloc((pn ? pn : 1) * sizeof(int));
  if (!candidates) {
    status = no_memory();
    goto done;
  }
  size_t cn = 0;
  for (size_t k = 0; k < pn; ++k) {
    if ((status = increment(&t->branch_tests)) != DATAMUNGE_OK) goto done;
    if (!m[(size_t)pivot * n + (size_t)p[k]]) candidates[cn++] = p[k];
  }
  if (s->record && (status = record_node(s, id, parent, via, r, rn, p, pn, x, xn, pivot, best, candidates, cn, false)) != DATAMUNGE_OK)
    goto done;
  for (size_t c = 0; c < cn; ++c) {
    const int v = candidates[c];
    int* next_r = (int*)datamunge_alloc((rn + 1) * sizeof(int));
    int* next_p = (int*)datamunge_alloc((pn ? pn : 1) * sizeof(int));
    int* next_x = (int*)datamunge_alloc((xn + pn ? xn + pn : 1) * sizeof(int));
    if (!next_r || !next_p || !next_x) {
      datamunge_free(next_r);
      datamunge_free(next_p);
      datamunge_free(next_x);
      status = no_memory();
      goto done;
    }
    if (rn) memcpy(next_r, r, rn * sizeof(int));
    next_r[rn] = v;
    size_t npn = 0, nxn = 0;
    for (size_t k = 0; k < pn; ++k) {
      if ((status = increment(&t->intersection_tests)) != DATAMUNGE_OK) break;
      if (m[(size_t)v * n + (size_t)p[k]]) next_p[npn++] = p[k];
    }
    for (size_t k = 0; status == DATAMUNGE_OK && k < xn; ++k) {
      if ((status = increment(&t->intersection_tests)) != DATAMUNGE_OK) break;
      if (m[(size_t)v * n + (size_t)x[k]]) next_x[nxn++] = x[k];
    }
    if (status == DATAMUNGE_OK) status = increment(&t->branches);
    if (status != DATAMUNGE_OK) {
      datamunge_free(next_r);
      datamunge_free(next_p);
      datamunge_free(next_x);
      goto done;
    }
    /* The child's x may grow by at most its own p size; npn <= pn keeps xn + pn sufficient. */
    status = visit(s, next_r, rn + 1, next_p, npn, next_x, nxn, id, v);
    if (status != DATAMUNGE_OK) goto done;
    size_t w = 0;
    for (size_t k = 0; k < pn; ++k)
      if (p[k] != v) p[w++] = p[k];
    pn = w;
    x[xn++] = v;
  }
done:
  datamunge_free(candidates);
  datamunge_free(r);
  datamunge_free(p);
  datamunge_free(x);
  return status;
}

void datamunge_algorithms_BronKerboschTrace_free(datamunge_algorithms_BronKerboschTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->clique_members);
  datamunge_free(trace->clique_offsets);
  for (size_t i = 0; i < trace->node_count; ++i) {
    datamunge_free(trace->nodes[i].r);
    datamunge_free(trace->nodes[i].p);
    datamunge_free(trace->nodes[i].x);
    datamunge_free(trace->nodes[i].branch_vertices);
  }
  datamunge_free(trace->nodes);
  datamunge_free(trace->clique_size_counts);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status enumerate(int n, const size_t* offsets, const int* entries, size_t rows, size_t max_calls,
                                  bool record, datamunge_algorithms_BronKerboschTrace* out) {
  memset(out, 0, sizeof *out);
  if (n < 0 || rows < (size_t)n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bron-Kerbosch requires nonnegative n and at least n adjacency rows");
  for (int u = 0; u < n; ++u)
    for (size_t e = offsets[u]; e < offsets[u + 1]; ++e)
      if (entries[e] < 0 || entries[e] >= n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Bron-Kerbosch endpoint outside [0,n)");
  out->vertex_count = n;
  const size_t nn = (size_t)n;
  datamunge_status status = DATAMUNGE_OK;
  if (nn && nn > SIZE_MAX / nn) return no_memory();
  unsigned char* matrix = (unsigned char*)datamunge_calloc(nn ? nn * nn : 1, 1);
  if (!matrix) return no_memory();
  for (int u = 0; u < n; ++u)
    for (size_t e = offsets[u]; e < offsets[u + 1]; ++e) {
      const int v = entries[e];
      if ((status = increment(&out->input_adjacency_entries)) != DATAMUNGE_OK) goto fail;
      if (u != v && !matrix[(size_t)u * nn + (size_t)v]) {
        matrix[(size_t)u * nn + (size_t)v] = matrix[(size_t)v * nn + (size_t)u] = 1;
        if ((status = increment(&out->edge_count)) != DATAMUNGE_OK) goto fail;
      }
    }
  if (record) {
    out->clique_size_counts = (size_t*)datamunge_calloc(nn + 1, sizeof(size_t));
    if (!out->clique_size_counts) goto oom;
    out->clique_size_count_count = nn + 1;
  }
  {
    int* r = (int*)datamunge_alloc(sizeof(int));
    int* p = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
    int* x = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
    if (!r || !p || !x) {
      datamunge_free(r);
      datamunge_free(p);
      datamunge_free(x);
      goto oom;
    }
    for (int v = 0; v < n; ++v) p[v] = v;
    search s;
    memset(&s, 0, sizeof s);
    s.matrix = matrix;
    s.n = nn;
    s.record = record;
    s.max_calls = max_calls;
    s.trace = out;
    status = visit(&s, r, 0, p, nn, x, 0, 0, -1);
    if (status != DATAMUNGE_OK) goto fail;
  }
  for (size_t k = 0; k < out->clique_count; ++k) {
    const size_t a = out->clique_offsets[k], b = out->clique_offsets[k + 1];
    if (b - a > 1) qsort(out->clique_members + a, b - a, sizeof(int), compare_int);
  }
  datamunge_free(matrix);
  return DATAMUNGE_OK;
oom:
  status = no_memory();
fail:
  datamunge_free(matrix);
  datamunge_algorithms_BronKerboschTrace_free(out);
  return status;
}

datamunge_status datamunge_algorithms_bron_kerbosch(int n, const size_t* offsets, const int* entries, size_t rows,
                                                    datamunge_algorithms_BronKerboschTrace* out) {
  return enumerate(n, offsets, entries, rows, 0, false, out);
}

datamunge_status datamunge_algorithms_bron_kerbosch_trace(int n, const size_t* offsets, const int* entries, size_t rows,
                                                          size_t max_calls, datamunge_algorithms_BronKerboschTrace* out) {
  return enumerate(n, offsets, entries, rows, max_calls, true, out);
}

datamunge_status datamunge_algorithms_complete_multipartite_graph(const int* part_sizes, size_t part_count,
                                                                  size_t** offsets, int** entries, int* n_out) {
  *offsets = NULL;
  *entries = NULL;
  *n_out = 0;
  int n = 0;
  for (size_t i = 0; i < part_count; ++i) {
    const int size = part_sizes[i];
    if (size <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multipartite part sizes must be positive");
    if (size > INT_MAX - n) return datamunge_error(DATAMUNGE_OVERFLOW, "multipartite vertex count exceeds int");
    n += size;
  }
  const size_t nn = (size_t)n;
  int* group = (int*)datamunge_alloc((nn ? nn : 1) * sizeof(int));
  size_t* off = (size_t*)datamunge_alloc((nn + 1) * sizeof(size_t));
  if (!group || !off) {
    datamunge_free(group);
    datamunge_free(off);
    return no_memory();
  }
  int vertex = 0, id = 0;
  for (size_t i = 0; i < part_count; ++i) {
    for (int k = 0; k < part_sizes[i]; ++k) group[vertex++] = id;
    ++id;
  }
  /* Row u: every vertex of another group, ascending (vertex u has n - size(group u) neighbours). */
  off[0] = 0;
  {
    int u = 0;
    for (size_t i = 0; i < part_count; ++i)
      for (int k = 0; k < part_sizes[i]; ++k, ++u) off[u + 1] = off[u] + (nn - (size_t)part_sizes[i]);
  }
  int* adj = (int*)datamunge_alloc((off[nn] ? off[nn] : 1) * sizeof(int));
  if (!adj) {
    datamunge_free(group);
    datamunge_free(off);
    return no_memory();
  }
  for (int u = 0; u < n; ++u) {
    size_t w = off[u];
    for (int v = 0; v < n; ++v)
      if (group[u] != group[v]) adj[w++] = v;
  }
  datamunge_free(group);
  *offsets = off;
  *entries = adj;
  *n_out = n;
  return DATAMUNGE_OK;
}
