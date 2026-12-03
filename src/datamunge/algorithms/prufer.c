/** @file prufer.c
 *  @brief Smallest-leaf Prüfer encoder/decoder over a min-heap of leaves, with leaf-set
 *         snapshots and the exhaustive enumeration (see prufer.h). */
#include <datamunge/algorithms/prufer.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status pf_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "prufer: out of memory"); }

/** @brief Checks the vertex count before allocation. */
static datamunge_status pf_vertices(size_t n, datamunge_algorithms_PruferOptions o) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prufer needs two vertices");
  if ((o.max_vertices && n > o.max_vertices) || n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prufer vertex cap");
  return DATAMUNGE_OK;
}

/** @brief Min-heap of distinct leaf ids. */
typedef struct pf_heap {
  size_t* a;
  size_t size;
} pf_heap;

static void pf_push(pf_heap* h, size_t v) {
  size_t i = h->size++;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (h->a[p] <= v) break;
    h->a[i] = h->a[p];
    i = p;
  }
  h->a[i] = v;
}

static size_t pf_pop(pf_heap* h) {
  const size_t top = h->a[0];
  const size_t last = h->a[--h->size];
  const size_t m = h->size;
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= m) break;
    if (c + 1 < m && h->a[c + 1] < h->a[c]) ++c;
    if (last <= h->a[c]) break;
    h->a[i] = h->a[c];
    i = c;
  }
  if (m) h->a[i] = last;
  return top;
}

static int pf_cmp(const void* x, const void* y) {
  const size_t a = *(const size_t*)x, b = *(const size_t*)y;
  return a < b ? -1 : (b < a ? 1 : 0);
}

/** @brief Trace history under construction. */
typedef struct pf_hist {
  size_t* pool;
  size_t pool_size, pool_cap;
  datamunge_algorithms_PruferStep* steps;
  size_t step_count, step_cap;
  size_t entries, cap;
} pf_hist;

/** @brief Admits retained entries. */
static datamunge_status pf_retain(pf_hist* h, size_t amount) {
  if (amount > SIZE_MAX - h->entries || (h->cap && (h->entries > h->cap || amount > h->cap - h->entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prufer history cap");
  h->entries += amount;
  return DATAMUNGE_OK;
}

/** @brief Grows a buffer to hold @p need elements. */
static datamunge_status pf_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return pf_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return pf_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return pf_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Appends an ascending copy of the leaf set to the pool (after admission). */
static datamunge_status pf_snapshot(pf_hist* h, const pf_heap* leaves, size_t* offset, size_t* size) {
  DATAMUNGE_TRY(pf_retain(h, leaves->size));
  if (leaves->size > SIZE_MAX - h->pool_size) return pf_oom();
  DATAMUNGE_TRY(pf_grow((void**)&h->pool, &h->pool_cap, h->pool_size + leaves->size, sizeof(size_t)));
  *offset = h->pool_size;
  *size = leaves->size;
  if (leaves->size) {
    memcpy(h->pool + h->pool_size, leaves->a, leaves->size * sizeof(size_t));
    qsort(h->pool + h->pool_size, leaves->size, sizeof(size_t), pf_cmp);
  }
  h->pool_size += leaves->size;
  return DATAMUNGE_OK;
}

/** @brief Appends a finished step. */
static datamunge_status pf_add_step(pf_hist* h, const datamunge_algorithms_PruferStep* s) {
  DATAMUNGE_TRY(pf_grow((void**)&h->steps, &h->step_cap, h->step_count + 1, sizeof *s));
  h->steps[h->step_count++] = *s;
  return DATAMUNGE_OK;
}

static void pf_hist_free(pf_hist* h) {
  datamunge_free(h->pool);
  datamunge_free(h->steps);
}

void datamunge_algorithms_PruferEncoding_free(datamunge_algorithms_PruferEncoding* e) {
  if (!e) return;
  datamunge_free(e->sequence);
  datamunge_free(e->initial_leaves);
  datamunge_free(e->steps);
  datamunge_free(e->leaf_pool);
  memset(e, 0, sizeof *e);
}

void datamunge_algorithms_PruferDecoding_free(datamunge_algorithms_PruferDecoding* d) {
  if (!d) return;
  datamunge_free(d->edges);
  datamunge_free(d->initial_leaves);
  datamunge_free(d->steps);
  datamunge_free(d->leaf_pool);
  memset(d, 0, sizeof *d);
}

/** @brief Copies the leaf set as the initial snapshot of a trace. */
static datamunge_status pf_initial(pf_hist* h, const pf_heap* leaves, size_t** out, size_t* out_size) {
  DATAMUNGE_TRY(pf_retain(h, leaves->size));
  *out = (size_t*)datamunge_alloc(leaves->size * sizeof(size_t));
  if (!*out) return pf_oom();
  if (leaves->size) {
    memcpy(*out, leaves->a, leaves->size * sizeof(size_t));
    qsort(*out, leaves->size, sizeof(size_t), pf_cmp);
  }
  *out_size = leaves->size;
  return DATAMUNGE_OK;
}

/** @brief Validates the tree then encodes it. */
static datamunge_status pf_encode(size_t n, const size_t* edges, size_t m, datamunge_algorithms_PruferOptions o,
                                  bool capture, datamunge_algorithms_PruferEncoding* out) {
  DATAMUNGE_TRY(pf_vertices(n, o));
  if (m != n - 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prufer edge count");
  for (size_t k = 0; k < m; ++k) {
    const size_t u = edges[2 * k], v = edges[2 * k + 1];
    if (u >= n || v >= n || u == v) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prufer endpoint or self loop");
  }
  datamunge_status st = DATAMUNGE_OK;
  pf_hist h;
  memset(&h, 0, sizeof h);
  h.cap = o.max_trace_entries;
  size_t* degree = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* start = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* adj = (size_t*)datamunge_alloc(2 * m * sizeof(size_t));
  size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* queue = (size_t*)datamunge_alloc(n * sizeof(size_t));
  unsigned char* seen = (unsigned char*)datamunge_calloc(n, 1);
  pf_heap leaves = {(size_t*)datamunge_alloc(n * sizeof(size_t)), 0};
  if (!degree || !start || !adj || !fill || !queue || !seen || !leaves.a) {
    st = pf_oom();
    goto done;
  }
  /* Adjacency in edge order: u gets v, v gets u, edge by edge. */
  for (size_t k = 0; k < m; ++k) {
    ++degree[edges[2 * k]];
    ++degree[edges[2 * k + 1]];
  }
  for (size_t v = 0; v < n; ++v) start[v + 1] = start[v] + degree[v];
  memcpy(fill, start, n * sizeof(size_t));
  for (size_t k = 0; k < m; ++k) {
    const size_t u = edges[2 * k], v = edges[2 * k + 1];
    adj[fill[u]++] = v;
    adj[fill[v]++] = u;
  }
  size_t qn = 1;
  queue[0] = 0;
  seen[0] = 1;
  for (size_t i = 0; i < qn; ++i)
    for (size_t k = start[queue[i]]; k < start[queue[i] + 1]; ++k) {
      const size_t v = adj[k];
      if (!seen[v]) {
        seen[v] = 1;
        queue[qn++] = v;
      }
    }
  if (qn != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prufer graph not a tree");
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    if (degree[i] == 1) pf_push(&leaves, i);
  if (capture && (st = pf_initial(&h, &leaves, &out->initial_leaves, &out->initial_size)) != DATAMUNGE_OK) goto done;
  unsigned char* removed = seen;
  memset(removed, 0, n);
  out->sequence = (size_t*)datamunge_alloc((n - 2) * sizeof(size_t));
  if (!out->sequence) {
    st = pf_oom();
    goto done;
  }
  for (size_t step = 0; step < n - 2; ++step) {
    if (leaves.size == 0) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "prufer missing leaf");
      goto done;
    }
    datamunge_algorithms_PruferStep rec;
    memset(&rec, 0, sizeof rec);
    if (capture) {
      if ((st = pf_retain(&h, 1)) != DATAMUNGE_OK) goto done;
      if ((st = pf_snapshot(&h, &leaves, &rec.before_offset, &rec.before_size)) != DATAMUNGE_OK) goto done;
    }
    const size_t leaf = pf_pop(&leaves);
    removed[leaf] = 1;
    size_t neighbor = n;
    for (size_t k = start[leaf]; k < start[leaf + 1]; ++k) {
      ++out->adjacency_entries_examined;
      if (!removed[adj[k]]) {
        neighbor = adj[k];
        break;
      }
    }
    if (neighbor == n || degree[neighbor] == 0) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "prufer missing neighbor");
      goto done;
    }
    const size_t before = degree[neighbor];
    out->sequence[out->sequence_size++] = neighbor;
    degree[leaf] = 0;
    if (--degree[neighbor] == 1) pf_push(&leaves, neighbor);
    if (capture) {
      rec.leaf = leaf;
      rec.neighbor = neighbor;
      rec.neighbor_degree_before = before;
      rec.neighbor_degree_after = degree[neighbor];
      rec.final_edge = false;
      if ((st = pf_snapshot(&h, &leaves, &rec.after_offset, &rec.after_size)) != DATAMUNGE_OK) goto done;
      if ((st = pf_add_step(&h, &rec)) != DATAMUNGE_OK) goto done;
    }
  }
  {
    size_t k = 0;
    for (size_t v = 0; v < n && k < 2; ++v)
      if (!removed[v]) out->survivors[k++] = v;
  }
  out->steps = h.steps;
  out->step_count = h.step_count;
  out->leaf_pool = h.pool;
  h.steps = NULL;
  h.pool = NULL;
done:
  pf_hist_free(&h);
  datamunge_free(degree);
  datamunge_free(start);
  datamunge_free(adj);
  datamunge_free(fill);
  datamunge_free(queue);
  datamunge_free(seen);
  datamunge_free(leaves.a);
  return st;
}

/** @brief Validates the code then decodes it. */
static datamunge_status pf_decode(const size_t* seq, size_t size, datamunge_algorithms_PruferOptions o, bool capture,
                                  datamunge_algorithms_PruferDecoding* out) {
  if (size > SIZE_MAX - 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prufer length overflow");
  const size_t n = size + 2;
  DATAMUNGE_TRY(pf_vertices(n, o));
  for (size_t k = 0; k < size; ++k)
    if (seq[k] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prufer code label");
  datamunge_status st = DATAMUNGE_OK;
  pf_hist h;
  memset(&h, 0, sizeof h);
  h.cap = o.max_trace_entries;
  size_t* degree = (size_t*)datamunge_alloc(n * sizeof(size_t));
  pf_heap leaves = {(size_t*)datamunge_alloc(n * sizeof(size_t)), 0};
  out->edges = (size_t*)datamunge_alloc(2 * (n - 1) * sizeof(size_t));
  if (!degree || !leaves.a || !out->edges) {
    st = pf_oom();
    goto done;
  }
  for (size_t v = 0; v < n; ++v) degree[v] = 1;
  for (size_t k = 0; k < size; ++k) ++degree[seq[k]];
  for (size_t v = 0; v < n; ++v)
    if (degree[v] == 1) pf_push(&leaves, v);
  if (capture && (st = pf_initial(&h, &leaves, &out->initial_leaves, &out->initial_size)) != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < size; ++k) {
    const size_t neighbor = seq[k];
    if (leaves.size == 0) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "prufer decode missing leaf");
      goto done;
    }
    datamunge_algorithms_PruferStep rec;
    memset(&rec, 0, sizeof rec);
    if (capture) {
      if ((st = pf_retain(&h, 1)) != DATAMUNGE_OK) goto done;
      if ((st = pf_snapshot(&h, &leaves, &rec.before_offset, &rec.before_size)) != DATAMUNGE_OK) goto done;
    }
    const size_t leaf = pf_pop(&leaves);
    const size_t before = degree[neighbor];
    out->edges[2 * out->edge_count] = leaf;
    out->edges[2 * out->edge_count + 1] = neighbor;
    ++out->edge_count;
    --degree[leaf];
    if (--degree[neighbor] == 1) pf_push(&leaves, neighbor);
    if (capture) {
      rec.leaf = leaf;
      rec.neighbor = neighbor;
      rec.neighbor_degree_before = before;
      rec.neighbor_degree_after = degree[neighbor];
      rec.final_edge = false;
      if ((st = pf_snapshot(&h, &leaves, &rec.after_offset, &rec.after_size)) != DATAMUNGE_OK) goto done;
      if ((st = pf_add_step(&h, &rec)) != DATAMUNGE_OK) goto done;
    }
  }
  if (leaves.size != 2) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "prufer final leaf invariant");
    goto done;
  }
  {
    datamunge_algorithms_PruferStep rec;
    memset(&rec, 0, sizeof rec);
    if (capture) {
      if ((st = pf_retain(&h, 1)) != DATAMUNGE_OK) goto done;
      if ((st = pf_snapshot(&h, &leaves, &rec.before_offset, &rec.before_size)) != DATAMUNGE_OK) goto done;
    }
    const size_t leaf = pf_pop(&leaves);
    const size_t neighbor = pf_pop(&leaves);
    out->edges[2 * out->edge_count] = leaf;
    out->edges[2 * out->edge_count + 1] = neighbor;
    ++out->edge_count;
    --degree[leaf];
    const size_t before = degree[neighbor];
    --degree[neighbor];
    if (capture) {
      rec.leaf = leaf;
      rec.neighbor = neighbor;
      rec.neighbor_degree_before = before;
      rec.neighbor_degree_after = degree[neighbor];
      rec.final_edge = true;
      if ((st = pf_snapshot(&h, &leaves, &rec.after_offset, &rec.after_size)) != DATAMUNGE_OK) goto done;
      if ((st = pf_add_step(&h, &rec)) != DATAMUNGE_OK) goto done;
    }
  }
  out->steps = h.steps;
  out->step_count = h.step_count;
  out->leaf_pool = h.pool;
  h.steps = NULL;
  h.pool = NULL;
done:
  pf_hist_free(&h);
  datamunge_free(degree);
  datamunge_free(leaves.a);
  return st;
}

static const datamunge_algorithms_PruferOptions pf_defaults = {1000000u, 1000000u};

datamunge_status datamunge_algorithms_tree_to_prufer(size_t n, const size_t* edges, size_t edge_count,
                                                     datamunge_algorithms_PruferEncoding* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pf_encode(n, edges, edge_count, pf_defaults, false, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PruferEncoding_free(out);
  return st;
}

datamunge_status datamunge_algorithms_tree_to_prufer_trace(size_t n, const size_t* edges, size_t edge_count,
                                                           datamunge_algorithms_PruferOptions options,
                                                           datamunge_algorithms_PruferEncoding* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pf_encode(n, edges, edge_count, options, true, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PruferEncoding_free(out);
  return st;
}

datamunge_status datamunge_algorithms_prufer_to_tree(const size_t* sequence, size_t size,
                                                     datamunge_algorithms_PruferDecoding* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pf_decode(sequence, size, pf_defaults, false, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PruferDecoding_free(out);
  return st;
}

datamunge_status datamunge_algorithms_prufer_to_tree_trace(const size_t* sequence, size_t size,
                                                           datamunge_algorithms_PruferOptions options,
                                                           datamunge_algorithms_PruferDecoding* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pf_decode(sequence, size, options, true, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PruferDecoding_free(out);
  return st;
}

/** @brief Lexicographic comparison of two stored trees of @p w entries. */
static int pf_cmp_tree(const size_t* a, const size_t* b, size_t w) {
  for (size_t i = 0; i < w; ++i)
    if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
  return 0;
}

/** @brief Merge sort of tree indices by stored edge lists. */
static void pf_sort_trees(size_t* idx, size_t* tmp, size_t n, const size_t* trees, size_t w) {
  if (n < 2) return;
  const size_t mid = n / 2;
  pf_sort_trees(idx, tmp, mid, trees, w);
  pf_sort_trees(idx + mid, tmp, n - mid, trees, w);
  size_t i = 0, j = mid, k = 0;
  while (i < mid && j < n) {
    if (pf_cmp_tree(trees + idx[j] * w, trees + idx[i] * w, w) < 0) tmp[k++] = idx[j++];
    else tmp[k++] = idx[i++];
  }
  while (i < mid) tmp[k++] = idx[i++];
  while (j < n) tmp[k++] = idx[j++];
  memcpy(idx, tmp, n * sizeof *idx);
}

/** @brief Sorts the n - 1 canonical pairs of one tree lexicographically (insertion sort). */
static void pf_sort_pairs(size_t* e, size_t m) {
  for (size_t i = 1; i < m; ++i) {
    const size_t u = e[2 * i], v = e[2 * i + 1];
    size_t j = i;
    while (j > 0 && (e[2 * (j - 1)] > u || (e[2 * (j - 1)] == u && e[2 * (j - 1) + 1] > v))) {
      e[2 * j] = e[2 * (j - 1)];
      e[2 * j + 1] = e[2 * (j - 1) + 1];
      --j;
    }
    e[2 * j] = u;
    e[2 * j + 1] = v;
  }
}

datamunge_status datamunge_algorithms_prufer_enumeration(size_t n, size_t max_sequences,
                                                         datamunge_algorithms_PruferEnumeration* out) {
  DATAMUNGE_TRY(pf_vertices(n, pf_defaults));
  size_t expected = 1;
  for (size_t i = 0; i < n - 2; ++i) {
    if (expected > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cayley count overflow");
    expected *= n;
    if (max_sequences && expected > max_sequences)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cayley enumeration cap");
  }
  if (max_sequences && expected > max_sequences) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cayley enumeration cap");
  const size_t w = 2 * (n - 1);
  if (expected > SIZE_MAX / sizeof(size_t) / w) return pf_oom();
  datamunge_status st = DATAMUNGE_OK;
  size_t* trees = (size_t*)datamunge_alloc(expected * w * sizeof(size_t));
  size_t* code = (size_t*)datamunge_calloc(n - 2 ? n - 2 : 1, sizeof(size_t));
  size_t* idx = (size_t*)datamunge_alloc(expected * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(expected * sizeof(size_t));
  if (!trees || !code || !idx || !tmp) {
    st = pf_oom();
    goto done;
  }
  size_t visited = 0;
  for (size_t i = 0; i < expected; ++i) {
    datamunge_algorithms_PruferDecoding d;
    memset(&d, 0, sizeof d);
    st = pf_decode(code, n - 2, pf_defaults, false, &d);
    if (st == DATAMUNGE_OK) {
      size_t* e = trees + i * w;
      for (size_t k = 0; k < n - 1; ++k) {
        const size_t u = d.edges[2 * k], v = d.edges[2 * k + 1];
        e[2 * k] = v < u ? v : u;
        e[2 * k + 1] = v < u ? u : v;
      }
      pf_sort_pairs(e, n - 1);
    }
    datamunge_algorithms_PruferDecoding_free(&d);
    if (st != DATAMUNGE_OK) goto done;
    ++visited;
    for (size_t j = n - 2; j > 0; --j) {
      if (++code[j - 1] < n) break;
      code[j - 1] = 0;
    }
  }
  for (size_t i = 0; i < expected; ++i) idx[i] = i;
  pf_sort_trees(idx, tmp, expected, trees, w);
  size_t distinct = 0;
  for (size_t i = 0; i < expected; ++i)
    if (i == 0 || pf_cmp_tree(trees + idx[i - 1] * w, trees + idx[i] * w, w) != 0) ++distinct;
  out->vertices = n;
  out->sequences = visited;
  out->distinct_trees = distinct;
  out->cayley_count = expected;
done:
  datamunge_free(trees);
  datamunge_free(code);
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}
