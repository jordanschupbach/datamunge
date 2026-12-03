/** @file hdbscan.c
 *  @brief Exact mutual-reachability tree, minimum-size condensation and stability selection. */
#include <datamunge/stats/hdbscan.h>

#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/containers.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "HDBSCAN: out of memory"); }

/* Node of the single-linkage hierarchy: children[child_start .. child_start + child_count). */
typedef struct {
  size_t child_start, child_count;
  size_t size;
  double distance;
} Merge;

static datamunge_status distance(datamunge_cmat_f64 points, size_t i, size_t j, double* out) {
  long double norm = 0;
  for (size_t d = 0; d < points.cols; ++d) norm = hypotl(norm, (long double)AT(points, i, d) - AT(points, j, d));
  if (norm > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "HDBSCAN: Euclidean distance exceeds finite double range");
  *out = (double)norm;
  return DATAMUNGE_OK;
}

/* k-th smallest (0-based) of v[0..n) by three-way quickselect (v is reordered; the value is the
 * one std::nth_element leaves at position k). */
static double select_kth(double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n;
  while (hi - lo > 1) {
    const double pivot = v[lo + (hi - lo) / 2];
    size_t lt = lo, i = lo, gt = hi;
    while (i < gt) {
      if (v[i] < pivot) {
        const double t = v[lt];
        v[lt++] = v[i];
        v[i++] = t;
      } else if (pivot < v[i]) {
        const double t = v[--gt];
        v[gt] = v[i];
        v[i] = t;
      } else {
        ++i;
      }
    }
    if (k < lt)
      hi = lt;
    else if (k >= gt)
      lo = gt;
    else
      return pivot;
  }
  return v[k];
}

static datamunge_status core_distances(datamunge_cmat_f64 points, size_t rank, double* result) {
  const size_t n = points.rows;
  for (size_t i = 0; i < n; ++i) result[i] = 0;
  if (rank == 1) return DATAMUNGE_OK;
  double* row = (double*)datamunge_alloc(n * sizeof(double));
  if (!row) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    for (size_t j = 0; j < n; ++j)
      if ((st = distance(points, i, j, &row[j])) != DATAMUNGE_OK) break;
    if (st == DATAMUNGE_OK) result[i] = select_kth(row, n, rank - 1);
  }
  datamunge_free(row);
  return st;
}

static int edge_cmp(const void* pa, const void* pb) {
  const datamunge_stats_HdbscanMstEdge* a = (const datamunge_stats_HdbscanMstEdge*)pa;
  const datamunge_stats_HdbscanMstEdge* b = (const datamunge_stats_HdbscanMstEdge*)pb;
  if (a->distance < b->distance) return -1;
  if (b->distance < a->distance) return 1;
  if (a->first != b->first) return a->first < b->first ? -1 : 1;
  if (a->second != b->second) return a->second < b->second ? -1 : 1;
  return 0;
}

static datamunge_status build_mst(datamunge_cmat_f64 points, const double* core, datamunge_stats_HdbscanMstEdge* edges,
                                  size_t* edge_count) {
  const size_t n = points.rows;
  unsigned char* used = (unsigned char*)datamunge_calloc(n, 1);
  double* best = (double*)datamunge_alloc(n * sizeof(double));
  size_t* from = (size_t*)datamunge_alloc(n * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  size_t count_edges = 0;
  if (!used || !best || !from) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    best[i] = (double)INFINITY;
    from[i] = n;
  }
  best[0] = 0;
  for (size_t count = 0; count < n; ++count) {
    size_t v = n;
    for (size_t i = 0; i < n; ++i)
      if (!used[i] && (v == n || best[i] < best[v])) v = i;
    used[v] = 1;
    if (from[v] != n) {
      datamunge_stats_HdbscanMstEdge e;
      e.first = from[v] < v ? from[v] : v;
      e.second = from[v] < v ? v : from[v];
      e.distance = best[v];
      edges[count_edges++] = e;
    }
    for (size_t i = 0; i < n; ++i)
      if (!used[i]) {
        double d = 0;
        if ((st = distance(points, v, i, &d)) != DATAMUNGE_OK) goto done;
        double candidate = core[v];
        if (candidate < core[i]) candidate = core[i];
        if (candidate < d) candidate = d;
        if (candidate < best[i]) {
          best[i] = candidate;
          from[i] = v;
        }
      }
  }
  qsort(edges, count_edges, sizeof *edges, edge_cmp);
done:
  *edge_count = count_edges;
  datamunge_free(used);
  datamunge_free(best);
  datamunge_free(from);
  return st;
}

static int size_cmp(const void* pa, const void* pb) {
  const size_t a = *(const size_t*)pa, b = *(const size_t*)pb;
  return a < b ? -1 : (b < a ? 1 : 0);
}

/* (root, old) pairs ordered by root then by position. */
typedef struct {
  size_t root, position, old;
} Affected;

static int affected_cmp(const void* pa, const void* pb) {
  const Affected* a = (const Affected*)pa;
  const Affected* b = (const Affected*)pb;
  if (a->root != b->root) return a->root < b->root ? -1 : 1;
  return a->position < b->position ? -1 : (b->position < a->position ? 1 : 0);
}

typedef struct {
  Merge* nodes;
  size_t count;
  size_t* children;
  size_t child_count;
} Hierarchy;

static datamunge_status build_hierarchy(size_t n, const datamunge_stats_HdbscanMstEdge* edges, size_t edge_count,
                                        Hierarchy* h) {
  memset(h, 0, sizeof *h);
  datamunge_dstruct_DisjointSet* sets = NULL;
  size_t* active = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* affected = (size_t*)datamunge_alloc((2 * n + 2) * sizeof(size_t));
  Affected* groups = (Affected*)datamunge_alloc((2 * n + 2) * sizeof(Affected));
  h->nodes = (Merge*)datamunge_alloc(2 * n * sizeof(Merge));
  h->children = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!active || !affected || !groups || !h->nodes || !h->children) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_dstruct_DisjointSet_create(n, &sets)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) {
    h->nodes[i].child_start = 0;
    h->nodes[i].child_count = 0;
    h->nodes[i].size = 1;
    h->nodes[i].distance = 0;
    active[i] = i;
  }
  h->count = n;
  for (size_t first = 0; first < edge_count;) {
    size_t last = first, na = 0;
    const double level = edges[first].distance;
    for (; last < edge_count && edges[last].distance == level; ++last) {
      if ((st = datamunge_dstruct_DisjointSet_find(sets, edges[last].first, &affected[na++])) != DATAMUNGE_OK) goto done;
      if ((st = datamunge_dstruct_DisjointSet_find(sets, edges[last].second, &affected[na++])) != DATAMUNGE_OK) goto done;
    }
    qsort(affected, na, sizeof *affected, size_cmp);
    size_t unique = 0;
    for (size_t i = 0; i < na; ++i)
      if (unique == 0 || affected[unique - 1] != affected[i]) affected[unique++] = affected[i];
    for (size_t i = first; i < last; ++i) {
      int merged = 0;
      if ((st = datamunge_dstruct_DisjointSet_unite(sets, edges[i].first, edges[i].second, &merged)) != DATAMUNGE_OK)
        goto done;
    }
    for (size_t i = 0; i < unique; ++i) {
      groups[i].old = affected[i];
      groups[i].position = i;
      if ((st = datamunge_dstruct_DisjointSet_find(sets, affected[i], &groups[i].root)) != DATAMUNGE_OK) goto done;
    }
    qsort(groups, unique, sizeof *groups, affected_cmp);
    for (size_t i = 0; i < unique;) {
      const size_t root = groups[i].root;
      Merge node;
      node.child_start = h->child_count;
      node.child_count = 0;
      node.size = 0;
      node.distance = level;
      for (; i < unique && groups[i].root == root; ++i) {
        const size_t child = active[groups[i].old];
        h->children[h->child_count++] = child;
        ++node.child_count;
        node.size += h->nodes[child].size;
      }
      active[root] = h->count;
      h->nodes[h->count++] = node;
    }
    first = last;
  }
done:
  datamunge_dstruct_DisjointSet_free(sets);
  datamunge_free(active);
  datamunge_free(affected);
  datamunge_free(groups);
  return st;
}

/* Growable output arrays of the fit. */
typedef struct {
  datamunge_stats_HdbscanFit* fit;
  size_t edge_capacity, cluster_capacity;
} Builder;

static datamunge_status add_edge(Builder* b, size_t parent, size_t child, long double lambda, size_t size) {
  datamunge_stats_HdbscanFit* fit = b->fit;
  if (fit->condensed_count == b->edge_capacity) {
    const size_t cap = b->edge_capacity ? 2 * b->edge_capacity : 16;
    void* p = datamunge_realloc(fit->condensed_tree, cap * sizeof *fit->condensed_tree);
    if (!p) return no_memory();
    fit->condensed_tree = (datamunge_stats_HdbscanCondensedEdge*)p;
    b->edge_capacity = cap;
  }
  datamunge_stats_HdbscanCondensedEdge* e = &fit->condensed_tree[fit->condensed_count++];
  e->parent = parent;
  e->child = child;
  e->lambda = lambda;
  e->child_size = size;
  datamunge_stats_HdbscanCluster* cluster = &fit->clusters[parent - fit->n];
  if (lambda > cluster->birth_lambda) cluster->stability += size * (lambda - cluster->birth_lambda);
  return DATAMUNGE_OK;
}

static datamunge_status add_cluster(Builder* b, size_t id, size_t size, long double lambda) {
  datamunge_stats_HdbscanFit* fit = b->fit;
  if (fit->cluster_count == b->cluster_capacity) {
    const size_t cap = b->cluster_capacity ? 2 * b->cluster_capacity : 8;
    void* p = datamunge_realloc(fit->clusters, cap * sizeof *fit->clusters);
    if (!p) return no_memory();
    fit->clusters = (datamunge_stats_HdbscanCluster*)p;
    b->cluster_capacity = cap;
  }
  datamunge_stats_HdbscanCluster* c = &fit->clusters[fit->cluster_count++];
  c->id = id;
  c->birth_size = size;
  c->birth_lambda = lambda;
  c->stability = 0;
  c->selected = 0;
  return DATAMUNGE_OK;
}

/* Emits the point leaves of a pruned branch at the parent's split density (stack in pending). */
static datamunge_status prune(const Hierarchy* h, size_t node, Builder* b, size_t parent, long double lambda,
                              size_t* pending) {
  size_t top = 0;
  pending[top++] = node;
  while (top) {
    const size_t next = pending[--top];
    const Merge* m = &h->nodes[next];
    if (m->child_count == 0) {
      DATAMUNGE_TRY(add_edge(b, parent, next, lambda, 1));
    } else {
      for (size_t c = m->child_count; c-- > 0;) pending[top++] = h->children[m->child_start + c];
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status condense(const Hierarchy* h, size_t min_size, Builder* b) {
  const size_t n = b->fit->n;
  DATAMUNGE_TRY(add_cluster(b, n, n, 0));
  size_t* stack_node = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  size_t* stack_parent = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  size_t* scratch = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!stack_node || !stack_parent || !scratch) {
    st = no_memory();
    goto done;
  }
  size_t top = 0;
  stack_node[top] = h->count - 1;
  stack_parent[top++] = n;
  while (top) {
    --top;
    const size_t node = stack_node[top], parent = stack_parent[top];
    const Merge* merge = &h->nodes[node];
    const long double lambda = merge->distance > 0 ? 1.0L / merge->distance : (long double)INFINITY;
    size_t retained = 0;
    for (size_t c = 0; c < merge->child_count; ++c)
      if (h->nodes[h->children[merge->child_start + c]].size >= min_size) ++retained;
    for (size_t c = 0; c < merge->child_count; ++c) {
      const size_t child = h->children[merge->child_start + c];
      const size_t size = h->nodes[child].size;
      if (size < min_size) {
        if ((st = prune(h, child, b, parent, lambda, scratch)) != DATAMUNGE_OK) goto done;
      } else if (retained == 1) {
        stack_node[top] = child;
        stack_parent[top++] = parent;
      } else {
        const size_t cluster = n + b->fit->cluster_count;
        if ((st = add_cluster(b, cluster, size, lambda)) != DATAMUNGE_OK) goto done;
        if ((st = add_edge(b, parent, cluster, lambda, size)) != DATAMUNGE_OK) goto done;
        stack_node[top] = child;
        stack_parent[top++] = cluster;
      }
    }
  }
done:
  datamunge_free(stack_node);
  datamunge_free(stack_parent);
  datamunge_free(scratch);
  return st;
}

static datamunge_status select_clusters(datamunge_stats_HdbscanFit* fit, int allow_root) {
  const size_t n = fit->n, count = fit->cluster_count;
  size_t* parent = (size_t*)datamunge_calloc(count, sizeof(size_t));
  long double* descendant = (long double*)datamunge_calloc(count, sizeof(long double));
  unsigned char* prefer = (unsigned char*)datamunge_calloc(count, 1);
  int64_t* membership = (int64_t*)datamunge_alloc(count * sizeof(int64_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!parent || !descendant || !prefer || !membership) {
    st = no_memory();
    goto done;
  }
  for (size_t e = 0; e < fit->condensed_count; ++e)
    if (fit->condensed_tree[e].child >= n) parent[fit->condensed_tree[e].child - n] = fit->condensed_tree[e].parent - n;
  for (size_t c = count; c-- > 0;) {
    const long double own = fit->clusters[c].stability;
    prefer[c] = (c != 0 || allow_root) && own >= descendant[c];
    if (c != 0) descendant[parent[c]] += prefer[c] ? own : descendant[c];
  }
  int64_t label = 0;
  for (size_t c = 0; c < count; ++c) {
    membership[c] = -1;
    if (c != 0) membership[c] = membership[parent[c]];
    if (membership[c] < 0 && prefer[c]) {
      fit->clusters[c].selected = 1;
      membership[c] = label++;
    }
  }
  for (size_t e = 0; e < fit->condensed_count; ++e)
    if (fit->condensed_tree[e].child < n)
      fit->labels[fit->condensed_tree[e].child] = membership[fit->condensed_tree[e].parent - n];
done:
  datamunge_free(parent);
  datamunge_free(descendant);
  datamunge_free(prefer);
  datamunge_free(membership);
  return st;
}

void datamunge_stats_HdbscanFit_clear(datamunge_stats_HdbscanFit* fit) {
  if (!fit) return;
  datamunge_free(fit->labels);
  datamunge_free(fit->core_distances);
  datamunge_free(fit->minimum_spanning_tree);
  datamunge_free(fit->condensed_tree);
  datamunge_free(fit->clusters);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_fit_hdbscan(datamunge_cmat_f64 observations, const datamunge_stats_HdbscanOptions* options,
                                             datamunge_stats_HdbscanFit* out) {
  memset(out, 0, sizeof *out);
  const size_t n = observations.rows;
  const size_t rank = options->min_samples != 0 ? options->min_samples : options->min_cluster_size;
  int ok = !(n < 2 || observations.cols == 0 || options->min_cluster_size < 2 || options->min_cluster_size > n || rank > n);
  for (size_t i = 0; ok && i < n; ++i)
    for (size_t j = 0; ok && j < observations.cols; ++j)
      if (!isfinite(AT(observations, i, j))) ok = 0;
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HDBSCAN: invalid dimensions, controls or observations");
  /* The C++ hierarchy held 40-byte nodes (vector of children, size, distance). */
  if (n > ((size_t)PTRDIFF_MAX / 40) / 2 || (uintmax_t)n > (uintmax_t)INT64_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HDBSCAN: hierarchy exceeds storage capacity");
  Hierarchy h;
  memset(&h, 0, sizeof h);
  Builder b = {out, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  out->n = n;
  out->labels = (int64_t*)datamunge_alloc(n * sizeof(int64_t));
  out->core_distances = (double*)datamunge_alloc(n * sizeof(double));
  out->minimum_spanning_tree = (datamunge_stats_HdbscanMstEdge*)datamunge_alloc(n * sizeof(datamunge_stats_HdbscanMstEdge));
  if (!out->labels || !out->core_distances || !out->minimum_spanning_tree) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) out->labels[i] = -1;
  if ((st = core_distances(observations, rank, out->core_distances)) != DATAMUNGE_OK) goto done;
  if ((st = build_mst(observations, out->core_distances, out->minimum_spanning_tree, &out->mst_count)) != DATAMUNGE_OK)
    goto done;
  if ((st = build_hierarchy(n, out->minimum_spanning_tree, out->mst_count, &h)) != DATAMUNGE_OK) goto done;
  if ((st = condense(&h, options->min_cluster_size, &b)) != DATAMUNGE_OK) goto done;
  st = select_clusters(out, options->allow_single_cluster);
done:
  datamunge_free(h.nodes);
  datamunge_free(h.children);
  if (st != DATAMUNGE_OK) datamunge_stats_HdbscanFit_clear(out);
  return st;
}
