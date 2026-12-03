/** @file best_bin_first.c
 *  @brief Planar and bucketed k-d trees with Best Bin First search. */
#include <datamunge/geometry/best_bin_first.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ---- shared helpers ---------------------------------------------------------------------- */

/* Stable merge sort of int ids by a double key (strict less on keys). */
static void bbf_sort(int* v, int* tmp, size_t n, const double* key) {
  if (n < 2) return;
  const size_t h = n / 2;
  bbf_sort(v, tmp, h, key);
  bbf_sort(v + h, tmp, n - h, key);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = key[v[j]] < key[v[i]] ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

/* Min-heap of (key, node) ordered lexicographically (std::greater<pair<double,int>>). */
typedef struct bbf_qitem {
  double key;
  int node;
  double* offset; /* Kd cell keys only */
} bbf_qitem;

typedef struct bbf_queue {
  bbf_qitem* v;
  size_t n, cap;
  int by_node; /* also order ties by node */
} bbf_queue;

static int bbf_q_less(const bbf_queue* q, const bbf_qitem* a, const bbf_qitem* b) {
  if (a->key < b->key) return 1;
  if (!q->by_node || b->key < a->key) return 0;
  return a->node < b->node;
}

static datamunge_status bbf_q_push(bbf_queue* q, bbf_qitem e) {
  if (q->n == q->cap) {
    const size_t cap = q->cap ? q->cap * 2 : 16;
    bbf_qitem* grown = (bbf_qitem*)datamunge_realloc(q->v, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirst: out of memory");
    q->v = grown;
    q->cap = cap;
  }
  size_t i = q->n++;
  q->v[i] = e;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!bbf_q_less(q, &q->v[i], &q->v[p])) break;
    const bbf_qitem t = q->v[i];
    q->v[i] = q->v[p];
    q->v[p] = t;
    i = p;
  }
  return DATAMUNGE_OK;
}

static bbf_qitem bbf_q_pop(bbf_queue* q) {
  const bbf_qitem top = q->v[0];
  q->v[0] = q->v[--q->n];
  size_t i = 0;
  for (;;) {
    const size_t l = 2 * i + 1;
    size_t s = i;
    if (l < q->n && bbf_q_less(q, &q->v[l], &q->v[s])) s = l;
    if (l + 1 < q->n && bbf_q_less(q, &q->v[l + 1], &q->v[s])) s = l + 1;
    if (s == i) break;
    const bbf_qitem t = q->v[i];
    q->v[i] = q->v[s];
    q->v[s] = t;
    i = s;
  }
  return top;
}

static void bbf_q_free(bbf_queue* q) {
  for (size_t i = 0; i < q->n; ++i) datamunge_free(q->v[i].offset);
  datamunge_free(q->v);
}

/* ---- planar tree ------------------------------------------------------------------------- */

typedef struct bbf_node2 {
  int pt, axis, left, right;
} bbf_node2;

struct datamunge_geometry_BestBinFirst {
  datamunge_geometry_Point2D* pts;
  bbf_node2* nodes;
  int node_count;
  int root;
};

typedef struct bbf_build2 {
  datamunge_geometry_BestBinFirst* t;
  int* idx;
  int* tmp;
  double* xs;
  double* ys;
} bbf_build2;

static int bbf_build2_rec(bbf_build2* b, int lo, int hi, int depth) {
  if (lo >= hi) return -1;
  const int axis = depth & 1;
  const int mid = (lo + hi) / 2;
  bbf_sort(b->idx + lo, b->tmp, (size_t)(hi - lo), axis == 0 ? b->xs : b->ys);
  const int id = b->t->node_count++;
  bbf_node2 node = {b->idx[mid], axis, -1, -1};
  b->t->nodes[id] = node;
  const int l = bbf_build2_rec(b, lo, mid, depth + 1);
  const int r = bbf_build2_rec(b, mid + 1, hi, depth + 1);
  b->t->nodes[id].left = l;
  b->t->nodes[id].right = r;
  return id;
}

void datamunge_geometry_BestBinFirst_free(datamunge_geometry_BestBinFirst* tree) {
  if (!tree) return;
  datamunge_free(tree->pts);
  datamunge_free(tree->nodes);
  datamunge_free(tree);
}

datamunge_status datamunge_geometry_BestBinFirst_create(const datamunge_geometry_Point2D* points, size_t n,
                                                        datamunge_geometry_BestBinFirst** out) {
  *out = NULL;
  datamunge_geometry_BestBinFirst* t = (datamunge_geometry_BestBinFirst*)datamunge_calloc(1, sizeof *t);
  bbf_build2 b = {t, NULL, NULL, NULL, NULL};
  const size_t m = n ? n : 1;
  if (t) {
    t->root = -1;
    t->pts = (datamunge_geometry_Point2D*)datamunge_calloc(m, sizeof(datamunge_geometry_Point2D));
    t->nodes = (bbf_node2*)datamunge_calloc(m, sizeof(bbf_node2));
  }
  b.idx = (int*)datamunge_calloc(m, sizeof(int));
  b.tmp = (int*)datamunge_calloc(m, sizeof(int));
  b.xs = (double*)datamunge_calloc(m, sizeof(double));
  b.ys = (double*)datamunge_calloc(m, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!t || !t->pts || !t->nodes || !b.idx || !b.tmp || !b.xs || !b.ys)
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirst: out of memory");
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      t->pts[i] = points[i];
      b.idx[i] = (int)i;
      b.xs[i] = points[i].x;
      b.ys[i] = points[i].y;
    }
    if (n) t->root = bbf_build2_rec(&b, 0, (int)n, 0);
  }
  datamunge_free(b.idx);
  datamunge_free(b.tmp);
  datamunge_free(b.xs);
  datamunge_free(b.ys);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_BestBinFirst_free(t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

static double bbf_sq(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  const double dx = a.x - b.x, dy = a.y - b.y;
  return dx * dx + dy * dy;
}

datamunge_status datamunge_geometry_BestBinFirst_nearest_counted(const datamunge_geometry_BestBinFirst* tree,
                                                                 datamunge_geometry_Point2D query, int max_search,
                                                                 int* index, int* examined_out) {
  *index = -1;
  *examined_out = 0;
  if (!tree || tree->root < 0) return DATAMUNGE_OK;
  bbf_queue pq = {NULL, 0, 0, 1};
  const bbf_qitem root = {0.0, tree->root, NULL};
  DATAMUNGE_TRY(bbf_q_push(&pq, root));
  double best = INFINITY;
  int best_pt = -1, examined = 0;
  datamunge_status st = DATAMUNGE_OK;
  while (pq.n) {
    const bbf_qitem top = bbf_q_pop(&pq);
    if (top.key > best) break;
    int ni = top.node;
    while (ni >= 0) {
      const bbf_node2* nd = &tree->nodes[ni];
      const double d = bbf_sq(query, tree->pts[nd->pt]);
      if (d < best) {
        best = d;
        best_pt = nd->pt;
      }
      if (++examined >= max_search) goto done;
      const double diff = nd->axis == 0 ? query.x - tree->pts[nd->pt].x : query.y - tree->pts[nd->pt].y;
      const int near = diff < 0 ? nd->left : nd->right;
      const int far = diff < 0 ? nd->right : nd->left;
      if (far >= 0) {
        const bbf_qitem e = {diff * diff, far, NULL};
        st = bbf_q_push(&pq, e);
        if (st != DATAMUNGE_OK) goto done;
      }
      ni = near;
    }
  }
done:
  bbf_q_free(&pq);
  if (st != DATAMUNGE_OK) return st;
  *index = best_pt;
  *examined_out = examined;
  return DATAMUNGE_OK;
}

/* ---- bucketed k-d tree ------------------------------------------------------------------- */

typedef struct bbf_nodek {
  int axis;
  double split;
  int left, right, begin, end;
} bbf_nodek;

struct datamunge_geometry_BestBinFirstKd {
  double* pts; /* n * dim, row-major */
  size_t n, dim;
  int* order;
  bbf_nodek* nodes;
  size_t node_count, node_cap;
  int leaf_size;
  datamunge_geometry_BinPriority priority;
};

void datamunge_geometry_BestBinFirstKd_free(datamunge_geometry_BestBinFirstKd* tree) {
  if (!tree) return;
  datamunge_free(tree->pts);
  datamunge_free(tree->order);
  datamunge_free(tree->nodes);
  datamunge_free(tree);
}

typedef struct bbf_buildk {
  datamunge_geometry_BestBinFirstKd* t;
  int* tmp;
  double* key;
} bbf_buildk;

static datamunge_status bbf_buildk_rec(bbf_buildk* b, int begin, int end, int* id_out) {
  datamunge_geometry_BestBinFirstKd* t = b->t;
  if (t->node_count == t->node_cap) {
    const size_t cap = t->node_cap ? t->node_cap * 2 : 16;
    bbf_nodek* grown = (bbf_nodek*)datamunge_realloc(t->nodes, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
    t->nodes = grown;
    t->node_cap = cap;
  }
  const int id = (int)t->node_count++;
  const bbf_nodek blank = {-1, 0.0, -1, -1, 0, 0};
  t->nodes[id] = blank;
  *id_out = id;
  const double* P = t->pts;
  const size_t dim = t->dim;
  int axis = -1;
  double widest = 0.0;
  if (end - begin > t->leaf_size) {
    for (size_t a = 0; a < dim; ++a) {
      double lo = P[(size_t)t->order[begin] * dim + a], hi = lo;
      for (int i = begin + 1; i < end; ++i) {
        const double v = P[(size_t)t->order[i] * dim + a];
        lo = v < lo ? v : lo;
        hi = hi < v ? v : hi;
      }
      if (hi - lo > widest) {
        widest = hi - lo;
        axis = (int)a;
      }
    }
  }
  if (axis < 0) {
    t->nodes[id].begin = begin;
    t->nodes[id].end = end;
    return DATAMUNGE_OK;
  }
  const int mid = begin + (end - begin) / 2;
  for (size_t i = 0; i < t->n; ++i) b->key[i] = P[i * dim + (size_t)axis];
  bbf_sort(t->order + begin, b->tmp, (size_t)(end - begin), b->key);
  double split = P[(size_t)t->order[begin] * dim + (size_t)axis];
  for (int i = begin + 1; i < mid; ++i) {
    const double v = P[(size_t)t->order[i] * dim + (size_t)axis];
    split = split < v ? v : split;
  }
  t->nodes[id].axis = axis;
  t->nodes[id].split = split;
  int left = -1, right = -1;
  DATAMUNGE_TRY(bbf_buildk_rec(b, begin, mid, &left));
  DATAMUNGE_TRY(bbf_buildk_rec(b, mid, end, &right));
  t->nodes[id].left = left;
  t->nodes[id].right = right;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_BestBinFirstKd_create(const double* const* rows, const size_t* sizes, size_t n,
                                                          int leaf_size, datamunge_geometry_BinPriority priority,
                                                          datamunge_geometry_BestBinFirstKd** out) {
  *out = NULL;
  if (leaf_size < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BestBinFirstKd: leaf_size must be at least 1");
  const size_t dim = n ? sizes[0] : 0;
  for (size_t i = 0; i < n; ++i)
    if (sizes[i] != dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BestBinFirstKd: all points must have the same dimension");
  datamunge_geometry_BestBinFirstKd* t = (datamunge_geometry_BestBinFirstKd*)datamunge_calloc(1, sizeof *t);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
  t->n = n;
  t->dim = dim;
  t->leaf_size = leaf_size;
  t->priority = priority;
  *out = t;
  if (!n) return DATAMUNGE_OK;
  datamunge_status st = DATAMUNGE_OK;
  bbf_buildk b = {t, NULL, NULL};
  t->pts = (double*)datamunge_calloc((n * dim) != 0 ? n * dim : 1, sizeof(double));
  t->order = (int*)datamunge_calloc(n, sizeof(int));
  b.tmp = (int*)datamunge_calloc(n, sizeof(int));
  b.key = (double*)datamunge_calloc(n, sizeof(double));
  if (!t->pts || !t->order || !b.tmp || !b.key) st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      if (dim) memcpy(t->pts + i * dim, rows[i], dim * sizeof(double));
      t->order[i] = (int)i;
    }
    int root = 0;
    st = bbf_buildk_rec(&b, 0, (int)n, &root);
  }
  datamunge_free(b.tmp);
  datamunge_free(b.key);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_BestBinFirstKd_free(t);
    *out = NULL;
  }
  return st;
}

size_t datamunge_geometry_BestBinFirstKd_dimension(const datamunge_geometry_BestBinFirstKd* tree) {
  return tree ? tree->dim : 0;
}

size_t datamunge_geometry_BestBinFirstKd_leaf_count(const datamunge_geometry_BestBinFirstKd* tree) {
  size_t leaves = 0;
  if (tree)
    for (size_t i = 0; i < tree->node_count; ++i) leaves += tree->nodes[i].axis < 0;
  return leaves;
}

void datamunge_geometry_BestBinFirstResult_free(datamunge_geometry_BestBinFirstResult* result) {
  if (!result) return;
  datamunge_free(result->indices);
  datamunge_free(result->distances);
  memset(result, 0, sizeof *result);
}

/* Max-heap of (squared distance, index) pairs (std::priority_queue<pair<double,int>>). */
typedef struct bbf_best {
  double d;
  int p;
} bbf_best;

static int bbf_best_less(const bbf_best* a, const bbf_best* b) {
  return a->d < b->d || (!(b->d < a->d) && a->p < b->p);
}

static void bbf_best_push(bbf_best* h, size_t* n, bbf_best e) {
  size_t i = (*n)++;
  h[i] = e;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!bbf_best_less(&h[p], &h[i])) break;
    const bbf_best t = h[i];
    h[i] = h[p];
    h[p] = t;
    i = p;
  }
}

static bbf_best bbf_best_pop(bbf_best* h, size_t* n) {
  const bbf_best top = h[0];
  h[0] = h[--*n];
  size_t i = 0;
  for (;;) {
    const size_t l = 2 * i + 1;
    size_t s = i;
    if (l < *n && bbf_best_less(&h[s], &h[l])) s = l;
    if (l + 1 < *n && bbf_best_less(&h[s], &h[l + 1])) s = l + 1;
    if (s == i) break;
    const bbf_best t = h[i];
    h[i] = h[s];
    h[s] = t;
    i = s;
  }
  return top;
}

static double bbf_sqd(const double* a, const double* b, size_t dim) {
  double d = 0.0;
  for (size_t i = 0; i < dim; ++i) {
    const double t = a[i] - b[i];
    d += t * t;
  }
  return d;
}

datamunge_status datamunge_geometry_BestBinFirstKd_knn(const datamunge_geometry_BestBinFirstKd* tree,
                                                       const double* query, size_t query_dim, int k,
                                                       int max_examined, datamunge_geometry_BestBinFirstResult* out) {
  memset(out, 0, sizeof *out);
  if (k < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BestBinFirstKd::knn: k must be at least 1");
  if (query_dim != tree->dim && tree->n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BestBinFirstKd::knn: the query has the wrong dimension");
  if (!tree->n) {
    out->exact = true;
    return DATAMUNGE_OK;
  }
  const size_t dim = tree->dim;
  const int cell = tree->priority == DATAMUNGE_GEOMETRY_BIN_PRIORITY_CELL;
  const size_t heap_cap = (size_t)k < tree->n ? (size_t)k : tree->n;
  bbf_best* best = (bbf_best*)datamunge_calloc(heap_cap, sizeof(bbf_best));
  size_t nb = 0;
  bbf_queue queue = {NULL, 0, 0, 0};
  double* offset = NULL;
  datamunge_status st = DATAMUNGE_OK;
  bool budget_hit = false;
  if (!best) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
    goto done;
  }
  {
    bbf_qitem root = {0.0, 0, NULL};
    if (cell) {
      root.offset = (double*)datamunge_calloc(dim ? dim : 1, sizeof(double));
      if (!root.offset) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
        goto done;
      }
    }
    st = bbf_q_push(&queue, root);
    if (st != DATAMUNGE_OK) {
      datamunge_free(root.offset);
      goto done;
    }
  }
#define BBF_KTH() ((int)nb < k ? INFINITY : best[0].d)
  while (queue.n && !budget_hit) {
    const bbf_qitem entry = bbf_q_pop(&queue);
    datamunge_free(offset);
    offset = entry.offset;
    if (entry.key > BBF_KTH()) break;
    int node = entry.node;
    const double key = entry.key;
    while (tree->nodes[node].axis >= 0) {
      const bbf_nodek* nd = &tree->nodes[node];
      const double diff = query[nd->axis] - nd->split;
      const int near = diff <= 0 ? nd->left : nd->right;
      const int far = diff <= 0 ? nd->right : nd->left;
      if (cell) {
        const double far_key = key - offset[nd->axis] * offset[nd->axis] + diff * diff;
        if (far_key <= BBF_KTH()) {
          bbf_qitem e = {far_key, far, (double*)datamunge_calloc(dim, sizeof(double))};
          if (!e.offset) {
            st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
            goto done;
          }
          memcpy(e.offset, offset, dim * sizeof(double));
          e.offset[nd->axis] = diff;
          st = bbf_q_push(&queue, e);
          if (st != DATAMUNGE_OK) {
            datamunge_free(e.offset);
            goto done;
          }
        }
      } else {
        const double far_key = diff * diff;
        if (far_key <= BBF_KTH()) {
          const bbf_qitem e = {far_key, far, NULL};
          st = bbf_q_push(&queue, e);
          if (st != DATAMUNGE_OK) goto done;
        }
      }
      node = near;
    }
    ++out->leaves;
    for (int i = tree->nodes[node].begin; i < tree->nodes[node].end; ++i) {
      const int p = tree->order[i];
      const double d = bbf_sqd(query, tree->pts + (size_t)p * dim, dim);
      ++out->examined;
      const bbf_best cand = {d, p};
      if ((int)nb < k) {
        bbf_best_push(best, &nb, cand);
      } else if (d < best[0].d) {
        (void)bbf_best_pop(best, &nb);
        bbf_best_push(best, &nb, cand);
      }
      if (max_examined > 0 && out->examined >= max_examined) {
        budget_hit = true;
        break;
      }
    }
  }
#undef BBF_KTH
  out->exact = !budget_hit;
  out->indices = (int*)datamunge_calloc(nb ? nb : 1, sizeof(int));
  out->distances = (double*)datamunge_calloc(nb ? nb : 1, sizeof(double));
  if (!out->indices || !out->distances) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "BestBinFirstKd: out of memory");
    goto done;
  }
  out->count = nb;
  for (size_t i = nb; i-- > 0;) {
    const bbf_best top = bbf_best_pop(best, &nb);
    out->indices[i] = top.p;
    out->distances[i] = sqrt(top.d);
  }
done:
  datamunge_free(offset);
  bbf_q_free(&queue);
  datamunge_free(best);
  if (st != DATAMUNGE_OK) datamunge_geometry_BestBinFirstResult_free(out);
  return st;
}

/* (distance, index) ascending, as std::pair's operator<. */
static int bbf_pair_less(const bbf_best* a, const bbf_best* b) {
  return a->d < b->d || (!(b->d < a->d) && a->p < b->p);
}

static void bbf_pair_sort(bbf_best* v, bbf_best* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  bbf_pair_sort(v, tmp, h);
  bbf_pair_sort(v + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = bbf_pair_less(&v[j], &v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

datamunge_status datamunge_geometry_knn_brute_force(const double* const* rows, size_t n, const double* query,
                                                    size_t query_dim, int k, int** out, size_t* count) {
  *out = NULL;
  *count = 0;
  const size_t want = (size_t)(k < 0 ? 0 : k);
  const size_t kk = n < want ? n : want;
  bbf_best* all = (bbf_best*)datamunge_calloc(n ? n : 1, sizeof(bbf_best));
  bbf_best* tmp = (bbf_best*)datamunge_calloc(n ? n : 1, sizeof(bbf_best));
  int* res = (int*)datamunge_calloc(kk ? kk : 1, sizeof(int));
  if (!all || !tmp || !res) {
    datamunge_free(all);
    datamunge_free(tmp);
    datamunge_free(res);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_brute_force: out of memory");
  }
  for (size_t i = 0; i < n; ++i) {
    all[i].d = bbf_sqd(query, rows[i], query_dim);
    all[i].p = (int)i;
  }
  bbf_pair_sort(all, tmp, n);
  for (size_t i = 0; i < kk; ++i) res[i] = all[i].p;
  datamunge_free(all);
  datamunge_free(tmp);
  *out = res;
  *count = kk;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_knn_lists(const double* const* rows, const size_t* sizes, size_t n, int k,
                                              int** out, size_t** counts) {
  *out = NULL;
  *counts = NULL;
  if (k < 1 || (size_t)k >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knn_lists: k must be at least 1 and below the number of points");
  int* lists = (int*)datamunge_calloc(n * (size_t)k, sizeof(int));
  size_t* lens = (size_t*)datamunge_calloc(n, sizeof(size_t));
  if (!lists || !lens) {
    datamunge_free(lists);
    datamunge_free(lens);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_lists: out of memory");
  }
  for (size_t i = 0; i < n; ++i) {
    int* near = NULL;
    size_t m = 0;
    const datamunge_status st = datamunge_geometry_knn_brute_force(rows, n, rows[i], sizes[i], k + 1, &near, &m);
    if (st != DATAMUNGE_OK) {
      datamunge_free(lists);
      datamunge_free(lens);
      return st;
    }
    for (size_t t = 0; t < m; ++t)
      if ((size_t)near[t] != i && lens[i] < (size_t)k) lists[i * (size_t)k + lens[i]++] = near[t];
    datamunge_free(near);
  }
  *out = lists;
  *counts = lens;
  return DATAMUNGE_OK;
}
