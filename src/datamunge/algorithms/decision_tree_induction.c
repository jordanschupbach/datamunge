/** @file decision_tree_induction.c
 *  @brief ID3 and restricted C4.5 induction kernels (see decision_tree_induction.h). */
#include <datamunge/algorithms/decision_tree_induction.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_DecisionTree dt_tree;
typedef datamunge_algorithms_DecisionTreeNode dt_node;

/** @brief Ascending int comparison. */
static int dt_cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

/** @brief Stable ascending merge sort of finite doubles (equal values such as -0.0 and +0.0 keep their
 *  input order, as std::sort does for the short ranges it insertion-sorts). */
static void dt_sort_doubles(double* v, double* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Sorts labels[rows] into @p scratch. */
static void dt_sorted_labels(const int* labels, const size_t* rows, size_t n, int* scratch) {
  for (size_t i = 0; i < n; ++i) scratch[i] = labels[rows[i]];
  qsort(scratch, n, sizeof(int), dt_cmp_int);
}

/** @brief Entropy with caller scratch of @p n ints (classes in ascending order, as std::map). */
static double dt_entropy(const int* labels, const size_t* rows, size_t n, int* scratch) {
  dt_sorted_labels(labels, rows, n, scratch);
  double h = 0.0;
  const double total = (double)n;
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j < n && scratch[j] == scratch[i]) ++j;
    const double p = (double)(j - i) / total;
    h -= p * log2(p);
    i = j;
  }
  return h;
}

/** @brief Majority label with caller scratch. */
static int dt_majority(const int* labels, const size_t* rows, size_t n, int* scratch) {
  dt_sorted_labels(labels, rows, n, scratch);
  int best = 0;
  size_t bc = 0;
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j < n && scratch[j] == scratch[i]) ++j;
    if (j - i > bc) {
      bc = j - i;
      best = scratch[i];
    }
    i = j;
  }
  return best;
}

bool datamunge_algorithms_tree_pure(const int* labels, const size_t* rows, size_t n) {
  for (size_t i = 1; i < n; ++i)
    if (labels[rows[i]] != labels[rows[0]]) return false;
  return true;
}

datamunge_status datamunge_algorithms_tree_class_entropy(const int* labels, const size_t* rows, size_t n, double* out) {
  int* scratch = datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!scratch) return DATAMUNGE_NO_MEMORY;
  *out = dt_entropy(labels, rows, n, scratch);
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_tree_majority_class(const int* labels, const size_t* rows, size_t n, int* out) {
  int* scratch = datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!scratch) return DATAMUNGE_NO_MEMORY;
  *out = dt_majority(labels, rows, n, scratch);
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

/** @brief Appends a default node; returns its index. */
static datamunge_status dt_push_node(dt_tree* t, size_t* cap, const char* too_many, int* id) {
  if (t->node_count >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%s", too_many);
  if (t->node_count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    dt_node* p = datamunge_realloc(t->nodes, next * sizeof *p);
    if (!p) return DATAMUNGE_NO_MEMORY;
    t->nodes = p;
    *cap = next;
  }
  dt_node* n = &t->nodes[t->node_count];
  memset(n, 0, sizeof *n);
  n->leaf = true;
  n->left = -1;
  n->right = -1;
  *id = (int)t->node_count++;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DecisionTree_free(dt_tree* tree) {
  if (!tree) return;
  datamunge_free(tree->nodes);
  datamunge_free(tree->child_values);
  datamunge_free(tree->child_nodes);
  memset(tree, 0, sizeof *tree);
}

/* ---------------------------------------------------------------- ID3 */

/** @brief (category, row) pair. */
typedef struct id3_pair {
  int value;
  size_t row;
} id3_pair;

/** @brief Stable merge sort of pairs by value. */
static void id3_sort(id3_pair* v, id3_pair* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j].value < v[i].value ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief ID3 builder state. */
typedef struct id3_ctx {
  const int* values;
  const size_t* offsets;
  const int* labels;
  size_t dim, max_depth;
  dt_tree* tree;
  size_t node_cap, child_cap;
  int* scratch;
} id3_ctx;

/** @brief Reserves @p count branch entries; returns the first. */
static datamunge_status id3_reserve_children(id3_ctx* c, size_t count, size_t* begin) {
  dt_tree* t = c->tree;
  if (t->child_total + count > c->child_cap) {
    size_t next = c->child_cap ? 2 * c->child_cap : 16;
    while (next < t->child_total + count) next *= 2;
    int* v = datamunge_realloc(t->child_values, next * sizeof(int));
    if (!v) return DATAMUNGE_NO_MEMORY;
    t->child_values = v;
    int* nd = datamunge_realloc(t->child_nodes, next * sizeof(int));
    if (!nd) return DATAMUNGE_NO_MEMORY;
    t->child_nodes = nd;
    c->child_cap = next;
  }
  *begin = t->child_total;
  t->child_total += count;
  return DATAMUNGE_OK;
}

/** @brief Recursive ID3 builder over @p rows; *id receives the node index. */
static datamunge_status id3_build(id3_ctx* c, const size_t* rows, size_t nr, const unsigned char* used, size_t used_count,
                                  size_t depth, int* id) {
  int idx = 0;
  DATAMUNGE_TRY(dt_push_node(c->tree, &c->node_cap, "id3_train: too many nodes", &idx));
  *id = idx;
  c->tree->nodes[idx].prediction = dt_majority(c->labels, rows, nr, c->scratch);
  if (datamunge_algorithms_tree_pure(c->labels, rows, nr) || used_count == c->dim || (c->max_depth && depth >= c->max_depth))
    return DATAMUNGE_OK;
  const double base_h = dt_entropy(c->labels, rows, nr, c->scratch);
  id3_pair* mem = datamunge_alloc(3 * (nr ? nr : 1) * sizeof(id3_pair));
  size_t* subrows = datamunge_alloc((nr ? nr : 1) * sizeof(size_t));
  unsigned char* used2 = datamunge_alloc(c->dim ? c->dim : 1);
  datamunge_status s = DATAMUNGE_OK;
  if (!mem || !subrows || !used2) s = DATAMUNGE_NO_MEMORY;
  id3_pair* cur = mem;
  id3_pair* best = mem ? mem + nr : NULL;
  id3_pair* tmp = mem ? mem + 2 * nr : NULL;
  double best_gain = -1.0;
  size_t best_feat = 0, best_groups = 0;
  for (size_t f = 0; f < c->dim && s == DATAMUNGE_OK; ++f) {
    if (used[f]) continue;
    for (size_t i = 0; i < nr; ++i) {
      cur[i].value = c->values[c->offsets[rows[i]] + f];
      cur[i].row = rows[i];
    }
    id3_sort(cur, tmp, nr);
    double cond_h = 0.0;
    size_t groups = 0;
    for (size_t i = 0; i < nr;) {
      size_t j = i;
      while (j < nr && cur[j].value == cur[i].value) ++j;
      for (size_t k = i; k < j; ++k) subrows[k - i] = cur[k].row;
      cond_h += ((double)(j - i) / (double)nr) * dt_entropy(c->labels, subrows, j - i, c->scratch);
      ++groups;
      i = j;
    }
    const double gain = base_h - cond_h;
    if (gain > best_gain) {
      best_gain = gain;
      best_feat = f;
      best_groups = groups;
      memcpy(best, cur, nr * sizeof *cur);
    }
  }
  if (s == DATAMUNGE_OK && !(best_gain <= 0.0 || best_groups < 2)) {
    dt_node* node = &c->tree->nodes[idx];
    node->leaf = false;
    node->feature = best_feat;
    memcpy(used2, used, c->dim);
    used2[best_feat] = 1;
    size_t begin = 0;
    s = id3_reserve_children(c, best_groups, &begin);
    if (s == DATAMUNGE_OK) {
      c->tree->nodes[idx].child_begin = begin;
      c->tree->nodes[idx].child_count = best_groups;
      size_t g = 0;
      for (size_t i = 0; i < nr;) {
        size_t j = i;
        while (j < nr && best[j].value == best[i].value) ++j;
        c->tree->child_values[begin + g] = best[i].value;
        c->tree->child_nodes[begin + g] = -1;
        ++g;
        i = j;
      }
      g = 0;
      for (size_t i = 0; i < nr && s == DATAMUNGE_OK;) {
        size_t j = i;
        while (j < nr && best[j].value == best[i].value) ++j;
        for (size_t k = i; k < j; ++k) subrows[k - i] = best[k].row;
        int child = 0;
        s = id3_build(c, subrows, j - i, used2, used_count + 1, depth + 1, &child);
        if (s == DATAMUNGE_OK) c->tree->child_nodes[begin + g] = child;
        ++g;
        i = j;
      }
    }
  }
  datamunge_free(mem);
  datamunge_free(subrows);
  datamunge_free(used2);
  return s;
}

/** @brief Width of row 0, or 0 for no rows. */
static size_t dt_dim(const datamunge_algorithms_TreeFeatures* f) {
  return f->rows ? f->offsets[1] - f->offsets[0] : 0;
}

datamunge_status datamunge_algorithms_id3_train(const datamunge_algorithms_TreeFeatures* features, const int* values,
                                                const int* labels, size_t label_count, size_t max_depth, dt_tree* out) {
  memset(out, 0, sizeof *out);
  if (features->rows != label_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_train: label count mismatch");
  const size_t dim = dt_dim(features), n = features->rows;
  for (size_t i = 0; i < n; ++i)
    if (features->offsets[i + 1] - features->offsets[i] != dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_train: ragged features");
  if (!n) return DATAMUNGE_OK;
  id3_ctx c = {values, features->offsets, labels, dim, max_depth, out, 0, 0, NULL};
  size_t* all = datamunge_alloc(n * sizeof(size_t));
  unsigned char* used = datamunge_calloc(dim ? dim : 1, 1);
  c.scratch = datamunge_alloc(n * sizeof(int));
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  if (all && used && c.scratch) {
    for (size_t i = 0; i < n; ++i) all[i] = i;
    int root = 0;
    s = id3_build(&c, all, n, used, 0, 0, &root);
  }
  datamunge_free(all);
  datamunge_free(used);
  datamunge_free(c.scratch);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DecisionTree_free(out);
  return s;
}

datamunge_status datamunge_algorithms_id3_predict_visit(
    const dt_tree* tree, const int* x, size_t x_size, datamunge_algorithms_ID3Visit visitor,
    void* context, int* prediction, bool* fallback) {
  int idx = 0;
  for (size_t steps = 0; steps < tree->node_count; ++steps) {
    if (idx < 0 || (size_t)idx >= tree->node_count || !tree->nodes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_predict: invalid node index");
    const dt_node* node = &tree->nodes[idx];
    if (node->leaf) {
      if (visitor) DATAMUNGE_TRY(visitor(context, (size_t)idx, node, -1, false));
      *prediction = node->prediction;
      if (fallback) *fallback = false;
      return DATAMUNGE_OK;
    }
    if (node->feature >= x_size || !x)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_predict: short query");
    const int v = x[node->feature];
    const size_t begin = node->child_begin, count = node->child_count;
    if (count && (!tree->child_values || !tree->child_nodes ||
                  begin > tree->child_total || count > tree->child_total - begin))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_predict: invalid child range");
    size_t lo = begin, hi = begin + count;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (tree->child_values[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    const bool unseen = lo == begin + count || tree->child_values[lo] != v;
    if (visitor) DATAMUNGE_TRY(visitor(context, (size_t)idx, node, v, unseen));
    if (unseen) {
      *prediction = node->prediction;
      if (fallback) *fallback = true;
      return DATAMUNGE_OK;
    }
    idx = tree->child_nodes[lo];
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "id3_predict: empty tree or cycle");
}

datamunge_status datamunge_algorithms_id3_predict(const dt_tree* tree, const int* x, size_t x_size, int* out) {
  return datamunge_algorithms_id3_predict_visit(tree, x, x_size, NULL, NULL, out, NULL);
}

/* ---------------------------------------------------------------- C4.5 */

/** @brief Checked work increment. */
static datamunge_status c45_add_work(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_OVERFLOW, "c45_train: work count overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

/** @brief std::midpoint for double, per the P0811R3 reference algorithm. */
static double c45_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = a < 0 ? -a : a, abs_b = b < 0 ? -b : b;
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief One pending node. */
typedef struct c45_work {
  size_t* rows;
  size_t n, depth;
  int parent;
  bool left;
} c45_work;

/** @brief Growable array append. */
static datamunge_status c45_grow(void** data, size_t* cap, size_t size, size_t elem, size_t need) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? 2 * *cap : 16;
  while (next < need) next *= 2;
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return DATAMUNGE_NO_MEMORY;
  (void)size;
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

/** @brief Pushes a pending node taking ownership of @p rows. */
static datamunge_status c45_push(c45_work** stack, size_t* count, size_t* cap, c45_work w) {
  datamunge_status s = c45_grow((void**)stack, cap, *count, sizeof(c45_work), *count + 1);
  if (s != DATAMUNGE_OK) {
    datamunge_free(w.rows);
    return s;
  }
  (*stack)[(*count)++] = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_C45Trace_free(datamunge_algorithms_C45Trace* trace) {
  if (!trace) return;
  datamunge_algorithms_DecisionTree_free(&trace->tree);
  datamunge_free(trace->nodes);
  datamunge_free(trace->rows);
  datamunge_free(trace->candidates);
  memset(trace, 0, sizeof *trace);
}

/** @brief Scratch of the C4.5 kernel. */
typedef struct c45_scratch {
  int* labels;
  double* values;
  size_t* lo;
  size_t* hi;
} c45_scratch;

/** @brief Splits rows at threshold on feature f into lo/hi. */
static void c45_partition(const double* values, const size_t* offsets, const size_t* rows, size_t n, size_t f,
                          double threshold, size_t* lo, size_t* nlo, size_t* hi, size_t* nhi) {
  *nlo = *nhi = 0;
  for (size_t i = 0; i < n; ++i) {
    if (values[offsets[rows[i]] + f] <= threshold) lo[(*nlo)++] = rows[i];
    else hi[(*nhi)++] = rows[i];
  }
}

/** @brief Processes one node of the C4.5 loop. */
static datamunge_status c45_node(const datamunge_algorithms_TreeFeatures* features, const double* values, const int* labels,
                                 size_t dim, bool record, datamunge_algorithms_C45Trace* out, c45_work* work,
                                 c45_work** stack, size_t* stack_count, size_t* stack_cap, size_t* caps, c45_scratch* w) {
  const datamunge_algorithms_C45Options options = out->options;
  const size_t* rows = work->rows;
  const size_t n = work->n;
  int id = 0;
  DATAMUNGE_TRY(dt_push_node(&out->tree, &caps[0], "c45_train: too many nodes", &id));
  out->tree.nodes[id].prediction = dt_majority(labels, rows, n, w->labels);
  if (work->parent >= 0) {
    if (work->left) out->tree.nodes[work->parent].left = id;
    else out->tree.nodes[work->parent].right = id;
  }
  datamunge_algorithms_C45NodeTrace prov;
  memset(&prov, 0, sizeof prov);
  prov.depth = work->depth;
  if (record) {
    DATAMUNGE_TRY(c45_grow((void**)&out->rows, &caps[1], out->row_total, sizeof(size_t), out->row_total + n));
    if (n) memcpy(out->rows + out->row_total, rows, n * sizeof(size_t));
    prov.row_begin = out->row_total;
    prov.row_count = n;
    out->row_total += n;
    prov.entropy = dt_entropy(labels, rows, n, w->labels);
    prov.candidate_begin = out->candidates_size;
  }
  if (datamunge_algorithms_tree_pure(labels, rows, n)) prov.reason = DATAMUNGE_ALGORITHMS_C45_PURE;
  else if (n < options.min_samples) prov.reason = DATAMUNGE_ALGORITHMS_C45_TOO_SMALL;
  else if (options.max_depth && work->depth >= options.max_depth) prov.reason = DATAMUNGE_ALGORITHMS_C45_DEPTH_LIMIT;
  else {
    const double base_h = dt_entropy(labels, rows, n, w->labels);
    double best_ratio = 0, best_threshold = 0;
    size_t best_feature = 0, best_candidate = 0;
    bool found = false;
    for (size_t f = 0; f < dim; ++f) {
      for (size_t i = 0; i < n; ++i) w->values[i] = values[features->offsets[rows[i]] + f];
      dt_sort_doubles(w->values, w->values + n, n);
      size_t u = 0;
      for (size_t i = 0; i < n; ++i)
        if (u == 0 || !(w->values[u - 1] == w->values[i])) w->values[u++] = w->values[i];
      for (size_t k = 0; k + 1 < u; ++k) {
        if (options.max_candidates && out->candidate_count >= options.max_candidates)
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "c45_train: candidate budget exceeded");
        DATAMUNGE_TRY(c45_add_work(&out->candidate_count, 1));
        DATAMUNGE_TRY(c45_add_work(&out->candidate_row_tests, n));
        double threshold = c45_midpoint(w->values[k], w->values[k + 1]);
        if (threshold >= w->values[k + 1]) threshold = w->values[k];
        size_t nlo = 0, nhi = 0;
        c45_partition(values, features->offsets, rows, n, f, threshold, w->lo, &nlo, w->hi, &nhi);
        const double pl = (double)nlo / (double)n;
        const double ph = (double)nhi / (double)n;
        const double conditional = pl * dt_entropy(labels, w->lo, nlo, w->labels) + ph * dt_entropy(labels, w->hi, nhi, w->labels);
        const double gain = base_h - conditional;
        const double split = -pl * log2(pl) - ph * log2(ph);
        const double ratio = gain / split;
        const size_t candidate = out->candidates_size;
        if (record) {
          DATAMUNGE_TRY(c45_grow((void**)&out->candidates, &caps[2], out->candidates_size,
                                 sizeof(datamunge_algorithms_C45Candidate), out->candidates_size + 1));
          const datamunge_algorithms_C45Candidate cand = {(size_t)id, f, w->values[k], w->values[k + 1], threshold, nlo, nhi,
                                                          conditional, gain, split, ratio, false};
          out->candidates[out->candidates_size++] = cand;
        }
        if (ratio > best_ratio) {
          best_ratio = ratio;
          best_threshold = threshold;
          best_feature = f;
          best_candidate = candidate;
          found = true;
        }
      }
    }
    if (!found) prov.reason = DATAMUNGE_ALGORITHMS_C45_NO_POSITIVE_GAIN;
    else {
      prov.reason = DATAMUNGE_ALGORITHMS_C45_SPLIT;
      if (record) out->candidates[best_candidate].selected = true;
      size_t* lo = datamunge_alloc((n ? n : 1) * sizeof(size_t));
      size_t* hi = datamunge_alloc((n ? n : 1) * sizeof(size_t));
      if (!lo || !hi) {
        datamunge_free(lo);
        datamunge_free(hi);
        return DATAMUNGE_NO_MEMORY;
      }
      size_t nlo = 0, nhi = 0;
      c45_partition(values, features->offsets, rows, n, best_feature, best_threshold, lo, &nlo, hi, &nhi);
      out->tree.nodes[id].leaf = false;
      out->tree.nodes[id].feature = best_feature;
      out->tree.nodes[id].threshold = best_threshold;
      const c45_work whi = {hi, nhi, work->depth + 1, id, false};
      const c45_work wlo = {lo, nlo, work->depth + 1, id, true};
      datamunge_status s = c45_push(stack, stack_count, stack_cap, whi);
      if (s != DATAMUNGE_OK) {
        datamunge_free(lo);
        return s;
      }
      DATAMUNGE_TRY(c45_push(stack, stack_count, stack_cap, wlo));
    }
  }
  if (record) {
    prov.candidate_count = out->candidates_size - prov.candidate_begin;
    DATAMUNGE_TRY(c45_grow((void**)&out->nodes, &caps[3], out->node_count, sizeof prov, out->node_count + 1));
    out->nodes[out->node_count++] = prov;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_c45_train_trace(const datamunge_algorithms_TreeFeatures* features, const double* values,
                                                      const int* labels, size_t label_count,
                                                      datamunge_algorithms_C45Options options, bool record,
                                                      datamunge_algorithms_C45Trace* out) {
  memset(out, 0, sizeof *out);
  if (features->rows != label_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_train: label count mismatch");
  const size_t dim = dt_dim(features), n = features->rows;
  for (size_t i = 0; i < n; ++i) {
    if (features->offsets[i + 1] - features->offsets[i] != dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_train: ragged features");
    for (size_t k = features->offsets[i]; k < features->offsets[i + 1]; ++k)
      if (!isfinite(values[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_train: nonfinite feature");
  }
  out->options = options;
  if (!n) return DATAMUNGE_OK;
  c45_scratch w;
  w.labels = datamunge_alloc(n * sizeof(int));
  w.values = datamunge_alloc(2 * n * sizeof(double));
  w.lo = datamunge_alloc(n * sizeof(size_t));
  w.hi = datamunge_alloc(n * sizeof(size_t));
  size_t* all = datamunge_alloc(n * sizeof(size_t));
  c45_work* stack = NULL;
  size_t stack_count = 0, stack_cap = 0, caps[4] = {0, 0, 0, 0};
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  if (w.labels && w.values && w.lo && w.hi && all) {
    for (size_t i = 0; i < n; ++i) all[i] = i;
    const c45_work root = {all, n, 0, -1, false};
    all = NULL;
    s = c45_push(&stack, &stack_count, &stack_cap, root);
  }
  while (s == DATAMUNGE_OK && stack_count) {
    c45_work work = stack[--stack_count];
    s = c45_node(features, values, labels, dim, record, out, &work, &stack, &stack_count, &stack_cap, caps, &w);
    datamunge_free(work.rows);
  }
  for (size_t i = 0; i < stack_count; ++i) datamunge_free(stack[i].rows);
  datamunge_free(stack);
  datamunge_free(all);
  datamunge_free(w.labels);
  datamunge_free(w.values);
  datamunge_free(w.lo);
  datamunge_free(w.hi);
  if (s != DATAMUNGE_OK) datamunge_algorithms_C45Trace_free(out);
  return s;
}

datamunge_status datamunge_algorithms_c45_predict(const dt_tree* tree, const double* x, size_t x_size, int* out) {
  int id = 0;
  for (size_t steps = 0; steps < tree->node_count; ++steps) {
    if (id < 0 || (size_t)id >= tree->node_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_predict: invalid node index");
    const dt_node* node = &tree->nodes[id];
    if (node->leaf) {
      *out = node->prediction;
      return DATAMUNGE_OK;
    }
    if (node->feature >= x_size || !isfinite(x[node->feature]) || !isfinite(node->threshold) || node->child_count != 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_predict: invalid continuous test/query");
    id = x[node->feature] <= node->threshold ? node->left : node->right;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "c45_predict: empty tree or cycle");
}
