/** @file xgboost_tree.c
 *  @brief Exact-gain XGBoost regression tree. */
#include <datamunge/stats/detail/xgboost_tree.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int is_leaf;
  size_t feature_index;
  double threshold;
  size_t left, right;
  double weight;
  double gain;  /* gain of the split at this node (0 for leaves) */
  double cover; /* sum of the hessians of the node's rows */
  size_t samples;
} Node;

struct datamunge_stats_XGBoostTree {
  Node* nodes;
  size_t count, capacity;
};

typedef datamunge_stats_XGBoostTreeOptions Options;

datamunge_status datamunge_stats_XGBoostTree_create(datamunge_stats_XGBoostTree** out) {
  datamunge_stats_XGBoostTree* t = (datamunge_stats_XGBoostTree*)datamunge_calloc(1, sizeof *t);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "XGBoostTree: out of memory");
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_stats_XGBoostTree_free(datamunge_stats_XGBoostTree* tree) {
  if (!tree) return;
  datamunge_free(tree->nodes);
  datamunge_free(tree);
}

datamunge_status datamunge_stats_XGBoostTree_clone(const datamunge_stats_XGBoostTree* tree,
                                                   datamunge_stats_XGBoostTree** out) {
  datamunge_stats_XGBoostTree* t = NULL;
  DATAMUNGE_TRY(datamunge_stats_XGBoostTree_create(&t));
  if (tree && tree->count) {
    t->nodes = (Node*)datamunge_alloc(tree->count * sizeof(Node));
    if (!t->nodes) {
      datamunge_free(t);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "XGBoostTree: out of memory");
    }
    memcpy(t->nodes, tree->nodes, tree->count * sizeof(Node));
    t->count = t->capacity = tree->count;
  }
  *out = t;
  return DATAMUNGE_OK;
}

size_t datamunge_stats_XGBoostTree_node_count(const datamunge_stats_XGBoostTree* tree) { return tree ? tree->count : 0; }

static double soft_threshold(double g, double alpha) {
  if (g > alpha) return g - alpha;
  if (g < -alpha) return g + alpha;
  return 0.0;
}

static double leaf_score(double G, double H, double lambda, double alpha) {
  const double s = soft_threshold(G, alpha);
  return (s * s) / (H + lambda);
}

static double leaf_weight(double G, double H, double lambda, double alpha) {
  return -soft_threshold(G, alpha) / (H + lambda);
}

/* std::clamp: min(max(v, lo), hi). */
static double clampd(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static int compare_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

typedef struct {
  datamunge_cmat_f64 X;
  const double* gradient;
  const double* hessian;
  const Options* o;
  const size_t* active;
  size_t active_count;
  datamunge_stats_XGBoostTree* tree;
  size_t* scratch_rows; /* n */
  double* values;       /* n */
} Fit;

#define XV(f, r, c) ((f)->X.data[(ptrdiff_t)(r) * (f)->X.row_stride + (ptrdiff_t)(c) * (f)->X.col_stride])

static int contains(const size_t* a, size_t n, size_t v) {
  for (size_t i = 0; i < n; ++i)
    if (a[i] == v) return 1;
  return 0;
}

static int interaction_allowed(const Options* o, size_t feature, const size_t* path, size_t path_size) {
  if (o->interaction_group_count == 0) return 1;
  if (path_size == 0) return 1;
  int in_any = 0;
  const size_t* g = o->interaction_columns;
  for (size_t k = 0; k < o->interaction_group_count; g += o->interaction_group_sizes[k], ++k) {
    const size_t gs = o->interaction_group_sizes[k];
    const int has = contains(g, gs, feature);
    in_any = in_any || has;
    if (!has) continue;
    int all = 1;
    for (size_t i = 0; i < path_size; ++i) all = all && contains(g, gs, path[i]);
    if (all) return 1;
  }
  /* A column in no group can only extend a path made of itself. */
  if (!in_any) {
    for (size_t i = 0; i < path_size; ++i)
      if (path[i] != feature) return 0;
    return 1;
  }
  return 0;
}

static datamunge_status push_node(datamunge_stats_XGBoostTree* t, const Node* node) {
  if (t->count == t->capacity) {
    const size_t cap = t->capacity ? 2 * t->capacity : 16;
    Node* grown = (Node*)datamunge_alloc(cap * sizeof(Node));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "XGBoostTree: out of memory");
    if (t->count) memcpy(grown, t->nodes, t->count * sizeof(Node));
    datamunge_free(t->nodes);
    t->nodes = grown;
    t->capacity = cap;
  }
  t->nodes[t->count++] = *node;
  return DATAMUNGE_OK;
}

/* Grows the subtree on rows[0..count) (reordered: left rows then right rows, each in order). */
static datamunge_status build_node(Fit* f, size_t* rows, size_t count, size_t depth, double lower, double upper,
                                   const size_t* path, size_t path_size, size_t* index_out) {
  const Options* o = f->o;
  double G = 0.0, H = 0.0;
  for (size_t i = 0; i < count; ++i) {
    G += f->gradient[rows[i]];
    H += f->hessian[rows[i]];
  }
  Node node;
  memset(&node, 0, sizeof node);
  node.is_leaf = 1;
  node.weight = clampd(leaf_weight(G, H, o->lambda, o->alpha), lower, upper);
  node.cover = H;
  node.samples = count;
  const size_t my_index = f->tree->count;
  DATAMUNGE_TRY(push_node(f->tree, &node));
  *index_out = my_index;

  if (depth >= o->max_depth || count < 2 * o->min_samples_leaf || H < 2.0 * o->min_child_weight) return DATAMUNGE_OK;

  const double parent_score = leaf_score(G, H, o->lambda, o->alpha);
  double best_gain = 0.0, best_threshold = 0.0, best_wl = 0.0, best_wr = 0.0;
  size_t best_feature = 0;
  int found = 0;

  for (size_t a = 0; a < f->active_count; ++a) {
    const size_t feature = f->active[a];
    if (!interaction_allowed(o, feature, path, path_size)) continue;
    const int direction = o->monotone_size == 0 ? 0 : o->monotone[feature];
    /* Distinct values in increasing order (NaN never forms a threshold). */
    size_t m = 0;
    for (size_t i = 0; i < count; ++i) {
      const double v = XV(f, rows[i], feature);
      if (!isnan(v)) f->values[m++] = v;
    }
    qsort(f->values, m, sizeof(double), compare_double);
    size_t unique = 0;
    for (size_t i = 0; i < m; ++i)
      if (unique == 0 || f->values[unique - 1] < f->values[i]) f->values[unique++] = f->values[i];
    if (unique < 2) continue;

    for (size_t v = 0; v + 1 < unique; ++v) {
      const double threshold = 0.5 * (f->values[v] + f->values[v + 1]);
      double G_L = 0.0, H_L = 0.0;
      size_t n_L = 0;
      for (size_t i = 0; i < count; ++i)
        if (XV(f, rows[i], feature) <= threshold) {
          G_L += f->gradient[rows[i]];
          H_L += f->hessian[rows[i]];
          ++n_L;
        }
      const size_t n_R = count - n_L;
      if (n_L < o->min_samples_leaf || n_R < o->min_samples_leaf) continue;
      if (H_L < o->min_child_weight || (H - H_L) < o->min_child_weight) continue;
      const double G_R = G - G_L, H_R = H - H_L;
      const double w_L = clampd(leaf_weight(G_L, H_L, o->lambda, o->alpha), lower, upper);
      const double w_R = clampd(leaf_weight(G_R, H_R, o->lambda, o->alpha), lower, upper);
      if ((direction > 0 && w_L > w_R) || (direction < 0 && w_L < w_R)) continue;
      const double gain =
          0.5 * (leaf_score(G_L, H_L, o->lambda, o->alpha) + leaf_score(G_R, H_R, o->lambda, o->alpha) - parent_score) -
          o->gamma;
      if (gain > best_gain + 1e-12) {
        best_gain = gain;
        best_feature = feature;
        best_threshold = threshold;
        best_wl = w_L, best_wr = w_R;
        found = 1;
      }
    }
  }
  if (!found) return DATAMUNGE_OK;

  /* Stable partition: left rows, then right rows. */
  size_t n_left = 0, n_right = 0;
  for (size_t i = 0; i < count; ++i) {
    if (XV(f, rows[i], best_feature) <= best_threshold)
      rows[n_left++] = rows[i];
    else
      f->scratch_rows[n_right++] = rows[i];
  }
  memcpy(rows + n_left, f->scratch_rows, n_right * sizeof(size_t));

  double left_lower = lower, left_upper = upper, right_lower = lower, right_upper = upper;
  const int best_direction = o->monotone_size == 0 ? 0 : o->monotone[best_feature];
  if (best_direction != 0) {
    const double mid = 0.5 * (best_wl + best_wr);
    if (best_direction > 0) {
      left_upper = mid < upper ? mid : upper;
      right_lower = lower < mid ? mid : lower;
    } else {
      left_lower = lower < mid ? mid : lower;
      right_upper = mid < upper ? mid : upper;
    }
  }
  size_t* child_path = (size_t*)datamunge_alloc((path_size + 1) * sizeof(size_t));
  if (!child_path) return datamunge_error(DATAMUNGE_NO_MEMORY, "XGBoostTree: out of memory");
  if (path_size) memcpy(child_path, path, path_size * sizeof(size_t));
  size_t child_size = path_size;
  if (!contains(path, path_size, best_feature)) child_path[child_size++] = best_feature;
  size_t left_index = 0, right_index = 0;
  datamunge_status s =
      build_node(f, rows, n_left, depth + 1, left_lower, left_upper, child_path, child_size, &left_index);
  if (s == DATAMUNGE_OK)
    s = build_node(f, rows + n_left, n_right, depth + 1, right_lower, right_upper, child_path, child_size, &right_index);
  datamunge_free(child_path);
  DATAMUNGE_TRY(s);

  Node* me = &f->tree->nodes[my_index];
  me->is_leaf = 0;
  me->feature_index = best_feature;
  me->threshold = best_threshold;
  me->left = left_index;
  me->right = right_index;
  me->gain = best_gain;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_XGBoostTree_fit(datamunge_stats_XGBoostTree* tree, datamunge_cmat_f64 X,
                                                 const double* gradient, size_t gradient_size, const double* hessian,
                                                 size_t hessian_size, const Options* o) {
  tree->count = 0;
  const size_t n = X.rows, p = X.cols;
  if (gradient_size < n || hessian_size < n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: gradient and hessian need one entry per row");
  size_t* active = (size_t*)datamunge_alloc(p * sizeof(size_t));
  size_t* rows = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  double* values = (double*)datamunge_alloc(n * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!active || !rows || !values) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "XGBoostTree: out of memory");
    goto done;
  }
  for (size_t j = 0; j < p; ++j) active[j] = j;
  size_t active_count = p;
  if (!(o->colsample_bytree >= 1.0 || p == 0)) {
    const double r = round(o->colsample_bytree * (double)p);
    const size_t k = r >= 1.0 ? (size_t)r : 1; /* max(1, k); a negative or NaN fraction gives 1 */
    datamunge_random_SplitMix64 rng;
    datamunge_random_SplitMix64_seed(&rng, o->seed);
    for (size_t i = 0; i < k; ++i) {
      const size_t j = i + (size_t)(datamunge_random_SplitMix64_next(&rng) % (p - i));
      const size_t t = active[i];
      active[i] = active[j];
      active[j] = t;
    }
    active_count = k;
    qsort(active, k, sizeof(size_t), compare_size);
  }
  for (size_t i = 0; i < n; ++i) rows[i] = i;
  if (o->monotone_size != 0 && o->monotone_size != p) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: monotone constraints need one entry per column");
    goto done;
  }
  {
    size_t total = 0;
    for (size_t g = 0; g < o->interaction_group_count; ++g) total += o->interaction_group_sizes[g];
    for (size_t i = 0; i < total; ++i)
      if (o->interaction_columns[i] >= p) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: interaction group column out of range");
        goto done;
      }
  }
  {
    Fit f = {X, gradient, hessian, o, active, active_count, tree, rows + n, values};
    size_t root = 0;
    s = build_node(&f, rows, n, 0, -INFINITY, INFINITY, NULL, 0, &root);
  }
done:
  if (s != DATAMUNGE_OK) tree->count = 0;
  datamunge_free(active);
  datamunge_free(rows);
  datamunge_free(values);
  return s;
}

datamunge_status datamunge_stats_XGBoostTree_predict(const datamunge_stats_XGBoostTree* tree, datamunge_cmat_f64 X,
                                                     double* out) {
  if (X.rows == 0) return DATAMUNGE_OK;
  if (!tree || tree->count == 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "XGBoostTree: predict before fit");
  for (size_t k = 0; k < tree->count; ++k)
    if (!tree->nodes[k].is_leaf && tree->nodes[k].feature_index >= X.cols)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: X has too few columns");
  for (size_t i = 0; i < X.rows; ++i) {
    size_t index = 0;
    while (!tree->nodes[index].is_leaf) {
      const Node* nd = &tree->nodes[index];
      index = X.data[(ptrdiff_t)i * X.row_stride + (ptrdiff_t)nd->feature_index * X.col_stride] <= nd->threshold
                  ? nd->left
                  : nd->right;
    }
    out[i] = tree->nodes[index].weight;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_XGBoostTree_feature_statistic(const datamunge_stats_XGBoostTree* tree, size_t p,
                                                               int kind, double* out) {
  if (kind < 0 || kind > 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: unknown feature statistic");
  const size_t count = tree ? tree->count : 0;
  for (size_t k = 0; k < count; ++k)
    if (!tree->nodes[k].is_leaf && tree->nodes[k].feature_index >= p)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "XGBoostTree: p must exceed every split feature");
  for (size_t j = 0; j < p; ++j) out[j] = 0.0;
  for (size_t k = 0; k < count; ++k) {
    const Node* nd = &tree->nodes[k];
    if (nd->is_leaf) continue;
    out[nd->feature_index] += kind == 0 ? nd->gain : (kind == 1 ? 1.0 : nd->cover);
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_XGBoostTree_tree_nodes(const datamunge_stats_XGBoostTree* tree, datamunge_stats_BinaryTreeNode* out) {
  const size_t count = tree ? tree->count : 0;
  for (size_t i = 0; i < count; ++i) out[i].depth = 0;
  for (size_t i = 0; i < count; ++i) {
    const Node* n = &tree->nodes[i];
    if (!n->is_leaf) {
      if (n->left < count) out[n->left].depth = out[i].depth + 1;
      if (n->right < count) out[n->right].depth = out[i].depth + 1;
    }
    datamunge_stats_BinaryTreeNode* b = &out[i];
    b->leaf = n->is_leaf;
    b->feature = n->feature_index;
    b->threshold = n->threshold;
    b->left = n->left;
    b->right = n->right;
    b->samples = n->samples;
    b->value = n->is_leaf ? n->weight : 0.0;
    b->impurity = n->gain;
    b->class_counts = NULL;
    b->class_count = 0;
  }
}
