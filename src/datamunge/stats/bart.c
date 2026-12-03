/** @file bart.c
 *  @brief Gaussian BART: cut grids, grow/prune Metropolis-Hastings, conjugate leaf draws and
 *         posterior predictions (bart.h).
 *
 *  Draws use datamunge_random_bernoulli / uniform_u64 / uniform01 / normal / gamma_variate over
 *  MT19937-64 instead of the <random> distributions. Trees are kept as id-sorted arrays of
 *  binary-heap nodes so that every traversal follows ascending node ids. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/random/variates.h>
#include <datamunge/stats/bart.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_stats_BARTOptions datamunge_stats_BARTOptions_default(void) {
  datamunge_stats_BARTOptions o = {40, 200, 300, 3, 6, 32, 0.95, 2, 2, 3, 0.9, 0, 0, 42};
  return o;
}

/** @brief A compact prediction node; left == 0 marks a leaf. */
typedef struct bt_draw_node {
  size_t left;        /**< Left child index within its tree, or 0. */
  size_t right;       /**< Right child index. */
  size_t feature;     /**< Split column. */
  double cut_or_mean; /**< Threshold or leaf mean. */
} bt_draw_node;

struct datamunge_stats_BART {
  size_t        features;   /**< Training predictor count. */
  size_t        trees;      /**< Trees per draw. */
  size_t        draws;      /**< Retained draws. */
  long double   center;     /**< Response midrange. */
  long double   scale;      /**< Response range, or one. */
  double*       noise_sd;   /**< Residual SD per draw. */
  double        acceptance; /**< Accepted fraction of structure updates. */
  bt_draw_node* nodes;      /**< All snapshot nodes. */
  size_t        node_count; /**< Used nodes. */
  size_t        node_cap;   /**< Allocated nodes. */
  size_t*       offsets;    /**< Start of tree t of draw d at [d * trees + t]. */
};

/** @brief std::midpoint for double, per the P0811R3 reference algorithm. */
static double bt_midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2, abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::midpoint for long double, per the P0811R3 reference algorithm. */
static long double bt_midpointl(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2, abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double bt_lerp(double a, double b, double t) {
  double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Ascending merge sort of @p v using @p tmp. */
static void bt_sort(double* v, double* tmp, size_t n) {
  size_t width, lo;
  for (width = 1; width < n; width *= 2) {
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof(double));
  }
}

/** @brief Narrows to a finite double. */
static datamunge_status bt_finite(long double value, double* out) {
  const long double max = DBL_MAX;
  if (!(value >= -max && value <= max)) return datamunge_error(DATAMUNGE_OVERFLOW, "BART: nonfinite calculation");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Validates a design against the expected feature count. */
static datamunge_status bt_design(datamunge_cmat_f64 x, size_t features) {
  size_t i, j;
  if (features == 0 || x.cols != features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BART: invalid predictor feature count");
  for (i = 0; i < x.rows; ++i)
    for (j = 0; j < x.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BART: predictors must be finite");
  return DATAMUNGE_OK;
}

/** @brief Training cut grid: cuts per feature and the bin of every training value. */
typedef struct bt_grid {
  size_t  p;      /**< Features. */
  double* cuts;   /**< p x limit thresholds (first count[j] used). */
  size_t* count;  /**< Cuts per feature. */
  size_t  limit;  /**< Row stride of cuts. */
  size_t* bins;   /**< n x p bins. */
} bt_grid;

/** @brief Builds the cut grids with stable split comparisons. */
static datamunge_status bt_training_grid(datamunge_cmat_f64 x, size_t limit, bt_grid* g) {
  const size_t n = x.rows, p = x.cols;
  double*      values;
  size_t       i, j, k;
  memset(g, 0, sizeof *g);
  g->p     = p;
  g->limit = limit < n ? limit : n; /* at most n - 1 cuts exist */
  g->cuts  = (double*)datamunge_alloc((p * g->limit + 1) * sizeof(double));
  g->count = (size_t*)datamunge_alloc((p + 1) * sizeof(size_t));
  g->bins  = (size_t*)datamunge_alloc((n * p + 1) * sizeof(size_t));
  values   = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  if (!g->cuts || !g->count || !g->bins || !values) {
    datamunge_free(values);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory");
  }
  for (j = 0; j < p; ++j) {
    size_t  size = 0, gaps, count;
    double* cuts = g->cuts + j * g->limit;
    for (i = 0; i < n; ++i) values[i] = datamunge_cmat_f64_get(x, i, j);
    bt_sort(values, values + n, n);
    for (i = 0; i < n; ++i)
      if (size == 0 || !(values[size - 1] == values[i])) values[size++] = values[i];
    gaps  = size - 1;
    count = gaps < limit ? gaps : limit;
    for (k = 0; k < count; ++k) {
      const size_t gap =
          count == 1 ? (gaps - 1) / 2 : (size_t)((long double)k * (long double)(gaps - 1) / (long double)(count - 1));
      const double mid = bt_midpoint(values[gap], values[gap + 1]);
      cuts[k]          = mid < values[gap + 1] ? mid : values[gap];
    }
    g->count[j] = count;
    for (i = 0; i < n; ++i) {
      const double v  = datamunge_cmat_f64_get(x, i, j);
      size_t       lo = 0, hi = count;
      while (lo < hi) {
        const size_t m = lo + (hi - lo) / 2;
        if (cuts[m] < v) lo = m + 1;
        else hi = m;
      }
      g->bins[i * p + j] = lo;
    }
  }
  datamunge_free(values);
  return DATAMUNGE_OK;
}

/** @brief Releases a grid. */
static void bt_grid_free(bt_grid* g) {
  datamunge_free(g->cuts);
  datamunge_free(g->count);
  datamunge_free(g->bins);
}

/** @brief Training node at a binary-heap id. */
typedef struct bt_node {
  size_t  id;                /**< Heap id (root 1). */
  size_t* rows;              /**< Training rows reaching the node. */
  size_t  nrows;             /**< Their number. */
  double  split_probability; /**< Depth prior, or 0 when no rule can split. */
  int     has_rule;          /**< Internal node. */
  size_t  feature;           /**< Rule feature. */
  size_t  cut;               /**< Rule cut index. */
  double  mean;              /**< Gibbs leaf value. */
} bt_node;

/** @brief Tree as an id-sorted node array. */
typedef struct bt_tree {
  bt_node* nodes; /**< Nodes by ascending id. */
  size_t   size;  /**< Live nodes. */
  size_t   cap;   /**< Allocated nodes. */
} bt_tree;

/** @brief Position of @p id (must exist). */
static size_t bt_find(const bt_tree* t, size_t id) {
  size_t lo = 0, hi = t->size;
  while (lo < hi) {
    const size_t m = lo + (hi - lo) / 2;
    if (t->nodes[m].id < id) lo = m + 1;
    else hi = m;
  }
  return lo;
}

/** @brief Inserts @p node keeping id order (capacity must suffice). */
static void bt_insert(bt_tree* t, const bt_node* node) {
  const size_t at = bt_find(t, node->id);
  memmove(t->nodes + at + 1, t->nodes + at, (t->size - at) * sizeof(bt_node));
  t->nodes[at] = *node;
  ++t->size;
}

/** @brief Removes and frees the node with @p id. */
static void bt_erase(bt_tree* t, size_t id) {
  const size_t at = bt_find(t, id);
  datamunge_free(t->nodes[at].rows);
  memmove(t->nodes + at, t->nodes + at + 1, (t->size - at - 1) * sizeof(bt_node));
  --t->size;
}

/** @brief Grows the node array for two more nodes. */
static datamunge_status bt_reserve(bt_tree* t) {
  if (t->size + 2 > t->cap) {
    const size_t cap  = 2 * t->cap + 2;
    bt_node*     grow = (bt_node*)datamunge_alloc(cap * sizeof(bt_node));
    if (!grow) return datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory");
    memcpy(grow, t->nodes, t->size * sizeof(bt_node));
    datamunge_free(t->nodes);
    t->nodes = grow;
    t->cap   = cap;
  }
  return DATAMUNGE_OK;
}

/** @brief Whether some rule (or, with @p rules, every rule) keeps min_leaf rows per child;
 *         rules are written as (feature, cut) pairs. */
static size_t bt_valid_rules(const bt_grid* g, const size_t* rows, size_t nrows, size_t min_leaf, int first_only,
                             size_t* histogram, size_t* rules) {
  size_t j, k, r, found = 0;
  if (nrows / 2 < min_leaf) return 0;
  for (j = 0; j < g->p; ++j) {
    const size_t count = g->count[j];
    size_t       left  = 0;
    if (count == 0) continue;
    for (k = 0; k <= count; ++k) histogram[k] = 0;
    for (r = 0; r < nrows; ++r) ++histogram[g->bins[rows[r] * g->p + j]];
    for (k = 0; k < count; ++k) {
      left += histogram[k];
      if (left >= min_leaf && nrows - left >= min_leaf) {
        if (rules) {
          rules[2 * found]     = j;
          rules[2 * found + 1] = k;
        }
        ++found;
        if (first_only) return found;
      }
    }
  }
  return found;
}

/** @brief Calibrated probability of a node being internal. */
static double bt_split_probability(const bt_grid* g, const size_t* rows, size_t nrows, size_t depth,
                                   const datamunge_stats_BARTOptions* o, size_t* histogram) {
  if (depth >= o->max_depth || bt_valid_rules(g, rows, nrows, o->min_leaf, 1, histogram, NULL) == 0) return 0;
  return o->split_base * pow(1. + (double)depth, -o->split_power);
}

/** @brief Conjugate Gaussian leaf log integral up to common constants. */
static long double bt_log_leaf(const size_t* rows, size_t nrows, const double* residual, double variance,
                               double leaf_var) {
  long double sum = 0, ratio, precision_factor;
  size_t      i;
  for (i = 0; i < nrows; ++i) sum += residual[rows[i]];
  ratio            = (long double)leaf_var / variance;
  precision_factor = 1 + (long double)nrows * ratio;
  return 0.5L * (sum * sum / variance * (ratio / precision_factor) - logl(precision_factor));
}

/** @brief Grow log acceptance ratio (a matched prune uses its negative). */
static long double bt_grow_log_ratio(const bt_node* parent, const bt_node* left, const bt_node* right, size_t leaves,
                                     size_t reverse_prunes, const double* residual, double variance,
                                     double leaf_var) {
  /* Uniform feasible-rule probabilities cancel between prior and proposal. */
  return logl((long double)leaves / (long double)reverse_prunes) + log(parent->split_probability) -
         log1p(-parent->split_probability) + log1p(-left->split_probability) + log1p(-right->split_probability) +
         bt_log_leaf(left->rows, left->nrows, residual, variance, leaf_var) +
         bt_log_leaf(right->rows, right->nrows, residual, variance, leaf_var) -
         bt_log_leaf(parent->rows, parent->nrows, residual, variance, leaf_var);
}

/** @brief Scratch shared by the structure updates. */
typedef struct bt_work {
  size_t* leaves;    /**< Leaf ids. */
  size_t* prunes;    /**< Prunable ids. */
  size_t* histogram; /**< limit + 1 counters. */
  size_t* rules;     /**< 2 x p x limit rule pairs. */
} bt_work;

/** @brief Grow or prune proposal with Metropolis-Hastings acceptance. */
static datamunge_status bt_update_structure(bt_tree* tree, const bt_grid* g, const double* residual, double variance,
                                            double leaf_var, const datamunge_stats_BARTOptions* o,
                                            datamunge_random_Source* src, bt_work* w, int* changed) {
  size_t      nl = 0, np = 0, i;
  int         grow = 0;
  uint64_t    pick = 0;
  double      u    = 0;
  long double ratio;
  *changed = 0;
  for (i = 0; i < tree->size; ++i) {
    const bt_node* node = &tree->nodes[i];
    if (!node->has_rule) w->leaves[nl++] = node->id;
    else if (!tree->nodes[bt_find(tree, 2 * node->id)].has_rule && !tree->nodes[bt_find(tree, 2 * node->id + 1)].has_rule)
      w->prunes[np++] = node->id;
  }
  DATAMUNGE_TRY(datamunge_random_bernoulli(src, 0.5, &grow));
  if (grow) {
    size_t   id, nrules, feature, cut, depth = 0, key, reverse_prunes, r;
    bt_node *parent, left, right;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, nl - 1, &pick));
    id     = w->leaves[pick];
    parent = &tree->nodes[bt_find(tree, id)];
    if (parent->split_probability == 0) return DATAMUNGE_OK;
    nrules = bt_valid_rules(g, parent->rows, parent->nrows, o->min_leaf, 0, w->histogram, w->rules);
    DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, nrules - 1, &pick));
    feature = w->rules[2 * pick];
    cut     = w->rules[2 * pick + 1];
    memset(&left, 0, sizeof left);
    memset(&right, 0, sizeof right);
    left.id    = 2 * id;
    right.id   = 2 * id + 1;
    left.rows  = (size_t*)datamunge_alloc((parent->nrows + 1) * sizeof(size_t));
    right.rows = (size_t*)datamunge_alloc((parent->nrows + 1) * sizeof(size_t));
    if (!left.rows || !right.rows) {
      datamunge_free(left.rows);
      datamunge_free(right.rows);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory");
    }
    for (r = 0; r < parent->nrows; ++r) {
      const size_t row = parent->rows[r];
      if (g->bins[row * g->p + feature] <= cut) left.rows[left.nrows++] = row;
      else right.rows[right.nrows++] = row;
    }
    for (key = id; key != 0; key /= 2) ++depth;
    left.split_probability  = bt_split_probability(g, left.rows, left.nrows, depth, o, w->histogram);
    right.split_probability = bt_split_probability(g, right.rows, right.nrows, depth, o, w->histogram);
    reverse_prunes          = np + 1 - (size_t)(id > 1 && !tree->nodes[bt_find(tree, id ^ 1)].has_rule);
    ratio = bt_grow_log_ratio(parent, &left, &right, nl, reverse_prunes, residual, variance, leaf_var);
    if (isnan(ratio)) {
      datamunge_free(left.rows);
      datamunge_free(right.rows);
      return datamunge_error(DATAMUNGE_OVERFLOW, "BART: invalid grow acceptance ratio");
    }
    {
      datamunge_status st = datamunge_random_uniform01(src, &u);
      if (st == DATAMUNGE_OK) st = bt_reserve(tree);
      if (st != DATAMUNGE_OK || log(u) >= ratio) {
        datamunge_free(left.rows);
        datamunge_free(right.rows);
        return st;
      }
    }
    parent           = &tree->nodes[bt_find(tree, id)]; /* the array may have moved */
    parent->has_rule = 1;
    parent->feature  = feature;
    parent->cut      = cut;
    bt_insert(tree, &left);
    bt_insert(tree, &right);
    *changed = 1;
    return DATAMUNGE_OK;
  }
  if (np == 0) return DATAMUNGE_OK;
  {
    size_t   id;
    bt_node* parent;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, np - 1, &pick));
    id     = w->prunes[pick];
    parent = &tree->nodes[bt_find(tree, id)];
    ratio  = -bt_grow_log_ratio(parent, &tree->nodes[bt_find(tree, 2 * id)], &tree->nodes[bt_find(tree, 2 * id + 1)],
                                nl - 1, np, residual, variance, leaf_var);
    if (isnan(ratio)) return datamunge_error(DATAMUNGE_OVERFLOW, "BART: invalid prune acceptance ratio");
    DATAMUNGE_TRY(datamunge_random_uniform01(src, &u));
    if (log(u) >= ratio) return DATAMUNGE_OK;
    parent->has_rule = 0;
    bt_erase(tree, 2 * id);
    bt_erase(tree, 2 * id + 1);
    *changed = 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Appends a preorder snapshot of the subtree at @p id; returns its index within the tree. */
static size_t bt_snapshot(datamunge_stats_BART* b, const bt_tree* t, const bt_grid* g, size_t id, size_t base) {
  const size_t   index = b->node_count++ - base;
  const bt_node* node  = &t->nodes[bt_find(t, id)];
  bt_draw_node   d     = {0, 0, 0, 0};
  if (node->has_rule) {
    d.left        = bt_snapshot(b, t, g, 2 * id, base);
    d.right       = bt_snapshot(b, t, g, 2 * id + 1, base);
    d.feature     = node->feature;
    d.cut_or_mean = g->cuts[node->feature * g->limit + node->cut];
  } else
    d.cut_or_mean = node->mean;
  b->nodes[base + index] = d;
  return index;
}

/** @brief Releases all nodes of @p trees. */
static void bt_trees_free(bt_tree* trees, size_t count) {
  size_t t, i;
  if (!trees) return;
  for (t = 0; t < count; ++t) {
    for (i = 0; i < trees[t].size; ++i) datamunge_free(trees[t].nodes[i].rows);
    datamunge_free(trees[t].nodes);
  }
  datamunge_free(trees);
}

/** @brief Validates the options. */
static datamunge_status bt_options(const datamunge_stats_BARTOptions* o) {
  if (o->num_trees == 0 || o->draws == 0 || o->min_leaf == 0 || o->max_depth > 12 || o->max_cutpoints == 0 ||
      o->warmup > SIZE_MAX - o->draws || !(o->split_base > 0 && o->split_base < 1) || !(o->split_power >= 0) ||
      !isfinite(o->split_power) || !(o->leaf_shrinkage > 0) || !isfinite(o->leaf_shrinkage) ||
      !(o->noise_prior_df > 0) || !isfinite(o->noise_prior_df) ||
      !(o->noise_prior_quantile > 0 && o->noise_prior_quantile < 1) ||
      (o->has_fixed_noise_sd && (!isfinite(o->fixed_noise_sd) || o->fixed_noise_sd <= 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BART: invalid sampler or prior options");
  return DATAMUNGE_OK;
}

void datamunge_stats_BART_free(datamunge_stats_BART* bart) {
  if (!bart) return;
  datamunge_free(bart->noise_sd);
  datamunge_free(bart->nodes);
  datamunge_free(bart->offsets);
  datamunge_free(bart);
}

datamunge_status datamunge_stats_BART_fit(datamunge_cmat_f64 x, const double* y, size_t n,
                                          const datamunge_stats_BARTOptions* o, datamunge_stats_BART** out) {
  datamunge_stats_BART*              b = NULL;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            src;
  bt_grid                            grid;
  bt_work                            w;
  bt_tree*                           trees = NULL;
  double *                           scaled = NULL, *total, *residual, sample_variance = 0, leaf_var = 0, variance,
         noise_scale = 0, lo, hi;
  long double      mean = 0, leaf_sd, accepted = 0;
  size_t           i, t, iter, sweeps, retained = 0, depth_cap;
  datamunge_status st = DATAMUNGE_OK;

  DATAMUNGE_TRY(bt_options(o));
  DATAMUNGE_TRY(bt_design(x, x.cols));
  {
    int bad = x.rows < 2 || n != x.rows;
    for (i = 0; i < n && !bad; ++i) bad = !isfinite(y[i]);
    if (bad)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "BART: training response must be finite and match the predictor rows");
  }
  memset(&grid, 0, sizeof grid);
  memset(&w, 0, sizeof w);
#define BT_TRY(expr)                                                                                                 \
  do {                                                                                                               \
    st = (expr);                                                                                                     \
    if (st != DATAMUNGE_OK) goto fail;                                                                               \
  } while (0)
#define BT_NOMEM() BT_TRY(datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory"))
  b = (datamunge_stats_BART*)datamunge_alloc(sizeof *b);
  if (!b) return datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory");
  memset(b, 0, sizeof *b);
  b->features = x.cols;
  b->trees    = o->num_trees;
  /* minmax_element: first smallest and last largest. */
  lo = hi = y[0];
  for (i = 1; i < n; ++i) {
    if (y[i] < lo) lo = y[i];
    if (!(y[i] < hi)) hi = y[i];
  }
  b->center = bt_midpointl((long double)lo, (long double)hi);
  b->scale  = lo == hi ? 1.L : (long double)hi - lo;
  if (!isfinite(b->scale)) BT_TRY(datamunge_error(DATAMUNGE_OVERFLOW, "BART: response range overflows"));
  scaled = (double*)datamunge_alloc(3 * n * sizeof(double));
  if (!scaled) BT_NOMEM();
  total    = scaled + n;
  residual = total + n;
  for (i = 0; i < n; ++i) {
    scaled[i] = (double)((y[i] - b->center) / b->scale);
    mean += (long double)scaled[i] / (long double)n;
    total[i] = residual[i] = 0.0;
  }
  for (i = 0; i < n; ++i)
    sample_variance = (double)(sample_variance + (scaled[i] - mean) * (scaled[i] - mean) / (long double)(n - 1));
  if (sample_variance == 0) sample_variance = 0.01;

  leaf_sd = 0.5L / o->leaf_shrinkage / sqrtl((long double)o->num_trees);
  BT_TRY(bt_finite(leaf_sd * leaf_sd, &leaf_var));
  if (!(leaf_var > 0)) BT_TRY(datamunge_error(DATAMUNGE_OVERFLOW, "BART: invalid scaled leaf variance"));
  variance = sample_variance;
  if (o->has_fixed_noise_sd) {
    const long double sd = o->fixed_noise_sd / b->scale;
    BT_TRY(bt_finite(sd * sd, &variance));
  } else {
    double q = 0;
    BT_TRY(datamunge_random_chi_squared_quantile(1 - o->noise_prior_quantile, o->noise_prior_df, &q));
    noise_scale = 0.5 * sample_variance * q;
  }
  if (!(variance > 0) || (!o->has_fixed_noise_sd && (!(noise_scale > 0) || !isfinite(noise_scale))))
    BT_TRY(datamunge_error(DATAMUNGE_OVERFLOW, "BART: invalid scaled noise prior"));

  BT_TRY(bt_training_grid(x, o->max_cutpoints, &grid));
  depth_cap   = (size_t)1 << (o->max_depth + 1);
  w.leaves    = (size_t*)datamunge_alloc(2 * depth_cap * sizeof(size_t));
  w.histogram = (size_t*)datamunge_alloc((grid.limit + 2) * sizeof(size_t));
  w.rules     = (size_t*)datamunge_alloc((2 * x.cols * grid.limit + 2) * sizeof(size_t));
  trees       = (bt_tree*)datamunge_alloc(o->num_trees * sizeof(bt_tree));
  if (!w.leaves || !w.histogram || !w.rules || !trees) BT_NOMEM();
  w.prunes = w.leaves + depth_cap;
  memset(trees, 0, o->num_trees * sizeof(bt_tree));
  {
    bt_node root;
    memset(&root, 0, sizeof root);
    root.id    = 1;
    root.nrows = n;
    for (t = 0; t < o->num_trees; ++t) {
      trees[t].nodes = (bt_node*)datamunge_alloc(4 * sizeof(bt_node));
      root.rows      = (size_t*)datamunge_alloc(n * sizeof(size_t));
      if (!trees[t].nodes || !root.rows) {
        datamunge_free(root.rows);
        BT_NOMEM();
      }
      trees[t].cap = 4;
      for (i = 0; i < n; ++i) root.rows[i] = i;
      if (t == 0) root.split_probability = bt_split_probability(&grid, root.rows, n, 0, o, w.histogram);
      bt_insert(&trees[t], &root);
    }
  }
  sweeps      = o->warmup + o->draws;
  b->noise_sd = (double*)datamunge_alloc(o->draws * sizeof(double));
  b->offsets  = (size_t*)datamunge_alloc(o->draws * o->num_trees * sizeof(size_t));
  if (!b->noise_sd || !b->offsets) BT_NOMEM();
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  src = datamunge_random_MersenneTwister64_source(&engine);
  for (iter = 0; iter < sweeps; ++iter) {
    for (t = 0; t < o->num_trees; ++t) {
      bt_tree* tree    = &trees[t];
      int      changed = 0;
      size_t   k, r;
      for (k = 0; k < tree->size; ++k) {
        const bt_node* node = &tree->nodes[k];
        if (node->has_rule) continue;
        for (r = 0; r < node->nrows; ++r) {
          const size_t row = node->rows[r];
          residual[row]    = scaled[row] - total[row] + node->mean;
        }
      }
      BT_TRY(bt_update_structure(tree, &grid, residual, variance, leaf_var, o, &src, &w, &changed));
      accepted += changed;
      for (k = 0; k < tree->size; ++k) {
        bt_node*          node = &tree->nodes[k];
        long double       sum  = 0, denominator, fitted, sd;
        double            z    = 0;
        if (node->has_rule) continue;
        for (r = 0; r < node->nrows; ++r) sum += residual[node->rows[r]];
        denominator = variance + (long double)node->nrows * (long double)leaf_var;
        fitted      = sum * leaf_var / denominator;
        sd          = sqrtl((long double)variance * leaf_var / denominator);
        BT_TRY(datamunge_random_normal(&src, &z));
        BT_TRY(bt_finite(fitted + sd * z, &node->mean));
        for (r = 0; r < node->nrows; ++r) {
          const size_t row = node->rows[r];
          total[row]       = scaled[row] - residual[row] + node->mean;
        }
      }
    }
    if (!o->has_fixed_noise_sd) {
      long double rss   = 0;
      double      gamma = 0;
      for (i = 0; i < n; ++i) {
        const long double error = scaled[i] - total[i];
        rss += error * error;
      }
      BT_TRY(datamunge_random_gamma_variate(&src, 0.5 * o->noise_prior_df + 0.5 * (double)n, 1.0, &gamma));
      BT_TRY(bt_finite((noise_scale + rss / 2) / gamma, &variance));
      if (!(variance > 0)) BT_TRY(datamunge_error(DATAMUNGE_OVERFLOW, "BART: nonpositive sampled noise variance"));
    }
    if (iter >= o->warmup) {
      size_t needed = b->node_count;
      for (t = 0; t < o->num_trees; ++t) needed += trees[t].size;
      if (needed > b->node_cap) {
        size_t        cap  = b->node_cap ? 2 * b->node_cap : 64;
        bt_draw_node* grow;
        while (cap < needed) cap *= 2;
        grow = (bt_draw_node*)datamunge_alloc(cap * sizeof(bt_draw_node));
        if (!grow) BT_NOMEM();
        if (b->node_count) memcpy(grow, b->nodes, b->node_count * sizeof(bt_draw_node));
        datamunge_free(b->nodes);
        b->nodes    = grow;
        b->node_cap = cap;
      }
      for (t = 0; t < o->num_trees; ++t) {
        const size_t base                       = b->node_count;
        b->offsets[retained * o->num_trees + t] = base;
        bt_snapshot(b, &trees[t], &grid, 1, base);
      }
      if (o->has_fixed_noise_sd) b->noise_sd[retained] = o->fixed_noise_sd;
      else BT_TRY(bt_finite(b->scale * sqrt(variance), &b->noise_sd[retained]));
      b->draws = ++retained;
    }
  }
  b->acceptance = (double)(accepted / (long double)sweeps / (long double)o->num_trees);
#undef BT_TRY
#undef BT_NOMEM
fail:
  datamunge_free(scaled);
  bt_grid_free(&grid);
  datamunge_free(w.leaves);
  datamunge_free(w.histogram);
  datamunge_free(w.rules);
  bt_trees_free(trees, o->num_trees);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_BART_free(b);
    return st;
  }
  *out = b;
  return DATAMUNGE_OK;
}

size_t datamunge_stats_BART_features(const datamunge_stats_BART* bart) { return bart->features; }
size_t datamunge_stats_BART_draws(const datamunge_stats_BART* bart) { return bart->draws; }
size_t datamunge_stats_BART_trees(const datamunge_stats_BART* bart) { return bart->trees; }
const double* datamunge_stats_BART_noise_sd_draws(const datamunge_stats_BART* bart) { return bart->noise_sd; }
double datamunge_stats_BART_structure_acceptance_rate(const datamunge_stats_BART* bart) { return bart->acceptance; }

/** @brief Sum of the leaf means one draw assigns to query row @p row. */
static long double bt_forest(const datamunge_stats_BART* b, size_t draw, datamunge_cmat_f64 x, size_t row) {
  long double value = 0;
  size_t      t;
  for (t = 0; t < b->trees; ++t) {
    const bt_draw_node* tree  = b->nodes + b->offsets[draw * b->trees + t];
    size_t              index = 0;
    while (tree[index].left != 0) {
      const bt_draw_node* node = &tree[index];
      index = datamunge_cmat_f64_get(x, row, node->feature) <= node->cut_or_mean ? node->left : node->right;
    }
    value += tree[index].cut_or_mean;
  }
  return value;
}

datamunge_status datamunge_stats_BART_predict(const datamunge_stats_BART* b, datamunge_cmat_f64 x, double* out) {
  size_t i, d;
  DATAMUNGE_TRY(bt_design(x, b->features));
  for (i = 0; i < x.rows; ++i) {
    long double total = 0;
    for (d = 0; d < b->draws; ++d) total += bt_forest(b, d, x, i);
    DATAMUNGE_TRY(bt_finite(b->center + b->scale * (total / (long double)b->draws), &out[i]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_BART_posterior_draws(const datamunge_stats_BART* b, datamunge_cmat_f64 x,
                                                      double* out) {
  size_t i, d;
  DATAMUNGE_TRY(bt_design(x, b->features));
  if (x.rows > (size_t)PTRDIFF_MAX / sizeof(double) / b->draws)
    return datamunge_error(DATAMUNGE_OVERFLOW, "BART: prediction draw matrix too large");
  if (!out) return DATAMUNGE_OK;
  for (d = 0; d < b->draws; ++d)
    for (i = 0; i < x.rows; ++i) DATAMUNGE_TRY(bt_finite(b->center + b->scale * bt_forest(b, d, x, i), &out[d * x.rows + i]));
  return DATAMUNGE_OK;
}

/** @brief Interpolated type-7 quantile of sorted draws. */
static double bt_quantile(const double* values, size_t size, double p) {
  const double index = (double)(size - 1) * p;
  const size_t lo    = (size_t)index;
  return bt_lerp(values[lo], values[lo + 1 < size - 1 ? lo + 1 : size - 1], index - (double)lo);
}

datamunge_status datamunge_stats_BART_predict_interval(const datamunge_stats_BART* b, datamunge_cmat_f64 x,
                                                       double level, datamunge_stats_BARTPredictionTarget target,
                                                       uint64_t seed, double* mean, double* lower, double* upper) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            src;
  double *                           sampled, tail;
  size_t                             i, d;
  datamunge_status                   st = DATAMUNGE_OK;
  DATAMUNGE_TRY(bt_design(x, b->features));
  if (!(level > 0 && level < 1) ||
      (target != DATAMUNGE_STATS_BART_MEAN_RESPONSE && target != DATAMUNGE_STATS_BART_NEW_OBSERVATION))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BART: invalid interval probability or target");
  sampled = (double*)datamunge_alloc(2 * b->draws * sizeof(double));
  if (!sampled) return datamunge_error(DATAMUNGE_NO_MEMORY, "BART: out of memory");
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  src  = datamunge_random_MersenneTwister64_source(&engine);
  tail = (1 - level) / 2;
  for (i = 0; i < x.rows && st == DATAMUNGE_OK; ++i) {
    long double total = 0;
    for (d = 0; d < b->draws && st == DATAMUNGE_OK; ++d) {
      const long double latent = bt_forest(b, d, x, i);
      long double       noise  = 0.L;
      total += latent;
      if (target == DATAMUNGE_STATS_BART_NEW_OBSERVATION) {
        double z = 0;
        st       = datamunge_random_normal(&src, &z);
        noise    = (long double)b->noise_sd[d] * z;
      }
      if (st == DATAMUNGE_OK) st = bt_finite(b->center + b->scale * latent + noise, &sampled[d]);
    }
    if (st == DATAMUNGE_OK) st = bt_finite(b->center + b->scale * (total / (long double)b->draws), &mean[i]);
    if (st != DATAMUNGE_OK) break;
    bt_sort(sampled, sampled + b->draws, b->draws);
    lower[i] = bt_quantile(sampled, b->draws, tail);
    upper[i] = bt_quantile(sampled, b->draws, 1 - tail);
  }
  datamunge_free(sampled);
  return st;
}

void datamunge_stats_BART_tree_leaf_counts(const datamunge_stats_BART* b, size_t* out) {
  size_t d, t;
  for (d = 0; d < b->draws; ++d)
    for (t = 0; t < b->trees; ++t) {
      const size_t start = b->offsets[d * b->trees + t];
      const size_t end   = d * b->trees + t + 1 < b->draws * b->trees ? b->offsets[d * b->trees + t + 1] : b->node_count;
      size_t       k, leaves = 0;
      for (k = start; k < end; ++k) leaves += b->nodes[k].left == 0;
      out[d * b->trees + t] = leaves;
    }
}

void datamunge_stats_BART_variable_split_counts(const datamunge_stats_BART* b, double* out) {
  size_t d, k;
  for (d = 0; d < b->draws * b->features; ++d) out[d] = 0.0;
  for (d = 0; d < b->draws; ++d) {
    const size_t start = b->offsets[d * b->trees];
    const size_t end   = d + 1 < b->draws ? b->offsets[(d + 1) * b->trees] : b->node_count;
    for (k = start; k < end; ++k)
      if (b->nodes[k].left != 0) out[d * b->features + b->nodes[k].feature] += 1;
  }
}
