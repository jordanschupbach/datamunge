/** @file random_forest_classifier.c
 *  @brief Bagging, voting and out-of-bag statistics for classification trees.
 */
#include <datamunge/stats/random_forest_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/palette.h>

#include "detail/forest_sampling.h"

#include <math.h>
#include <string.h>

/** @brief Short name for the native forest. */
typedef datamunge_stats_RandomForestClassifier Model;
/** @brief Short name for forest controls. */
typedef datamunge_stats_RandomForestClassifierOptions Options;
/** @brief Short name for a numeric classification tree. */
typedef datamunge_stats_DecisionTreeClassifier Tree;
/** @brief Short name for a sampled bag design. */
typedef datamunge_stats_RandomForestClassifierBag Bag;

/** @brief Owns one learner and the index maps used for voting. */
typedef struct Learner {
  Tree* tree;                    /**< Fitted tree. */
  const datamunge_stats_BinaryTreeNode* nodes; /**< Nodes borrowed from the fitted tree. */
  size_t* columns;                /**< Local-to-global feature map; NULL means identity. */
  size_t* importance;             /**< Global-to-local importance map, or NULL for identity. */
  size_t* classes;                /**< Local-to-global class map. */
  size_t* node_votes;             /**< Global majority label cached at each node. */
  size_t n_classes;               /**< Classes represented in this learner. */
  size_t n_columns;               /**< Number of local columns. */
  uint64_t seed;                  /**< Feature sampling seed of the successful attempt. */
} Learner;

/** @brief Owns the fitted trees, native training data and diagnostic summaries. */
struct datamunge_stats_RandomForestClassifier {
  Learner* trees;         /**< Tree-order storage. */
  size_t count;           /**< Fitted tree count. */
  size_t n;               /**< Complete training rows. */
  size_t p;               /**< Global predictors. */
  size_t k;               /**< Global classes. */
  size_t max_features;    /**< Split feature limit. */
  double* x;              /**< Packed training design in row order. */
  size_t* y;              /**< True encoded labels. */
  size_t* fitted;         /**< Full-forest encoded labels. */
  int32_t* bags;          /**< Draw counts indexed by tree then observation. */
  size_t* leaves;         /**< Terminal indices indexed by tree then observation. */
  double* oob_votes;      /**< Vote counts indexed by observation then class. */
  size_t* oob_class;      /**< OOB majority labels, or SIZE_MAX for rows without votes. */
  int32_t* oob_count;     /**< OOB tree count per observation. */
  double* oob_path;       /**< Cumulative OOB accuracy in tree order. */
  double* oob_tree;       /**< Individual tree OOB accuracy. */
  double* oob_error;      /**< Class-specific OOB error indexed by class then tree. */
  double accuracy;        /**< Resubstitution accuracy. */
  double oob_accuracy;    /**< Final OOB accuracy. */
};

/** @brief Positive quiet NaN used for unavailable metrics. */
static double missing(void) { return copysign(NAN, 1.0); }

/** @brief Reports unavailable workspace. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "RandomForestClassifier: out of memory");
}

/** @brief Reports an unrepresentable allocation shape. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RandomForestClassifier: dimensions are too large");
}

/** @brief Finds the first maximum count in a nonempty row. */
static size_t majority(const double* counts, size_t k) {
  size_t best = 0;
  for (size_t c = 1; c < k; ++c)
    if (counts[c] > counts[best]) best = c;
  return best;
}

/** @brief Traverses a tree while projecting a global predictor row onto its columns.
 *  The optional replacement is used by permutation importance.
 */
static size_t leaf_at(const Learner* tree, const double* row, ptrdiff_t stride, size_t replaced, double replacement) {
  size_t index = 0;
  while (!tree->nodes[index].leaf) {
    const datamunge_stats_BinaryTreeNode* node = &tree->nodes[index];
    const size_t f = tree->columns ? tree->columns[node->feature] : node->feature;
    const double value = f == replaced ? replacement : row[(ptrdiff_t)f * stride];
    index = value <= node->threshold ? node->left : node->right;
  }
  return index;
}

datamunge_stats_RandomForestClassifierOptions datamunge_stats_RandomForestClassifierOptions_default(void) {
  return (Options){.n_trees = 100, .max_depth = 10, .min_samples_split = 2, .min_samples_leaf = 1,
                   .criterion = DATAMUNGE_STATS_SPLIT_GINI, .bootstrap = true, .sample_fraction = 1.0, .seed = 42};
}

datamunge_status datamunge_stats_RandomForestClassifierOptions_check(
    const datamunge_stats_RandomForestClassifierOptions* options) {
  if (!options) return DATAMUNGE_OK;
  if (!options->n_trees)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: n_trees must be at least 1");
  if (options->sample_fraction <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: sample_fraction must be positive");
  return DATAMUNGE_OK;
}

/** @brief Builds a packed numeric bag and re-encodes its represented classes in global order. */
static Bag numeric_bag(const Model* m, const size_t* sample, size_t size, double* x, size_t* y,
    size_t* classes, size_t* local) {
  for (size_t c = 0; c < m->k; ++c) local[c] = SIZE_MAX;
  for (size_t i = 0; i < size; ++i) local[m->y[sample[i]]] = 0;
  size_t k = 0;
  for (size_t c = 0; c < m->k; ++c) {
    if (local[c] == SIZE_MAX) continue;
    local[c] = k;
    classes[k++] = c;
  }
  for (size_t i = 0; i < size; ++i) {
    const size_t r = sample[i];
    memcpy(x + i * m->p, m->x + r * m->p, m->p * sizeof *x);
    y[i] = local[m->y[r]];
  }
  return (Bag){.x = datamunge_cmat_f64_of(x, size, m->p), .y = datamunge_cvec_sz_of(y, size),
               .classes = datamunge_cvec_sz_of(classes, k)};
}

/** @brief Checks optional map views while the resolved bag is still borrowed. */
static datamunge_status check_bag(const Model* m, const Bag* bag, int adapted) {
  if ((bag->classes.size && !bag->classes.data) ||
      (adapted && (bag->columns.size != bag->x.cols || (bag->columns.size && !bag->columns.data) ||
                   bag->importance.size != m->p || (m->p && !bag->importance.data))))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "RandomForestClassifier: incompatible bag maps");
  for (size_t c = 0; c < bag->classes.size; ++c) {
    const size_t label = datamunge_cvec_sz_get(bag->classes, c);
    if (label >= m->k)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "RandomForestClassifier: invalid bag class index");
  }
  return DATAMUNGE_OK;
}

/** @brief Retains the successful bag's class and feature maps for full-design prediction. */
static datamunge_status retain_bag(const Model* m, Learner* tree, const Bag* bag, int adapted) {
  tree->n_classes = bag->classes.size;
  tree->n_columns = bag->x.cols;
  const datamunge_stats_DecisionTreeClassifierView fit = datamunge_stats_DecisionTreeClassifier_view(tree->tree);
  tree->nodes = fit.nodes;
  tree->classes = datamunge_calloc(tree->n_classes, sizeof *tree->classes);
  tree->node_votes = datamunge_calloc(fit.node_count, sizeof *tree->node_votes);
  if (!tree->classes || !tree->node_votes) return no_memory();
  for (size_t c = 0; c < tree->n_classes; ++c) tree->classes[c] = datamunge_cvec_sz_get(bag->classes, c);
  for (size_t i = 0; i < fit.node_count; ++i) tree->node_votes[i] = tree->classes[(size_t)tree->nodes[i].value];
  if (!adapted) return DATAMUNGE_OK;
  tree->columns = datamunge_calloc(tree->n_columns, sizeof *tree->columns);
  tree->importance = datamunge_calloc(m->p, sizeof *tree->importance);
  if (!tree->columns || !tree->importance) return no_memory();
  for (size_t j = 0; j < tree->n_columns; ++j) {
    const size_t column = datamunge_cvec_sz_get(bag->columns, j);
    if (column >= m->p) {
      if (bag->feature_names) {
        const datamunge_text name = bag->feature_names[j];
        const int width = name.size > INT32_MAX ? INT32_MAX : (int)name.size;
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "RandomForestClassifier: tree predictor '%.*s' is not a forest predictor",
            width, name.data ? name.data : "");
      }
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "RandomForestClassifier: invalid bag predictor index");
    }
    tree->columns[j] = column;
  }
  for (size_t j = 0; j < m->p; ++j) {
    const size_t local = datamunge_cvec_sz_get(bag->importance, j);
    if (local != SIZE_MAX && local >= tree->n_columns)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "RandomForestClassifier: invalid importance map");
    tree->importance[j] = local;
  }
  return DATAMUNGE_OK;
}

/** @brief Grows the forest, advancing the sampling stream after each failed bag. */
static datamunge_status train_trees(Model* m, Options options, size_t size,
    datamunge_stats_RandomForestClassifierBagFn resolve, void* user) {
  size_t* sample = datamunge_calloc(size, sizeof *sample);
  size_t* pool = options.bootstrap ? NULL : datamunge_calloc(m->n, sizeof *pool);
  double* x = resolve ? NULL : datamunge_calloc(size * m->p, sizeof *x);
  size_t* y = resolve ? NULL : datamunge_calloc(size, sizeof *y);
  size_t* classes = resolve ? NULL : datamunge_calloc(2 * m->k, sizeof *classes);
  datamunge_status status = DATAMUNGE_OK;
  if (!sample || (!options.bootstrap && !pool) || (!resolve && (!x || !y || !classes))) {
    status = no_memory();
    goto done;
  }
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, options.seed);
  datamunge_stats_DecisionTreeClassifierOptions tree = datamunge_stats_DecisionTreeClassifierOptions_default();
  tree.max_depth = options.max_depth;
  tree.min_samples_split = options.min_samples_split;
  tree.min_samples_leaf = options.min_samples_leaf;
  tree.criterion = options.criterion;
  tree.max_features = m->max_features;
  for (size_t t = 0; t < m->count; ++t) {
    Learner* current = &m->trees[t];
    for (size_t attempt = 0; attempt < 25; ++attempt) {
      datamunge_stats_detail_draw_bag(sample, pool, m->n, size, &rng);
      tree.random_seed = options.seed * UINT64_C(1000003) + (uint64_t)t * UINT64_C(7919) + (uint64_t)attempt + 1;
      Bag bag = {0};
      if (resolve) status = resolve(user, t, datamunge_cvec_sz_of(sample, size), &bag);
      else {
        bag = numeric_bag(m, sample, size, x, y, classes, classes + m->k);
        status = DATAMUNGE_OK;
      }
      if (status == DATAMUNGE_INVALID_ARGUMENT) continue;
      if (status != DATAMUNGE_OK) goto done;
      status = check_bag(m, &bag, resolve != NULL);
      if (status != DATAMUNGE_OK) goto done;
      status = datamunge_stats_DecisionTreeClassifier_create(bag.x, bag.y, bag.classes.size, &tree, &current->tree);
      if (status == DATAMUNGE_INVALID_ARGUMENT) continue;
      if (status != DATAMUNGE_OK) goto done;
      status = retain_bag(m, current, &bag, resolve != NULL);
      if (status != DATAMUNGE_OK) goto done;
      current->seed = tree.random_seed;
      for (size_t i = 0; i < size; ++i) ++m->bags[t * m->n + sample[i]];
      break;
    }
    if (!current->tree) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
          "RandomForestClassifier: could not draw a bootstrap sample containing at least 2 classes after repeated attempts");
      goto done;
    }
  }
done:
  datamunge_free(classes);
  datamunge_free(y);
  datamunge_free(x);
  datamunge_free(pool);
  datamunge_free(sample);
  return status;
}

/** @brief Caches each leaf and accumulates full and out-of-bag diagnostics in tree order. */
static datamunge_status summarize(Model* m) {
  const size_t n = m->n, k = m->k;
  double* votes = datamunge_calloc(n * k, sizeof *votes);
  size_t* class_counts = datamunge_calloc(2 * k, sizeof *class_counts);
  unsigned char* right = datamunge_calloc(n, sizeof *right);
  if (!votes || !class_counts || !right) {
    datamunge_free(right);
    datamunge_free(class_counts);
    datamunge_free(votes);
    return no_memory();
  }
  size_t* seen_class = class_counts;
  size_t* right_class = class_counts + k;
  size_t n_seen = 0, n_right = 0;
  for (size_t t = 0; t < m->count; ++t) {
    const Learner* tree = &m->trees[t];
    const size_t start = t * n;
    size_t tree_seen = 0, tree_right = 0;
    for (size_t i = 0; i < n; ++i) {
      const size_t leaf = leaf_at(tree, m->x + i * m->p, 1, SIZE_MAX, 0.0);
      const size_t vote = tree->node_votes[leaf];
      m->leaves[start + i] = leaf;
      votes[i * k + vote] += 1.0;
      if (m->bags[start + i]) continue;
      const size_t actual = m->y[i];
      ++tree_seen;
      tree_right += vote == actual;
      double* counts = m->oob_votes + i * k;
      counts[vote] += 1.0;
      if (!m->oob_count[i]++) {
        ++n_seen;
        ++seen_class[actual];
      }
      m->oob_class[i] = majority(counts, k);
      const unsigned char correct = m->oob_class[i] == actual;
      n_right = n_right + correct - right[i];
      right_class[actual] = right_class[actual] + correct - right[i];
      right[i] = correct;
    }
    m->oob_path[t] = n_seen ? (double)n_right / (double)n_seen : missing();
    m->oob_tree[t] = tree_seen ? (double)tree_right / (double)tree_seen : missing();
    for (size_t c = 0; c < k; ++c)
      m->oob_error[c * m->count + t] = seen_class[c] ? (double)(seen_class[c] - right_class[c]) / (double)seen_class[c] : missing();
  }
  size_t correct = 0;
  for (size_t i = 0; i < n; ++i) {
    m->fitted[i] = majority(votes + i * k, k);
    correct += m->fitted[i] == m->y[i];
  }
  m->accuracy = (double)correct / (double)n;
  m->oob_accuracy = m->oob_path[m->count - 1];
  datamunge_free(right);
  datamunge_free(class_counts);
  datamunge_free(votes);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RandomForestClassifier_create(datamunge_cmat_f64 x, datamunge_cvec_sz y,
    size_t classes, const datamunge_stats_RandomForestClassifierOptions* options,
    datamunge_stats_RandomForestClassifierBagFn resolve, void* user, datamunge_stats_RandomForestClassifier** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: missing output");
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_RandomForestClassifierOptions_check(options));
  if (!x.rows || y.size != x.rows || !y.data || (x.cols && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: incompatible training views");
  if (classes < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: response must have at least 2 distinct classes, found %zu", classes);
  if (classes > x.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: unrepresented class indices");
  const Options opts = options ? *options : datamunge_stats_RandomForestClassifierOptions_default();
  const size_t n = x.rows, p = x.cols, t = opts.n_trees;
  if (t > INT32_MAX || t > SIZE_MAX / sizeof(Learner) || n > SIZE_MAX / sizeof(size_t) / t ||
      n > SIZE_MAX / sizeof(double) / classes || t > SIZE_MAX / sizeof(double) / classes ||
      (p && n > SIZE_MAX / sizeof(double) / p) || classes > SIZE_MAX / sizeof(size_t) / 2)
    return too_large();
  const double rounded = round(opts.sample_fraction * (double)n);
  const double draws = rounded > 1.0 ? rounded : 1.0;
  const double capped = !opts.bootstrap && draws > (double)n ? (double)n : draws;
  if (capped > (double)INT32_MAX || capped >= (double)(SIZE_MAX / sizeof(size_t)) ||
      (!resolve && p && capped >= (double)(SIZE_MAX / sizeof(double) / p))) return too_large();
  Model* m = datamunge_calloc(1, sizeof *m);
  if (!m) return no_memory();
  m->n = n; m->p = p; m->k = classes;
  m->max_features = opts.max_features ? opts.max_features : (size_t)sqrt((double)p);
  if (p && !m->max_features) m->max_features = 1;
  if (m->max_features > p) m->max_features = p;
  m->trees = datamunge_calloc(t, sizeof *m->trees);
  if (m->trees) m->count = t;
  m->x = datamunge_calloc(n * p, sizeof *m->x);
  m->y = datamunge_calloc(n, sizeof *m->y);
  m->fitted = datamunge_calloc(n, sizeof *m->fitted);
  m->bags = datamunge_calloc(t * n, sizeof *m->bags);
  m->leaves = datamunge_calloc(t * n, sizeof *m->leaves);
  m->oob_votes = datamunge_calloc(n * classes, sizeof *m->oob_votes);
  m->oob_class = datamunge_calloc(n, sizeof *m->oob_class);
  m->oob_count = datamunge_calloc(n, sizeof *m->oob_count);
  m->oob_path = datamunge_calloc(t, sizeof *m->oob_path);
  m->oob_tree = datamunge_calloc(t, sizeof *m->oob_tree);
  m->oob_error = datamunge_calloc(t * classes, sizeof *m->oob_error);
  datamunge_status status = DATAMUNGE_OK;
  if (!m->trees || !m->x || !m->y || !m->fitted || !m->bags || !m->leaves || !m->oob_votes ||
      !m->oob_class || !m->oob_count || !m->oob_path || !m->oob_tree || !m->oob_error) {
    status = no_memory();
    goto done;
  }
  size_t represented = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t actual = datamunge_cvec_sz_get(y, i);
    if (actual >= classes) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: class index out of range");
      goto done;
    }
    if (m->oob_votes[actual] == 0.0) ++represented;
    m->oob_votes[actual] = 1.0;
    m->y[i] = actual;
    m->oob_class[i] = SIZE_MAX;
    for (size_t j = 0; j < p; ++j) m->x[i * p + j] = datamunge_cmat_f64_get(x, i, j);
  }
  if (represented != classes) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: unrepresented class indices");
    goto done;
  }
  memset(m->oob_votes, 0, classes * sizeof *m->oob_votes);
  status = train_trees(m, opts, (size_t)capped, resolve, user);
  if (status == DATAMUNGE_OK) status = summarize(m);
done:
  if (status == DATAMUNGE_OK) *out = m;
  else datamunge_stats_RandomForestClassifier_free(m);
  return status;
}

void datamunge_stats_RandomForestClassifier_free(datamunge_stats_RandomForestClassifier* model) {
  if (!model) return;
  for (size_t t = 0; t < model->count; ++t) {
    Learner* tree = &model->trees[t];
    datamunge_stats_DecisionTreeClassifier_free(tree->tree);
    datamunge_free(tree->columns);
    datamunge_free(tree->importance);
    datamunge_free(tree->classes);
    datamunge_free(tree->node_votes);
  }
  datamunge_free(model->trees);
  datamunge_free(model->x);
  datamunge_free(model->y);
  datamunge_free(model->fitted);
  datamunge_free(model->bags);
  datamunge_free(model->leaves);
  datamunge_free(model->oob_votes);
  datamunge_free(model->oob_class);
  datamunge_free(model->oob_count);
  datamunge_free(model->oob_path);
  datamunge_free(model->oob_tree);
  datamunge_free(model->oob_error);
  datamunge_free(model);
}

datamunge_stats_RandomForestClassifierView datamunge_stats_RandomForestClassifier_view(
    const datamunge_stats_RandomForestClassifier* model) {
  if (!model) return (datamunge_stats_RandomForestClassifierView){.accuracy = copysign(NAN, -1.0)};
  return (datamunge_stats_RandomForestClassifierView){
      model->count, model->max_features, model->p, model->k, model->accuracy, model->oob_accuracy,
      datamunge_cvec_sz_of(model->fitted, model->n), datamunge_cvec_sz_of(model->oob_class, model->n),
      datamunge_cvec_i32_of(model->oob_count, model->n), datamunge_cvec_f64_of(model->oob_path, model->count),
      datamunge_cvec_f64_of(model->oob_tree, model->count), datamunge_cmat_f64_of(model->oob_error, model->k, model->count),
      datamunge_cmat_sz_of(model->leaves, model->count, model->n)};
}

datamunge_stats_RandomForestClassifierTree datamunge_stats_RandomForestClassifier_tree(
    const datamunge_stats_RandomForestClassifier* model, size_t index) {
  if (!model || index >= model->count) return (datamunge_stats_RandomForestClassifierTree){0};
  const Learner* t = &model->trees[index];
  return (datamunge_stats_RandomForestClassifierTree){t->tree, datamunge_cvec_sz_of(t->classes, t->n_classes),
      datamunge_cvec_i32_of(model->bags + index * model->n, model->n), t->seed};
}

/** @brief Validates an optional strided vector output when supplied. */
static int vector_ok(const void* p, size_t size, size_t expected) {
  return (!p && !size) || (size == expected && (!size || p));
}

/** @brief Recognizes an omitted output matrix. */
static int omitted_matrix(datamunge_mat_f64 out) {
  return !out.data && !out.rows && !out.cols;
}

/** @brief Validates an optional matrix shape. */
static int matrix_ok(datamunge_mat_f64 out, size_t rows, size_t cols) {
  return omitted_matrix(out) || (out.rows == rows && out.cols == cols && (!rows || !cols || out.data));
}

/** @brief Accumulates integer-valued votes in class order for a fitted row. */
static void vote_counts(const Model* m, const double* x, ptrdiff_t stride, double* counts) {
  memset(counts, 0, m->k * sizeof *counts);
  for (size_t t = 0; t < m->count; ++t) {
    const Learner* tree = &m->trees[t];
    counts[tree->node_votes[leaf_at(tree, x, stride, SIZE_MAX, 0.0)]] += 1.0;
  }
}

datamunge_status datamunge_stats_RandomForestClassifier_predict(
    const datamunge_stats_RandomForestClassifier* model, datamunge_cmat_f64 x,
    datamunge_vec_sz classes, datamunge_mat_f64 shares) {
  if (!model || x.cols != model->p || (x.rows && x.cols && !x.data) ||
      !vector_ok(classes.data, classes.size, x.rows) || !matrix_ok(shares, x.rows, model->k))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::predict: incompatible views");
  if (!x.rows || (!classes.data && omitted_matrix(shares))) return DATAMUNGE_OK;
  double* counts = datamunge_calloc(model->k, sizeof *counts);
  if (!counts) return no_memory();
  const double total = (double)model->count;
  for (size_t r = 0; r < x.rows; ++r) {
    const double* data = x.cols ? x.data + (ptrdiff_t)r * x.row_stride : NULL;
    vote_counts(model, data, x.col_stride, counts);
    if (classes.data) *datamunge_vec_sz_at(classes, r) = majority(counts, model->k);
    if (shares.data)
      for (size_t c = 0; c < model->k; ++c) *datamunge_mat_f64_at(shares, r, c) = counts[c] / total;
  }
  datamunge_free(counts);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RandomForestClassifier_tree_votes(
    const datamunge_stats_RandomForestClassifier* model, datamunge_cvec_f64 x, datamunge_vec_sz votes,
    datamunge_vec_f64 shares) {
  if (!model || (x.size && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::tree_votes: incompatible input");
  if (x.size != model->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::tree_votes: expected %zu predictor values, got %zu",
        model->p, x.size);
  if (!vector_ok(votes.data, votes.size, model->count) || !vector_ok(shares.data, shares.size, model->k))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::tree_votes: incompatible output");
  for (size_t c = 0; c < shares.size; ++c) *datamunge_vec_f64_at(shares, c) = 0.0;
  const double share = 1.0 / (double)model->count;
  for (size_t t = 0; t < model->count; ++t) {
    const Learner* tree = &model->trees[t];
    const size_t vote = tree->node_votes[leaf_at(tree, x.data, x.stride, SIZE_MAX, 0.0)];
    if (votes.data) *datamunge_vec_sz_at(votes, t) = vote;
    if (shares.data) *datamunge_vec_f64_at(shares, vote) += share;
  }
  return DATAMUNGE_OK;
}

/** @brief Returns the OOB margin and optionally the strongest incorrect class. */
static double margin_at(const Model* m, size_t i, size_t* rival) {
  if (!m->oob_count[i]) return missing();
  const double divisor = (double)m->oob_count[i];
  const double* counts = m->oob_votes + i * m->k;
  const size_t actual = m->y[i];
  double other = -1.0;
  for (size_t c = 0; c < m->k; ++c) {
    if (c == actual) continue;
    const double share = counts[c] / divisor;
    if (share > other) {
      other = share;
      if (rival) *rival = c;
    }
  }
  return counts[actual] / divisor - other;
}

datamunge_status datamunge_stats_RandomForestClassifier_oob(
    const datamunge_stats_RandomForestClassifier* model, datamunge_mat_f64 shares, datamunge_vec_f64 margins) {
  if (!model || !matrix_ok(shares, model->n, model->k) || !vector_ok(margins.data, margins.size, model->n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier: incompatible OOB output");
  for (size_t i = 0; i < model->n; ++i) {
    const double divisor = (double)model->oob_count[i];
    if (shares.data) {
      for (size_t c = 0; c < model->k; ++c)
        *datamunge_mat_f64_at(shares, i, c) = divisor ? model->oob_votes[i * model->k + c] / divisor : missing();
    }
    if (margins.data) *datamunge_vec_f64_at(margins, i) = margin_at(model, i, NULL);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RandomForestClassifier_strength_correlation(
    const datamunge_stats_RandomForestClassifier* model, datamunge_stats_RandomForestStrength* out) {
  if (!model || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::strength_correlation: missing fit or output");
  *out = (datamunge_stats_RandomForestStrength){0};
  size_t* rival = datamunge_calloc(model->n, sizeof *rival);
  double* margin = datamunge_calloc(model->n, sizeof *margin);
  if (!rival || !margin) {
    datamunge_free(margin);
    datamunge_free(rival);
    return no_memory();
  }
  double sum = 0.0;
  for (size_t i = 0; i < model->n; ++i) {
    if (!model->oob_count[i]) continue;
    margin[i] = margin_at(model, i, &rival[i]);
    sum += margin[i];
    ++out->rows;
  }
  if (out->rows) {
    const double n = (double)out->rows;
    out->strength = sum / n;
    for (size_t i = 0; i < model->n; ++i) {
      if (!model->oob_count[i]) continue;
      const double d = margin[i] - out->strength;
      out->margin_variance += d * d / n;
    }
    double sd_sum = 0.0;
    size_t trees = 0;
    for (size_t t = 0; t < model->count; ++t) {
      const Learner* tree = &model->trees[t];
      const size_t offset = t * model->n;
      double p1 = 0.0, p2 = 0.0;
      size_t total = 0;
      for (size_t i = 0; i < model->n; ++i) {
        if (model->bags[offset + i]) continue;
        const size_t vote = tree->node_votes[model->leaves[offset + i]];
        ++total;
        p1 += vote == model->y[i];
        p2 += vote == rival[i];
      }
      if (!total) continue;
      p1 /= (double)total;
      p2 /= (double)total;
      const double d = p1 - p2;
      sd_sum += sqrt(fmax(0.0, p1 + p2 - d * d));
      ++trees;
    }
    out->mean_tree_sd = trees ? sd_sum / (double)trees : 0.0;
    out->correlation = out->mean_tree_sd > 0.0 ? out->margin_variance / (out->mean_tree_sd * out->mean_tree_sd) : missing();
    const double strength_square = out->strength * out->strength;
    out->error_bound = out->strength > 0.0 ? out->correlation * (1.0 - strength_square) / strength_square : INFINITY;
  }
  datamunge_free(margin);
  datamunge_free(rival);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RandomForestClassifier_feature_importance(
    const datamunge_stats_RandomForestClassifier* model, datamunge_vec_f64 importance) {
  if (!model || importance.size != model->p || (importance.size && !importance.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::feature_importance: incompatible output");
  if (!model->p) return DATAMUNGE_OK;
  size_t capacity = 0;
  for (size_t t = 0; t < model->count; ++t)
    if (model->trees[t].n_columns > capacity) capacity = model->trees[t].n_columns;
  double* sums = datamunge_calloc(model->p, sizeof *sums);
  size_t* counts = datamunge_calloc(model->p, sizeof *counts);
  double* local = datamunge_calloc(capacity, sizeof *local);
  datamunge_status status = DATAMUNGE_OK;
  if (!sums || !counts || !local) {
    status = no_memory();
    goto done;
  }
  for (size_t t = 0; t < model->count; ++t) {
    const Learner* tree = &model->trees[t];
    status = datamunge_stats_DecisionTreeClassifier_feature_importance(tree->tree, datamunge_vec_f64_of(local, tree->n_columns));
    if (status != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < model->p; ++j) {
      const size_t f = tree->importance ? tree->importance[j] : j;
      if (f == SIZE_MAX) continue;
      sums[j] += local[f];
      ++counts[j];
    }
  }
  double total = 0.0;
  for (size_t j = 0; j < model->p; ++j) {
    if (counts[j]) sums[j] /= (double)counts[j];
    total += sums[j];
  }
  for (size_t j = 0; j < model->p; ++j) *datamunge_vec_f64_at(importance, j) = total > 0.0 ? sums[j] / total : sums[j];
done:
  datamunge_free(local);
  datamunge_free(counts);
  datamunge_free(sums);
  return status;
}

/** @brief Permutes one OOB row order using the legacy in-place Fisher–Yates stream. */
static void permute(size_t* rows, size_t n, datamunge_random_SplitMix64* rng) {
  for (size_t i = n; i > 1; --i) {
    const size_t j = (size_t)(datamunge_random_SplitMix64_next(rng) % i);
    const size_t value = rows[i - 1];
    rows[i - 1] = rows[j];
    rows[j] = value;
  }
}

datamunge_status datamunge_stats_RandomForestClassifier_permutation_importance(
    const datamunge_stats_RandomForestClassifier* model, uint64_t seed,
    datamunge_vec_f64 importance, datamunge_vec_f64 standard_error) {
  if (!model || importance.size != model->p || standard_error.size != model->p ||
      (model->p && (!importance.data || !standard_error.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::permutation_importance: incompatible output");
  const size_t p = model->p, n = model->n;
  if (!p) return DATAMUNGE_OK;
  if (p > SIZE_MAX / sizeof(double) / model->count || n > SIZE_MAX / sizeof(size_t) / 2) return too_large();
  double* drops = datamunge_calloc(p * model->count, sizeof *drops);
  size_t* rows = datamunge_calloc(2 * n, sizeof *rows);
  if (!drops || !rows) {
    datamunge_free(rows);
    datamunge_free(drops);
    return no_memory();
  }
  size_t* shuffled = rows + n;
  size_t included = 0;
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, seed);
  for (size_t t = 0; t < model->count; ++t) {
    const Learner* tree = &model->trees[t];
    const size_t offset = t * n;
    size_t count = 0, baseline = 0;
    for (size_t i = 0; i < n; ++i) {
      if (model->bags[offset + i]) continue;
      rows[count++] = i;
      baseline += tree->node_votes[model->leaves[offset + i]] == model->y[i];
    }
    if (!count) continue;
    for (size_t j = 0; j < p; ++j) {
      memcpy(shuffled, rows, count * sizeof *rows);
      permute(shuffled, count, &rng);
      size_t correct = 0;
      for (size_t r = 0; r < count; ++r) {
        const size_t i = rows[r];
        const size_t leaf = leaf_at(tree, model->x + i * p, 1, j, model->x[shuffled[r] * p + j]);
        correct += tree->node_votes[leaf] == model->y[i];
      }
      drops[j * model->count + included] = ((double)baseline - (double)correct) / (double)count;
    }
    ++included;
  }
  const double b = (double)included;
  for (size_t j = 0; j < p; ++j) {
    const double* values = drops + j * model->count;
    double sum = 0.0, ss = 0.0;
    for (size_t t = 0; t < included; ++t) sum += values[t];
    const double mean = included ? sum / b : 0.0;
    for (size_t t = 0; t < included; ++t) {
      const double d = values[t] - mean;
      ss += d * d;
    }
    *datamunge_vec_f64_at(importance, j) = mean;
    *datamunge_vec_f64_at(standard_error, j) = included > 1 ? sqrt(ss / (b - 1.0)) / sqrt(b) : 0.0;
  }
  datamunge_free(rows);
  datamunge_free(drops);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RandomForestClassifier_confusion_matrix(
    const datamunge_stats_RandomForestClassifier* model, datamunge_mat_f64 out) {
  if (!model || out.rows != model->k || out.cols != model->k || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::confusion_matrix: incompatible output");
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) *datamunge_mat_f64_at(out, i, j) = 0.0;
  for (size_t i = 0; i < model->n; ++i) *datamunge_mat_f64_at(out, model->y[i], model->fitted[i]) += 1.0;
  return DATAMUNGE_OK;
}

/** @brief Projects grid cells into the forest design and selects the class-unanimity tint. */
typedef struct RegionContext {
  const Model* model;   /**< Fitted classifier. */
  size_t horizontal;    /**< Grid x column in the forest. */
  size_t vertical;      /**< Grid y column in the forest. */
  double* shares;       /**< Reusable per-class shares. */
} RegionContext;

/** @brief Runs the legacy repeated-fraction vote at each grid cell. */
static datamunge_status region_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  RegionContext* context = user;
  const Model* m = context->model;
  double row[2];
  row[context->vertical] = y;
  *done = 0;
  for (size_t i = 0; i < n; ++i) {
    row[context->horizontal] = x[i];
    DATAMUNGE_TRY(datamunge_stats_RandomForestClassifier_tree_votes(m, datamunge_cvec_f64_of(row, 2),
        (datamunge_vec_sz){0}, datamunge_vec_f64_of(context->shares, m->k)));
    const size_t c = majority(context->shares, m->k);
    const double share = context->shares[c];
    out[i] = 3 * c + (share >= 0.9 ? 0u : share >= 0.6 ? 1u : 2u);
    ++*done;
  }
  return DATAMUNGE_OK;
}

/** @brief Derives the axis range and historical padding from training observations. */
static void limits_for(const Model* m, size_t feature, double padding, double* lo, double* hi) {
  double low = INFINITY, high = -INFINITY;
  for (size_t i = 0; i < m->n; ++i) {
    const double value = m->x[i * 2 + feature];
    if (value < low) low = value;
    if (value > high) high = value;
  }
  const double pad = fmax(1e-6, (high - low) * padding);
  *lo = low - pad;
  *hi = high + pad;
}

datamunge_status datamunge_stats_RandomForestClassifier_plot_decision_regions(
    const datamunge_stats_RandomForestClassifier* model, size_t x, size_t y, const datamunge_text* features,
    const datamunge_text* classes, size_t resolution, const double* limits, datamunge_plot_PlotBuilder* plot) {
  if (!model || model->p != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::plot_decision_regions: model must have exactly 2 predictors");
  if (x > 1 || y > 1 || x == y || !features || !classes || !plot || !plot->vt ||
      !plot->vt->add_series || !plot->vt->set_text || !plot->vt->settings)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestClassifier::plot_decision_regions: incompatible views");
  if (model->k > SIZE_MAX / sizeof(datamunge_plot_RGB) / 3 || model->n > SIZE_MAX / sizeof(double) / 2) return too_large();
  const double tints[] = {0.55, 0.75, 0.9};
  datamunge_plot_RGB* fills = datamunge_calloc(3 * model->k, sizeof *fills);
  double* shares = datamunge_calloc(model->k, sizeof *shares);
  double* coords = datamunge_calloc(2 * model->n, sizeof *coords);
  datamunge_status status = DATAMUNGE_OK;
  if (!fills || !shares || !coords) {
    status = no_memory();
    goto done;
  }
  double box[4];
  if (limits) memcpy(box, limits, sizeof box);
  else {
    limits_for(model, x, 0.05, &box[0], &box[1]);
    limits_for(model, y, 0.10, &box[2], &box[3]);
  }
  for (size_t c = 0; c < model->k; ++c)
    for (size_t j = 0; j < 3; ++j) fills[3 * c + j] = datamunge_plot_tint(datamunge_plot_class_color(c), tints[j]);
  RegionContext context = {model, x, y, shares};
  status = datamunge_plot_add_class_regions(plot, region_row, &context, box[0], box[1], box[2], box[3], resolution,
      fills, 3 * model->k);
  for (size_t c = 0; c < model->k && status == DATAMUNGE_OK; ++c) {
    double* vertical = coords + model->n;
    size_t count = 0;
    for (size_t i = 0; i < model->n; ++i) {
      if (model->y[i] != c) continue;
      coords[count] = model->x[i * 2 + x];
      vertical[count++] = model->x[i * 2 + y];
    }
    status = datamunge_plot_points(plot, coords, count, vertical, count, classes[c], datamunge_plot_class_color(c), 4.0);
  }
done:
  datamunge_free(coords);
  datamunge_free(shares);
  datamunge_free(fills);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Random forest decision regions")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, features[x]));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, features[y]);
}
