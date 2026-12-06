/** @file decision_tree_regressor.c
 *  @brief Greedy least-squares tree fitting, prediction, diagnostics and diagram construction.
 */
#include <datamunge/stats/decision_tree_regressor.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/tree_diagram.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief Short name for the model shared with generic tree consumers. */
typedef datamunge_stats_BinaryTreeNode Node;
/** @brief Short name for the regression tree growth controls. */
typedef datamunge_stats_DecisionTreeRegressorOptions Options;
/** @brief Short name for the owned model. */
typedef datamunge_stats_DecisionTreeRegressor Model;

/** @brief Immutable fit data after growth. */
struct datamunge_stats_DecisionTreeRegressor {
  Node* nodes;            /**< Owned preorder nodes. */
  double* node_sse;       /**< Exact unscaled squared error, in node order. */
  size_t node_count;      /**< Number of nodes. */
  size_t leaf_count;      /**< Number of leaves. */
  size_t depth;           /**< Deepest leaf. */
  size_t n;               /**< Training row count. */
  size_t p;               /**< Training column count. */
  double* training;       /**< Owned responses followed by training predictions. */
};

/** @brief Scratch data reused across every node in one fit. */
typedef struct Builder {
  Model* model;                    /**< Tree being grown. */
  datamunge_cmat_f64 x;            /**< Borrowed training design. */
  Options options;                 /**< Active growth controls. */
  datamunge_random_SplitMix64 rng;  /**< Feature sampling stream, advanced in preorder. */
  size_t capacity;                 /**< Allocated node capacity. */
  size_t* features;                /**< Original or sampled feature indices. */
  double* values;                  /**< Up to n sorted candidate values. */
  double* feature_rows;            /**< Current predictor in node row order. */
  double* node_y;                   /**< Responses in node row order. */
  double* left_y;                   /**< Candidate left responses in row order. */
  double* right_y;                  /**< Candidate right responses in row order. */
  size_t* left;                    /**< Temporary left partition in original row order. */
  size_t* right;                   /**< Temporary right partition in original row order. */
} Builder;

/** @brief Best candidate found at a node, or a zero-gain unsplit node. */
typedef struct Split {
  double gain;      /**< Unscaled squared error reduction. */
  size_t feature;   /**< Column tested. */
  double threshold; /**< Midpoint used as the inclusive upper bound for the left child. */
} Split;

/** @brief Records an allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "DecisionTreeRegressor: out of memory");
}

/** @brief Computes the mean and second-pass sum of squared deviations in training row order. */
static double squared_deviations(const double* y, const size_t* rows, size_t n, double* mean) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += y[rows[i]];
  *mean = n ? sum / (double)n : 0.0;
  double sse = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = y[rows[i]] - *mean;
    sse += d * d;
  }
  return sse;
}

/** @brief Sorts non-NaN predictor values ascending, with signed zeros equivalent. */
static int compare_value(const void* first, const void* second) {
  const double a = *(const double*)first, b = *(const double*)second;
  return (a > b) - (a < b);
}

/** @brief Collects distinct sorted thresholds, retaining the first representation of zero. */
static size_t distinct_values(Builder* b, const size_t* rows, size_t n, size_t feature) {
  size_t count = 0;
  double zero = 0.0;
  bool seen_zero = false;
  for (size_t i = 0; i < n; ++i) {
    double v = datamunge_cmat_f64_get(b->x, rows[i], feature);
    b->feature_rows[i] = v;
    if (isnan(v)) {
      /* The ordered-set predecessor treated NaN as equivalent to its first existing key.
         A first NaN therefore suppressed all thresholds for this feature. */
      if (i == 0) return 0;
      continue;
    }
    if (v == 0.0) {
      if (!seen_zero) zero = v;
      seen_zero = true;
      v = zero;
    }
    b->values[count++] = v;
  }
  qsort(b->values, count, sizeof *b->values, compare_value);
  size_t unique = 0;
  for (size_t i = 0; i < count; ++i)
    if (unique == 0 || b->values[i] != b->values[unique - 1]) b->values[unique++] = b->values[i];
  return unique;
}

/** @brief Partitions training row indices without changing their order within either child. */
static size_t partition(Builder* b, const size_t* rows, size_t n, size_t feature, double threshold) {
  size_t left = 0, right = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = rows[i];
    if (datamunge_cmat_f64_get(b->x, r, feature) <= threshold) b->left[left++] = r;
    else b->right[right++] = r;
  }
  return left;
}

/** @brief Lists candidates in feature order, or samples a prefix by a partial Fisher–Yates shuffle. */
static size_t feature_candidates(Builder* b) {
  const size_t p = b->model->p, limit = b->options.max_features;
  for (size_t i = 0; i < p; ++i) b->features[i] = i;
  if (limit == 0 || limit >= p) return p;
  for (size_t i = 0; i < limit; ++i) {
    const size_t j = i + (size_t)(datamunge_random_SplitMix64_next(&b->rng) % (p - i));
    const size_t value = b->features[i];
    b->features[i] = b->features[j];
    b->features[j] = value;
  }
  return limit;
}

/** @brief Computes a child SSE from its row-ordered responses and first-pass sum. */
static double child_sse(const double* values, size_t n, double sum) {
  const double mean = n ? sum / (double)n : 0.0;
  double sse = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double residual = values[i] - mean;
    sse += residual * residual;
  }
  return sse;
}

/** @brief Packs candidate child responses and computes each child's two-pass SSE in row order. */
static double split_gain(const Builder* b, size_t n, double threshold, double sse) {
  size_t left = 0, right = 0;
  double left_sum = 0.0, right_sum = 0.0;
  const double* x = b->feature_rows;
  const double* y = b->node_y;
  double* left_y = b->left_y;
  double* right_y = b->right_y;
  for (size_t i = 0; i < n; ++i) {
    const double response = y[i];
    if (x[i] <= threshold) {
      left_y[left++] = response;
      left_sum += response;
    } else {
      right_y[right++] = response;
      right_sum += response;
    }
  }
  if (left < b->options.min_samples_leaf || right < b->options.min_samples_leaf) return 0.0;
  const double lhs = child_sse(left_y, left, left_sum);
  const double rhs = child_sse(right_y, right, right_sum);
  return sse - (lhs + rhs);
}

/** @brief Searches candidate features and midpoints in legacy evaluation order. */
static Split best_split(Builder* b, const size_t* rows, size_t n, double sse) {
  Split best = {0};
  const size_t count = feature_candidates(b);
  if (!count) return best;
  for (size_t i = 0; i < n; ++i) b->node_y[i] = b->model->training[rows[i]];
  for (size_t f = 0; f < count; ++f) {
    const size_t feature = b->features[f];
    const size_t distinct = distinct_values(b, rows, n, feature);
    for (size_t i = 1; i < distinct; ++i) {
      const double threshold = 0.5 * (b->values[i - 1] + b->values[i]);
      const double gain = split_gain(b, n, threshold, sse);
      if (gain > best.gain + 1e-12) best = (Split){gain, feature, threshold};
    }
  }
  return best;
}

/** @brief Appends a leaf candidate, growing both node arrays when required. */
static datamunge_status append_node(Builder* b, Node node, double sse) {
  Model* m = b->model;
  if (m->node_count == b->capacity) {
    if (b->capacity > SIZE_MAX / sizeof(Node) / 2)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeRegressor: too many nodes");
    const size_t capacity = b->capacity ? 2 * b->capacity : 8;
    Node* nodes = datamunge_realloc(m->nodes, capacity * sizeof *nodes);
    if (!nodes) return no_memory();
    m->nodes = nodes;
    double* errors = datamunge_realloc(m->node_sse, capacity * sizeof *errors);
    if (!errors) return no_memory();
    m->node_sse = errors;
    b->capacity = capacity;
  }
  m->nodes[m->node_count] = node;
  m->node_sse[m->node_count++] = sse;
  return DATAMUNGE_OK;
}

/** @brief Grows left then right in preorder, partitioning the owned row slice in place. */
static datamunge_status build_node(Builder* b, size_t* rows, size_t n, size_t depth) {
  Model* m = b->model;
  const size_t self = m->node_count;
  Node node = {.leaf = 1, .depth = depth, .samples = n};
  const double sse = squared_deviations(m->training, rows, n, &node.value);
  node.impurity = n ? sse / (double)n : 0.0;
  DATAMUNGE_TRY(append_node(b, node, sse));
  Split split = {0};
  if (depth < b->options.max_depth && n >= b->options.min_samples_split && !(sse <= 1e-12))
    split = best_split(b, rows, n, sse);
  if (split.gain == 0.0 || split.gain <= b->options.min_impurity_decrease) {
    ++m->leaf_count;
    if (depth > m->depth) m->depth = depth;
    return DATAMUNGE_OK;
  }
  const size_t left = partition(b, rows, n, split.feature, split.threshold);
  memcpy(rows, b->left, left * sizeof *rows);
  memcpy(rows + left, b->right, (n - left) * sizeof *rows);
  node.leaf = 0;
  node.feature = split.feature;
  node.threshold = split.threshold;
  node.left = m->node_count;
  DATAMUNGE_TRY(build_node(b, rows, left, depth + 1));
  node.right = m->node_count;
  DATAMUNGE_TRY(build_node(b, rows + left, n - left, depth + 1));
  m->nodes[self] = node;
  return DATAMUNGE_OK;
}

/** @brief Traverses the already validated fitted tree for one resolved row. */
static size_t leaf_for(const Model* model, datamunge_cmat_f64 x, size_t row) {
  size_t i = 0;
  while (!model->nodes[i].leaf) {
    const Node* node = &model->nodes[i];
    i = datamunge_cmat_f64_get(x, row, node->feature) <= node->threshold ? node->left : node->right;
  }
  return i;
}

Options datamunge_stats_DecisionTreeRegressorOptions_default(void) {
  return (Options){.max_depth = 5, .min_samples_split = 2, .min_samples_leaf = 1};
}

datamunge_status datamunge_stats_DecisionTreeRegressor_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_DecisionTreeRegressorOptions* options, datamunge_stats_DecisionTreeRegressor** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor: missing output");
  *out = NULL;
  if (x.rows == 0 || x.rows != y.size || !y.data || (x.cols && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor: incompatible training views");
  const Options opts = options ? *options : datamunge_stats_DecisionTreeRegressorOptions_default();
  if (opts.max_depth == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor: max_depth must be at least 1");
  if (x.rows > SIZE_MAX / sizeof(double) / 5 || x.rows > SIZE_MAX / sizeof(size_t) / 3 ||
      x.cols > SIZE_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeRegressor: training dimensions are too large");

  Model* model = datamunge_calloc(1, sizeof *model);
  if (!model) return no_memory();
  model->n = x.rows;
  model->p = x.cols;
  model->training = datamunge_alloc(2 * x.rows * sizeof *model->training);
  size_t* rows = datamunge_alloc(3 * x.rows * sizeof *rows);
  double* values = NULL;
  size_t* features = NULL;
  if (x.cols) {
    values = datamunge_alloc(5 * x.rows * sizeof *values);
    features = datamunge_alloc(x.cols * sizeof *features);
  }
  datamunge_status status;
  if (!model->training || !rows || (x.cols && (!values || !features))) {
    status = no_memory();
  } else {
    for (size_t i = 0; i < x.rows; ++i) {
      model->training[i] = datamunge_cvec_f64_get(y, i);
      rows[i] = i;
    }
    Builder b = {.model = model, .x = x, .options = opts, .features = features, .values = values,
                 .left = rows + x.rows, .right = rows + 2 * x.rows};
    if (values) {
      b.feature_rows = values + x.rows;
      b.node_y = values + 2 * x.rows;
      b.left_y = values + 3 * x.rows;
      b.right_y = values + 4 * x.rows;
    }
    datamunge_random_SplitMix64_seed(&b.rng, opts.random_seed);
    status = build_node(&b, rows, x.rows, 0);
  }
  datamunge_free(features);
  datamunge_free(values);
  datamunge_free(rows);
  if (status != DATAMUNGE_OK) {
    datamunge_stats_DecisionTreeRegressor_free(model);
    return status;
  }
  for (size_t i = 0; i < x.rows; ++i) model->training[x.rows + i] = model->nodes[leaf_for(model, x, i)].value;
  *out = model;
  return DATAMUNGE_OK;
}

void datamunge_stats_DecisionTreeRegressor_free(datamunge_stats_DecisionTreeRegressor* model) {
  if (!model) return;
  datamunge_free(model->training);
  datamunge_free(model->node_sse);
  datamunge_free(model->nodes);
  datamunge_free(model);
}

datamunge_stats_DecisionTreeRegressorView datamunge_stats_DecisionTreeRegressor_view(
    const datamunge_stats_DecisionTreeRegressor* model) {
  if (!model) return (datamunge_stats_DecisionTreeRegressorView){0};
  return (datamunge_stats_DecisionTreeRegressorView){
    model->nodes, model->node_count, model->leaf_count, model->depth, model->p,
    datamunge_cvec_f64_of(model->node_sse, model->node_count),
    datamunge_cvec_f64_of(model->training + model->n, model->n)
  };
}

datamunge_cvec_f64 datamunge_stats_DecisionTreeRegressor_responses(const datamunge_stats_DecisionTreeRegressor* model) {
  return model ? datamunge_cvec_f64_of(model->training, model->n) : (datamunge_cvec_f64){0};
}

datamunge_status datamunge_stats_DecisionTreeRegressor_predict(const datamunge_stats_DecisionTreeRegressor* model,
    datamunge_cmat_f64 x, datamunge_vec_f64 prediction, datamunge_vec_sz leaf) {
  if (!model || x.cols != model->p || (x.rows && x.cols && !x.data) ||
      (prediction.data ? prediction.size != x.rows : prediction.size != 0) ||
      (leaf.data ? leaf.size != x.rows : leaf.size != 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor::predict: incompatible views");
  if (prediction.data || leaf.data) {
    for (size_t i = 0; i < x.rows; ++i) {
      const size_t index = leaf_for(model, x, i);
      if (prediction.data) *datamunge_vec_f64_at(prediction, i) = model->nodes[index].value;
      if (leaf.data) *datamunge_vec_sz_at(leaf, i) = index;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_DecisionTreeRegressor_feature_importance(
    const datamunge_stats_DecisionTreeRegressor* model, datamunge_vec_f64 out) {
  if (!model || out.size != model->p || (out.size && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor::feature_importance: incompatible output");
  for (size_t i = 0; i < out.size; ++i) *datamunge_vec_f64_at(out, i) = 0.0;
  const double total = (double)model->n;
  for (size_t i = 0; i < model->node_count; ++i) {
    const Node* node = &model->nodes[i];
    if (node->leaf) continue;
    const double n = (double)node->samples;
    const double gain = model->node_sse[i] - (model->node_sse[node->left] + model->node_sse[node->right]);
    *datamunge_vec_f64_at(out, node->feature) += (n / total) * gain / n;
  }
  double sum = 0.0;
  for (size_t i = 0; i < out.size; ++i) sum += *datamunge_vec_f64_at(out, i);
  if (sum > 0.0)
    for (size_t i = 0; i < out.size; ++i) *datamunge_vec_f64_at(out, i) /= sum;
  return DATAMUNGE_OK;
}

datamunge_stats_DecisionTreeRegressorDiagnostics datamunge_stats_DecisionTreeRegressor_diagnostics(
    const datamunge_stats_DecisionTreeRegressor* model) {
  double sum = 0.0, tss = 0.0, rss = 0.0;
  const size_t n = model ? model->n : 0;
  for (size_t i = 0; i < n; ++i) sum += model->training[i];
  const double mean = sum / (double)n;
  for (size_t i = 0; i < n; ++i) {
    const double dt = model->training[i] - mean;
    const double dr = model->training[i] - model->training[n + i];
    tss += dt * dt;
    rss += dr * dr;
  }
  return (datamunge_stats_DecisionTreeRegressorDiagnostics){tss > 0.0 ? 1.0 - rss / tss : 1.0,
                                                           sqrt(rss / (double)n)};
}

/** @brief Scratch text and links borrowed by one diagram node. */
typedef struct DiagramLabels {
  char heading[72];          /**< Leaf prediction heading. */
  char detail[160];          /**< Mean, observation count and MSE. */
  char left[72];             /**< Left edge test. */
  char right[72];            /**< Right edge test. */
  size_t children[2];        /**< Child indices. */
  datamunge_text branches[2];/**< Views into the edge label buffers. */
} DiagramLabels;

/** @brief Formats one node, delegating numeric display conventions to the diagram API. */
static datamunge_status label_node(const Node* node, double sse, const datamunge_text* names,
    DiagramLabels* labels, datamunge_plot_TreeDiagramNode* picture) {
  char *error = NULL, *mean = NULL, *cut = NULL;
  const double n = (double)node->samples;
  datamunge_status status = datamunge_plot_tree_diagram_number(n > 0.0 ? sse / n : 0.0, 3, &error);
  if (status == DATAMUNGE_OK) status = datamunge_plot_tree_diagram_number(node->value, 4, &mean);
  if (status == DATAMUNGE_OK && !node->leaf)
    status = datamunge_plot_tree_diagram_number(node->threshold, 4, &cut);
  if (status == DATAMUNGE_OK) {
    if (node->leaf) {
      snprintf(labels->heading, sizeof labels->heading, "predict %s", mean);
      snprintf(labels->detail, sizeof labels->detail, "n = %zu · MSE %s", node->samples, error);
      picture->heading = datamunge_text_of(labels->heading);
    } else {
      snprintf(labels->detail, sizeof labels->detail, "mean %s\nn = %zu · MSE %s", mean, node->samples, error);
      snprintf(labels->left, sizeof labels->left, "≤ %s", cut);
      snprintf(labels->right, sizeof labels->right, "> %s", cut);
      labels->children[0] = node->left;
      labels->children[1] = node->right;
      labels->branches[0] = datamunge_text_of(labels->left);
      labels->branches[1] = datamunge_text_of(labels->right);
      picture->heading = names[node->feature];
      picture->children = labels->children;
      picture->n_children = 2;
      picture->branch_labels = labels->branches;
      picture->n_branch_labels = 2;
    }
    picture->detail = datamunge_text_of(labels->detail);
  }
  datamunge_free(cut);
  datamunge_free(mean);
  datamunge_free(error);
  return status;
}

datamunge_status datamunge_stats_DecisionTreeRegressor_plot_tree(const datamunge_stats_DecisionTreeRegressor* model,
    const datamunge_text* names, size_t name_count, size_t max_nodes, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor::plot_tree: missing output");
  *out = NULL;
  if (!model) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "DecisionTreeRegressor::plot_tree: no fitted nodes");
  const size_t count = model->node_count;
  if (max_nodes && count > max_nodes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeRegressor::plot_tree: node cap exceeded");
  if (name_count != model->p || (name_count && !names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor::plot_tree: incompatible predictor labels");
  for (size_t i = 0; i < name_count; ++i)
    if (names[i].size && !names[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor::plot_tree: missing predictor label");

  double low = INFINITY, high = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    const Node* node = &model->nodes[i];
    if (!node->leaf) continue;
    if (node->value < low) low = node->value;
    if (node->value > high) high = node->value;
  }
  DiagramLabels* labels = datamunge_calloc(count, sizeof *labels);
  datamunge_plot_TreeDiagramNode* picture = datamunge_calloc(count, sizeof *picture);
  datamunge_status status = labels && picture ? DATAMUNGE_OK : no_memory();
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i) {
    const Node* node = &model->nodes[i];
    double shade = high > low ? (node->value - low) / (high - low) : 0.5;
    if (shade < 0.0) shade = 0.0;
    if (shade > 1.0) shade = 1.0;
    picture[i] = (datamunge_plot_TreeDiagramNode)DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT;
    status = label_node(node, model->node_sse[i], names, &labels[i], &picture[i]);
    if (status == DATAMUNGE_OK)
      picture[i].fill = (datamunge_plot_RGB){
        (int)lround(239 + (96 - 239) * shade), (int)lround(246 + (165 - 246) * shade),
        (int)lround(255 + (250 - 255) * shade), 1.0
      };
  }
  if (status == DATAMUNGE_OK) {
    datamunge_plot_TreeDiagramOptions options = datamunge_plot_TreeDiagramOptions_default();
    options.subtitle = datamunge_text_of("Darker boxes predict larger responses");
    options.max_nodes = 0;
    status = datamunge_plot_tree_diagram(picture, count, &options, out);
  }
  datamunge_free(picture);
  datamunge_free(labels);
  return status;
}
