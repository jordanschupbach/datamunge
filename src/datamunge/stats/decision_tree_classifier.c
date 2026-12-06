/** @file decision_tree_classifier.c
 *  @brief Greedy classification trees, training diagnostics and native diagrams.
 */
#include <datamunge/stats/decision_tree_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/plot/tree_diagram.h>
#include <datamunge/random/random.h>

#include <fenv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Fitted node shared with tree inspection and plotting routines. */
typedef datamunge_stats_BinaryTreeNode Node;
/** @brief Short name for the immutable classifier. */
typedef datamunge_stats_DecisionTreeClassifier Model;
/** @brief Short name for the fitting controls. */
typedef datamunge_stats_DecisionTreeClassifierOptions Options;

/** @brief Holds a numeric candidate value and its class for one training row. */
typedef struct OrderedRow {
  double value;  /**< Value of the current predictor. */
  size_t label;  /**< Encoded response. */
  size_t row;    /**< Original row index for stable partitioning. */
} OrderedRow;

/** @brief Owns the fitted nodes and training outputs. */
struct datamunge_stats_DecisionTreeClassifier {
  Node* nodes;                  /**< Preorder node array with owned class counts. */
  size_t count;                 /**< Number of nodes. */
  size_t leaves;                /**< Number of leaf nodes. */
  size_t depth;                 /**< Deepest leaf. */
  size_t n;                     /**< Fitting observations. */
  size_t p;                     /**< Number of predictors. */
  size_t k;                     /**< Number of classes. */
  size_t* labels;               /**< Actual then predicted class indices, each in training order. */
  double* bounds;               /**< Predictor minima then maxima. */
  double accuracy;              /**< Resubstitution accuracy. */
  datamunge_stats_SplitCriterion criterion; /**< Impurity shown in tree diagrams. */
};

/** @brief Workspace reused at every node in one fit. */
typedef struct Builder {
  Model* model;                    /**< Tree being grown. */
  datamunge_cmat_f64 x;            /**< Borrowed numeric design. */
  Options options;                 /**< Growth controls. */
  datamunge_random_SplitMix64 rng;  /**< Predictor sampling state. */
  size_t capacity;                 /**< Allocated node slots. */
  size_t* features;                /**< Sampled predictor indices. */
  size_t* left;                    /**< Temporary stable left partition. */
  size_t* right;                   /**< Temporary stable right partition. */
  OrderedRow* ordered;             /**< Rows sorted by candidate feature values. */
  OrderedRow* presorted;           /**< Optional feature-major array of sorted node slices. */
  unsigned char* goes_left;        /**< Original row membership for the current partition. */
  const size_t* row_base;          /**< Starting address of the mutable training row array. */
  double* counts;                  /**< Left counts followed by right counts. */
} Builder;

/** @brief Best threshold found for a node, or a zero-gain unsplit node. */
typedef struct Split {
  double gain;       /**< Weighted impurity reduction. */
  size_t feature;    /**< Split predictor. */
  double threshold;  /**< Inclusive upper bound for the left child. */
} Split;

/** @brief Reports an unavailable allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "DecisionTreeClassifier: out of memory");
}

/** @brief Computes impurity in class order using the original Gini or entropy arithmetic. */
static double impurity(const double* counts, size_t k, size_t n, datamunge_stats_SplitCriterion criterion) {
  if (!n) return 0.0;
  const double samples = (double)n;
  double sum = 0.0;
  if (criterion == DATAMUNGE_STATS_SPLIT_GINI) {
    for (size_t i = 0; i < k; ++i) {
      const double p = counts[i] / samples;
      sum += p * p;
    }
    return 1.0 - sum;
  }
  for (size_t i = 0; i < k; ++i) {
    if (counts[i] <= 0.0) continue;
    const double p = counts[i] / samples;
    sum -= p * log2(p);
  }
  return sum;
}

/** @brief Orders features ascending, including NaNs after numeric values. */
static int compare_rows(const void* lhs, const void* rhs) {
  const double a = ((const OrderedRow*)lhs)->value;
  const double b = ((const OrderedRow*)rhs)->value;
  if (isnan(a)) return !isnan(b);
  if (isnan(b)) return -1;
  return (a > b) - (a < b);
}

/** @brief Lists split candidates in original or seeded partial-shuffle order. */
static size_t feature_candidates(Builder* b) {
  const size_t p = b->model->p, cap = b->options.max_features;
  for (size_t i = 0; i < p; ++i) b->features[i] = i;
  if (!cap || cap >= p) return p;
  for (size_t i = 0; i < cap; ++i) {
    const size_t j = i + (size_t)(datamunge_random_SplitMix64_next(&b->rng) % (p - i));
    const size_t f = b->features[i];
    b->features[i] = b->features[j];
    b->features[j] = f;
  }
  return cap;
}

/** @brief Sorts one predictor slice and retains each observation's encoded response. */
static void order_feature(Builder* b, OrderedRow* out, const size_t* rows, size_t n, size_t feature) {
  const double* column = b->x.data + (ptrdiff_t)feature * b->x.col_stride;
  const ptrdiff_t stride = b->x.row_stride;
  const size_t* labels = b->model->labels;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = rows[i];
    out[i] = (OrderedRow){column[(ptrdiff_t)r * stride], labels[r], r};
  }
  qsort(out, n, sizeof *out, compare_rows);
}

/** @brief Sweeps sorted feature values and evaluates each distinct separating midpoint. */
static Split find_split(Builder* b, const size_t* rows, Node node) {
  const size_t n = node.samples, k = b->model->k;
  const double samples = (double)n;
  const int gini = b->options.criterion == DATAMUNGE_STATS_SPLIT_GINI;
  double* left = b->counts;
  double* right = left + k;
  Split best = {0};
  const size_t count = feature_candidates(b);
  for (size_t f = 0; f < count; ++f) {
    const size_t feature = b->features[f];
    const OrderedRow* ordered = b->ordered;
    if (b->presorted) ordered = b->presorted + feature * b->model->n + (rows - b->row_base);
    else order_feature(b, b->ordered, rows, n, feature);
    memset(left, 0, k * sizeof *left);
    memcpy(right, node.class_counts, k * sizeof *right);
    for (size_t split = 1; split < n; ++split) {
      const OrderedRow value = ordered[split - 1];
      const double next = ordered[split].value;
      left[value.label] += 1.0;
      right[value.label] -= 1.0;
      if (!(next > value.value)) continue;
      const double threshold = 0.5 * (value.value + next);
      if (!(threshold < next) || split < b->options.min_samples_leaf || n - split < b->options.min_samples_leaf)
        continue;
      const double nl = (double)split, nr = (double)(n - split);
      double lhs = 0.0, rhs = 0.0;
      if (gini) {
        for (size_t c = 0; c < k; ++c) {
          const double l = left[c] / nl, r = right[c] / nr;
          lhs += l * l;
          rhs += r * r;
        }
        lhs = 1.0 - lhs;
        rhs = 1.0 - rhs;
      } else {
        for (size_t c = 0; c < k; ++c) {
          if (left[c] > 0.0) {
            const double l = left[c] / nl;
            lhs -= l * log2(l);
          }
          if (right[c] > 0.0) {
            const double r = right[c] / nr;
            rhs -= r * log2(r);
          }
        }
      }
      const double weighted = (nl * lhs + nr * rhs) / samples;
      const double gain = node.impurity - weighted;
      if (gain > best.gain + 1e-12) best = (Split){gain, feature, threshold};
    }
  }
  return best;
}

/** @brief Partitions each sorted feature slice without sorting the child rows again. */
static void split_feature_orders(Builder* b, const size_t* rows, size_t n, size_t left) {
  for (size_t i = 0; i < n; ++i) b->goes_left[rows[i]] = i < left;
  const size_t offset = (size_t)(rows - b->row_base);
  for (size_t f = 0; f < b->model->p; ++f) {
    OrderedRow* ordered = b->presorted + f * b->model->n + offset;
    size_t l = 0, r = left;
    for (size_t i = 0; i < n; ++i) {
      const OrderedRow row = ordered[i];
      if (b->goes_left[row.row]) b->ordered[l++] = row;
      else b->ordered[r++] = row;
    }
    memcpy(ordered, b->ordered, n * sizeof *ordered);
  }
}

/** @brief Appends a node and transfers ownership of its class counts. */
static datamunge_status append_node(Builder* b, Node node) {
  Model* m = b->model;
  if (m->count == b->capacity) {
    if (b->capacity > SIZE_MAX / sizeof(Node) / 2)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeClassifier: too many nodes");
    const size_t capacity = b->capacity ? b->capacity * 2 : 8;
    Node* grown = datamunge_realloc(m->nodes, capacity * sizeof *grown);
    if (!grown) return no_memory();
    m->nodes = grown;
    b->capacity = capacity;
  }
  m->nodes[m->count++] = node;
  return DATAMUNGE_OK;
}

/** @brief Grows one preorder subtree, keeping the original row order within both children. */
static datamunge_status build_node(Builder* b, size_t* rows, size_t n, size_t depth) {
  Model* m = b->model;
  double* counts = datamunge_calloc(m->k, sizeof *counts);
  if (!counts) return no_memory();
  for (size_t i = 0; i < n; ++i) counts[m->labels[rows[i]]] += 1.0;
  size_t winner = 0, present = 0;
  for (size_t c = 0; c < m->k; ++c) {
    if (counts[c] > counts[winner]) winner = c;
    if (counts[c] > 0.0) ++present;
  }
  Node node = {.leaf = 1, .depth = depth, .samples = n, .value = (double)winner,
               .impurity = impurity(counts, m->k, n, b->options.criterion), .class_counts = counts, .class_count = m->k};
  const size_t root = m->count;
  const datamunge_status status = append_node(b, node);
  if (status != DATAMUNGE_OK) {
    datamunge_free(counts);
    return status;
  }
  Split split = {0};
  if (depth < b->options.max_depth && n >= b->options.min_samples_split && present > 1) split = find_split(b, rows, node);
  if (split.gain == 0.0 || split.gain <= b->options.min_impurity_decrease) {
    ++m->leaves;
    if (depth > m->depth) m->depth = depth;
    return DATAMUNGE_OK;
  }
  size_t left = 0, right = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t r = rows[i];
    if (datamunge_cmat_f64_get(b->x, r, split.feature) <= split.threshold) b->left[left++] = r;
    else b->right[right++] = r;
  }
  memcpy(rows, b->left, left * sizeof *rows);
  memcpy(rows + left, b->right, right * sizeof *rows);
  if (b->presorted && depth + 1 < b->options.max_depth) split_feature_orders(b, rows, n, left);
  node.leaf = 0;
  node.feature = split.feature;
  node.threshold = split.threshold;
  node.left = m->count;
  DATAMUNGE_TRY(build_node(b, rows, left, depth + 1));
  node.right = m->count;
  DATAMUNGE_TRY(build_node(b, rows + left, right, depth + 1));
  m->nodes[root] = node;
  return DATAMUNGE_OK;
}

/** @brief Descends to the current row's leaf by testing inclusive left thresholds. */
static const Node* find_leaf(const Model* m, datamunge_cvec_f64 row) {
  const Node* node = m->nodes;
  while (!node->leaf) {
    const double value = row.data[(ptrdiff_t)node->feature * row.stride];
    const size_t child = value <= node->threshold ? node->left : node->right;
    node = &m->nodes[child];
  }
  return node;
}

/** @brief Borrows the requested matrix row, including a predictor-free row. */
static datamunge_cvec_f64 row_view(datamunge_cmat_f64 x, size_t row) {
  const double* data = x.cols ? x.data + (ptrdiff_t)row * x.row_stride : NULL;
  return (datamunge_cvec_f64){data, x.cols, x.col_stride};
}

datamunge_stats_DecisionTreeClassifierOptions datamunge_stats_DecisionTreeClassifierOptions_default(void) {
  return (Options){.max_depth = 5, .min_samples_split = 2, .min_samples_leaf = 1, .criterion = DATAMUNGE_STATS_SPLIT_GINI};
}

datamunge_status datamunge_stats_DecisionTreeClassifier_create(datamunge_cmat_f64 x, datamunge_cvec_sz y,
    size_t classes, const datamunge_stats_DecisionTreeClassifierOptions* options, datamunge_stats_DecisionTreeClassifier** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: missing output");
  *out = NULL;
  const size_t n = x.rows, p = x.cols;
  if (!n || y.size != n || !y.data || (p && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: incompatible training views");
  if (classes < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "DecisionTreeClassifier: response must have at least 2 distinct classes, found %zu", classes);
  const Options opts = options ? *options : datamunge_stats_DecisionTreeClassifierOptions_default();
  if (!opts.max_depth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: max_depth must be at least 1");
  if (classes > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: unrepresented class indices");
  if (n > SIZE_MAX / sizeof(size_t) / 3 || n > SIZE_MAX / sizeof(OrderedRow) ||
      classes > SIZE_MAX / sizeof(double) / 2 || p > SIZE_MAX / sizeof(double) / 2 || p > SIZE_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeClassifier: training dimensions are too large");
  Model* m = datamunge_calloc(1, sizeof *m);
  if (!m) return no_memory();
  m->n = n;
  m->p = p;
  m->k = classes;
  m->criterion = opts.criterion;
  m->labels = datamunge_calloc(2 * n, sizeof *m->labels);
  m->bounds = datamunge_calloc(2 * p, sizeof *m->bounds);
  size_t* rows = datamunge_calloc(3 * n, sizeof *rows);
  Builder b = {.model = m, .x = x, .options = opts, .features = datamunge_calloc(p, sizeof *b.features),
               .ordered = datamunge_calloc(n, sizeof *b.ordered), .counts = datamunge_calloc(2 * classes, sizeof *b.counts)};
  datamunge_status status = DATAMUNGE_OK;
  if (!m->labels || !m->bounds || !rows || !b.features || !b.ordered || !b.counts) {
    status = no_memory();
    goto done;
  }
  b.left = rows + n;
  b.right = rows + 2 * n;
  b.row_base = rows;
  for (size_t j = 0; j < p; ++j) {
    m->bounds[j] = INFINITY;
    m->bounds[p + j] = -INFINITY;
  }
  size_t present = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t label = datamunge_cvec_sz_get(y, i);
    if (label >= classes) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: class index out of range");
      goto done;
    }
    if (b.counts[label] == 0.0) ++present;
    b.counts[label] = 1.0;
    m->labels[i] = label;
    rows[i] = i;
    const double* values = p ? x.data + (ptrdiff_t)i * x.row_stride : NULL;
    for (size_t j = 0; j < p; ++j) {
      const double v = values[(ptrdiff_t)j * x.col_stride];
      if (v < m->bounds[j]) m->bounds[j] = v;
      if (v > m->bounds[p + j]) m->bounds[p + j] = v;
    }
  }
  if (present != classes) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier: unrepresented class indices");
    goto done;
  }
  /* Reuse the sort for narrow designs that will consider every feature repeatedly.
     Keep the per-node sorter for wide and feature-subsampled trees. */
  if (p > 0 && p <= 8 && n <= SIZE_MAX / sizeof *b.presorted / p && n >= opts.min_samples_split &&
      opts.max_depth > 1 && (!opts.max_features || opts.max_features >= p)) {
    b.presorted = datamunge_calloc(n * p, sizeof *b.presorted);
    b.goes_left = datamunge_calloc(n, sizeof *b.goes_left);
    if (!b.presorted || !b.goes_left) {
      status = no_memory();
      goto done;
    }
    for (size_t j = 0; j < p; ++j) order_feature(&b, b.presorted + j * n, rows, n, j);
  }
  datamunge_random_SplitMix64_seed(&b.rng, opts.random_seed);
  status = build_node(&b, rows, n, 0);
  if (status == DATAMUNGE_OK) {
    size_t correct = 0;
    for (size_t i = 0; i < n; ++i) {
      m->labels[n + i] = (size_t)find_leaf(m, row_view(x, i))->value;
      if (m->labels[n + i] == m->labels[i]) ++correct;
    }
    m->accuracy = (double)correct / (double)n;
  }
done:
  datamunge_free(b.goes_left);
  datamunge_free(b.presorted);
  datamunge_free(b.counts);
  datamunge_free(b.ordered);
  datamunge_free(b.features);
  datamunge_free(rows);
  if (status == DATAMUNGE_OK) *out = m;
  else datamunge_stats_DecisionTreeClassifier_free(m);
  return status;
}

void datamunge_stats_DecisionTreeClassifier_free(datamunge_stats_DecisionTreeClassifier* model) {
  if (!model) return;
  for (size_t i = 0; i < model->count; ++i) datamunge_free(model->nodes[i].class_counts);
  datamunge_free(model->nodes);
  datamunge_free(model->labels);
  datamunge_free(model->bounds);
  datamunge_free(model);
}

datamunge_stats_DecisionTreeClassifierView datamunge_stats_DecisionTreeClassifier_view(
    const datamunge_stats_DecisionTreeClassifier* model) {
  if (!model) return (datamunge_stats_DecisionTreeClassifierView){.accuracy = copysign(NAN, -1.0)};
  return (datamunge_stats_DecisionTreeClassifierView){model->nodes, model->count, model->leaves, model->depth,
      model->k, model->p, datamunge_cvec_sz_of(model->labels + model->n, model->n), model->accuracy};
}

datamunge_cvec_sz datamunge_stats_DecisionTreeClassifier_responses(const datamunge_stats_DecisionTreeClassifier* model) {
  return model ? datamunge_cvec_sz_of(model->labels, model->n) : (datamunge_cvec_sz){0};
}

datamunge_status datamunge_stats_DecisionTreeClassifier_predict(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_cmat_f64 x, datamunge_vec_sz labels,
    datamunge_mat_f64 probabilities) {
  const int want_labels = labels.data || labels.size;
  const int want_probs = probabilities.data || probabilities.rows || probabilities.cols;
  if (!model || x.cols != model->p || (x.rows && x.cols && !x.data) ||
      (want_labels && (labels.size != x.rows || (x.rows && !labels.data))) ||
      (want_probs && (probabilities.rows != x.rows || probabilities.cols != model->k ||
                      (x.rows && !probabilities.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::predict: incompatible views");
  for (size_t i = 0; i < x.rows && (want_labels || want_probs); ++i) {
    const Node* leaf = find_leaf(model, row_view(x, i));
    if (want_labels) *datamunge_vec_sz_at(labels, i) = (size_t)leaf->value;
    if (want_probs)
      for (size_t c = 0; c < model->k; ++c)
        *datamunge_mat_f64_at(probabilities, i, c) = leaf->class_counts[c] / (double)leaf->samples;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_DecisionTreeClassifier_predict_row(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_cvec_f64 x, size_t* out) {
  if (!model || !out || (x.size && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::predict_row: incompatible views");
  if (x.size != model->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "DecisionTreeClassifier::predict_row: expected %zu predictor values, got %zu", model->p, x.size);
  *out = (size_t)find_leaf(model, x)->value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_DecisionTreeClassifier_feature_importance(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_vec_f64 out) {
  if (!model || out.size != model->p || (out.size && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::feature_importance: incompatible output");
  for (size_t j = 0; j < out.size; ++j) *datamunge_vec_f64_at(out, j) = 0.0;
  const double total = (double)model->n;
  for (size_t i = 0; i < model->count; ++i) {
    const Node* node = &model->nodes[i];
    if (node->leaf) continue;
    const Node* l = &model->nodes[node->left];
    const Node* r = &model->nodes[node->right];
    const double n = (double)node->samples;
    const double child = ((double)l->samples * l->impurity + (double)r->samples * r->impurity) / n;
    *datamunge_vec_f64_at(out, node->feature) += (n / total) * (node->impurity - child);
  }
  double sum = 0.0;
  for (size_t j = 0; j < out.size; ++j) sum += *datamunge_vec_f64_at(out, j);
  if (sum > 0.0)
    for (size_t j = 0; j < out.size; ++j) *datamunge_vec_f64_at(out, j) /= sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_DecisionTreeClassifier_confusion_matrix(
    const datamunge_stats_DecisionTreeClassifier* model, datamunge_mat_f64 out) {
  if (!model || out.rows != model->k || out.cols != model->k || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::confusion_matrix: incompatible output");
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) *datamunge_mat_f64_at(out, i, j) = 0.0;
  for (size_t r = 0; r < model->n; ++r)
    *datamunge_mat_f64_at(out, model->labels[r], model->labels[model->n + r]) += 1.0;
  return DATAMUNGE_OK;
}

/** @brief Holds labels and child indices throughout diagram construction. */
typedef struct DiagramLabels {
  char detail[100];          /**< Node sample count and impurity. */
  char left[80];             /**< Left edge label. */
  char right[80];            /**< Right edge label. */
  size_t children[2];       /**< Child indices in display order. */
  datamunge_text branches[2];/**< Views into edge labels. */
} DiagramLabels;

/** @brief Formats fixed diagram text with nearest rounding, like the C++ formatter. */
static datamunge_text impurity_label(char* buffer, size_t size, const Node* node, const char* criterion) {
#ifdef FE_TONEAREST
  const int old = fegetround();
  const int changed = old >= 0 && old != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
#endif
  datamunge_text_snprintf(buffer, size, "n = %zu · %s %.3f", node->samples, criterion, node->impurity);
#ifdef FE_TONEAREST
  if (changed) fesetround(old);
#endif
  return datamunge_text_of(buffer);
}

/** @brief Checks that every nonempty borrowed text label has backing storage. */
static int usable_labels(const datamunge_text* labels, size_t n) {
  if (n && !labels) return 0;
  for (size_t i = 0; i < n; ++i)
    if (labels[i].size && !labels[i].data) return 0;
  return 1;
}

datamunge_status datamunge_stats_DecisionTreeClassifier_plot_tree(
    const datamunge_stats_DecisionTreeClassifier* model, const datamunge_text* features, const datamunge_text* classes,
    size_t max_nodes, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::plot_tree: missing output");
  *out = NULL;
  if (!model) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "DecisionTreeClassifier::plot_tree: no fitted nodes");
  if (max_nodes && model->count > max_nodes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeClassifier::plot_tree: complete-node cap exceeded");
  if (!usable_labels(classes, model->k) || !usable_labels(features, model->p))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::plot_tree: missing labels");
  DiagramLabels* labels = datamunge_calloc(model->count, sizeof *labels);
  datamunge_plot_TreeDiagramNode* picture = datamunge_calloc(model->count, sizeof *picture);
  datamunge_status status = labels && picture ? DATAMUNGE_OK : no_memory();
  const char* criterion = model->criterion == DATAMUNGE_STATS_SPLIT_GINI ? "Gini" : "entropy";
  for (size_t i = 0; i < model->count && status == DATAMUNGE_OK; ++i) {
    const Node* node = &model->nodes[i];
    DiagramLabels* label = &labels[i];
    datamunge_plot_TreeDiagramNode* entry = &picture[i];
    *entry = (datamunge_plot_TreeDiagramNode)DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT;
    entry->detail = impurity_label(label->detail, sizeof label->detail, node, criterion);
    entry->shares = node->class_counts;
    entry->n_shares = node->class_count;
    if (node->leaf) {
      const size_t index = (size_t)node->value;
      entry->heading = classes[index];
      entry->fill = datamunge_plot_tint(datamunge_plot_class_color(index), 0.8);
    } else {
      char* cut = NULL;
      status = datamunge_plot_tree_diagram_number(node->threshold, 4, &cut);
      if (status != DATAMUNGE_OK) break;
      datamunge_text_snprintf(label->left, sizeof label->left, "≤ %s", cut);
      datamunge_text_snprintf(label->right, sizeof label->right, "> %s", cut);
      datamunge_free(cut);
      label->children[0] = node->left;
      label->children[1] = node->right;
      label->branches[0] = datamunge_text_of(label->left);
      label->branches[1] = datamunge_text_of(label->right);
      entry->heading = features[node->feature];
      entry->children = label->children;
      entry->n_children = 2;
      entry->branch_labels = label->branches;
      entry->n_branch_labels = 2;
    }
  }
  if (status == DATAMUNGE_OK) {
    datamunge_plot_TreeDiagramOptions opts = datamunge_plot_TreeDiagramOptions_default();
    opts.legend = classes;
    opts.n_legend = model->k;
    opts.max_nodes = 0;
    status = datamunge_plot_tree_diagram(picture, model->count, &opts, out);
  }
  datamunge_free(labels);
  datamunge_free(picture);
  return status;
}

/** @brief One grid prediction in the original traversal order. */
typedef struct GridPoint {
  double x;       /**< Horizontal coordinate in feature units. */
  double y;       /**< Vertical coordinate in feature units. */
  size_t label;   /**< Predicted class index. */
} GridPoint;

/** @brief Class colour mixed three quarters of the way to white using integer truncation. */
static datamunge_plot_RGB region_color(size_t c) {
  datamunge_plot_RGB color = datamunge_plot_class_color(c);
  color.r += (255 - color.r) * 3 / 4;
  color.g += (255 - color.g) * 3 / 4;
  color.b += (255 - color.b) * 3 / 4;
  return color;
}

datamunge_status datamunge_stats_DecisionTreeClassifier_plot_decision_regions(
    const datamunge_stats_DecisionTreeClassifier* model, size_t x, size_t y, const datamunge_text* features,
    const datamunge_text* classes, size_t resolution, datamunge_plot_PlotBuilder* plot) {
  if (!model || model->p != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "DecisionTreeClassifier::plot_decision_regions: model must have exactly 2 predictors");
  if (x >= 2 || y >= 2 || !usable_labels(features, 2) || !usable_labels(classes, model->k) ||
      !plot || !plot->vt || !plot->vt->add_series || !plot->vt->set_text)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeClassifier::plot_decision_regions: incompatible views");
  if (resolution && (resolution > SIZE_MAX / sizeof(GridPoint) / resolution ||
                     resolution > SIZE_MAX / sizeof(double) / 2 / resolution))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DecisionTreeClassifier::plot_decision_regions: grid is too large");
  const size_t count = resolution * resolution;
  GridPoint* grid = datamunge_calloc(count, sizeof *grid);
  double* coords = datamunge_calloc(2 * count, sizeof *coords);
  if (!grid || !coords) {
    datamunge_free(coords);
    datamunge_free(grid);
    return no_memory();
  }
  double x_min = model->bounds[x], x_max = model->bounds[2 + x];
  double y_min = model->bounds[y], y_max = model->bounds[2 + y];
  const double x_pad = fmax(1e-6, (x_max - x_min) * 0.1);
  const double y_pad = fmax(1e-6, (y_max - y_min) * 0.1);
  x_min -= x_pad; x_max += x_pad;
  y_min -= y_pad; y_max += y_pad;
  for (size_t gx = 0; gx < resolution; ++gx) {
    for (size_t gy = 0; gy < resolution; ++gy) {
      const double horizontal = x_min + (x_max - x_min) * (double)gx / (double)(resolution - 1);
      const double vertical = y_min + (y_max - y_min) * (double)gy / (double)(resolution - 1);
      double row[2] = {0};
      row[x] = horizontal;
      row[y] = vertical;
      grid[gx * resolution + gy] = (GridPoint){horizontal, vertical,
          (size_t)find_leaf(model, datamunge_cvec_f64_of(row, 2))->value};
    }
  }
  double* ys = coords + count;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t c = 0; c < model->k; ++c) {
    size_t n = 0;
    for (size_t i = 0; i < count; ++i) {
      if (grid[i].label != c) continue;
      coords[n] = grid[i].x;
      ys[n++] = grid[i].y;
    }
    datamunge_text_buffer label = {0};
    datamunge_text_append(&label, classes[c]);
    datamunge_text_append(&label, datamunge_text_of(" region"));
    status = label.failed ? no_memory() : datamunge_plot_points(plot, coords, n, ys, n,
        datamunge_text_n(label.data, label.size), region_color(c), 3.0);
    datamunge_text_buffer_free(&label);
    if (status != DATAMUNGE_OK) break;
  }
  datamunge_free(coords);
  datamunge_free(grid);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Decision Tree Regions")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, features[x]));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, features[y]);
}
