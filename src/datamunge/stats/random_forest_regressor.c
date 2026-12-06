/** @file random_forest_regressor.c
 *  @brief Bagging, prediction, out-of-bag diagnostics, and leaf-weighted conditional quantiles.
 */
#include <datamunge/stats/random_forest_regressor.h>

#include <datamunge/base/alloc.h>
#include "detail/forest_sampling.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Short name for a fitted regression forest. */
typedef datamunge_stats_RandomForestRegressor Model;
/** @brief Short name for forest fitting options. */
typedef datamunge_stats_RandomForestRegressorOptions Options;
/** @brief Short name for a native regression tree. */
typedef datamunge_stats_DecisionTreeRegressor Tree;
/** @brief Short name for a bag-specific design adapter. */
typedef datamunge_stats_RandomForestFitAdapter FitAdapter;
/** @brief Short name for a query design adapter. */
typedef datamunge_stats_RandomForestQueryAdapter QueryAdapter;

/** @brief Cached data for one weak learner. */
typedef struct ForestTree {
  Tree* tree;                /**< Owned decision tree. */
  size_t* map;               /**< Global to local feature indices, NULL for shared designs. */
  size_t* members;           /**< Borrowed slice of training rows grouped by terminal node. */
  size_t* leaf_offsets;      /**< Start/end offsets of each node's group within members. */
} ForestTree;

/** @brief Sortable training response with an index into the leaf arrays. */
typedef struct Response {
  double y;     /**< Training response value. */
  size_t row;   /**< Training row in original order. */
} Response;

/** @brief Owned fitted forest and cached training diagnostics. */
struct datamunge_stats_RandomForestRegressor {
  ForestTree* trees;       /**< Owned array of trees. */
  size_t count;            /**< Number of allocated tree records. */
  size_t n;                /**< Complete training rows. */
  size_t p;                /**< Full-design predictors. */
  size_t features;         /**< Split feature limit. */
  int custom_design;       /**< Trees use separately resolved design matrices. */
  double* training;        /**< Responses, fitted values, then per-tree out-of-bag RMSE. */
  size_t* members;         /**< Training row memberships in tree-major order. */
  Response* ordered;       /**< Responses sorted by value for conditional quantiles. */
  double oob_rmse;         /**< Final out-of-bag RMSE. */
  double oob_r_squared;    /**< Final out-of-bag R squared. */
};

/** @brief Returns the quiet missing value used for omitted rows. */
static double missing(void) { return copysign(NAN, 1.0); }

/** @brief Records an allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "RandomForestRegressor: out of memory");
}

/** @brief Records an unrepresentable allocation shape. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RandomForestRegressor: dimensions are too large");
}

datamunge_stats_RandomForestRegressorOptions datamunge_stats_RandomForestRegressorOptions_default(void) {
  return (Options){.n_trees = 100, .max_depth = 10, .min_samples_split = 2, .min_samples_leaf = 1,
                   .bootstrap = true, .sample_fraction = 1.0, .seed = 42};
}

datamunge_status datamunge_stats_RandomForestRegressorOptions_check(
    const datamunge_stats_RandomForestRegressorOptions* options) {
  if (!options) return DATAMUNGE_OK;
  if (!options->n_trees)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: n_trees must be at least 1");
  if (options->sample_fraction <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: sample_fraction must be positive");
  return DATAMUNGE_OK;
}

/** @brief Sorts response values, preserving input order for equal values and placing NaNs last. */
static int response_order(const void* a, const void* b) {
  const Response* l = a;
  const Response* r = b;
  const int lhs_missing = isnan(l->y), rhs_missing = isnan(r->y);
  if (lhs_missing != rhs_missing) return (lhs_missing != 0) - (rhs_missing != 0);
  if (l->y < r->y) return -1;
  if (l->y > r->y) return 1;
  return (l->row > r->row) - (l->row < r->row);
}

/** @brief Trains each native tree on its sampled, possibly re-resolved rows. */
static datamunge_status fit_trees(Model* model, datamunge_cmat_f64 x, Options options, const FitAdapter* adapter,
    size_t size, unsigned char* bags) {
  const size_t n = x.rows, p = x.cols;
  size_t* indices = datamunge_calloc(size, sizeof *indices);
  size_t* pool = options.bootstrap ? NULL : datamunge_calloc(n, sizeof *pool);
  double* sample_y = adapter ? NULL : datamunge_calloc(size, sizeof *sample_y);
  double* sample_x = !adapter && p ? datamunge_calloc(size * p, sizeof *sample_x) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!indices || (!options.bootstrap && !pool) || (!adapter && (!sample_y || (p && !sample_x)))) {
    status = no_memory();
    goto done;
  }
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, options.seed);
  datamunge_stats_DecisionTreeRegressorOptions tree = datamunge_stats_DecisionTreeRegressorOptions_default();
  tree.max_depth = options.max_depth;
  tree.min_samples_split = options.min_samples_split;
  tree.min_samples_leaf = options.min_samples_leaf;
  tree.max_features = model->features;
  for (size_t t = 0; t < model->count; ++t) {
    ForestTree* record = &model->trees[t];
    datamunge_stats_detail_draw_bag(indices, pool, n, size, &rng);
    for (size_t r = 0; r < size; ++r) bags[t * n + indices[r]] = 1;
    datamunge_cmat_f64 train_x = datamunge_cmat_f64_of(sample_x, size, p);
    datamunge_cvec_f64 train_y = datamunge_cvec_f64_of(sample_y, size);
    if (adapter) {
      if (p) {
        record->map = datamunge_calloc(p, sizeof *record->map);
        if (!record->map) { status = no_memory(); break; }
        for (size_t j = 0; j < p; ++j) record->map[j] = SIZE_MAX;
      }
      status = adapter->design(adapter->user, t, datamunge_cvec_sz_of(indices, size),
          &train_x, &train_y, datamunge_vec_sz_of(record->map, p));
      if (status != DATAMUNGE_OK) break;
      for (size_t j = 0; j < p; ++j)
        if (record->map[j] != SIZE_MAX && record->map[j] >= train_x.cols) {
          status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: invalid adapter feature index");
          break;
        }
      if (status != DATAMUNGE_OK) break;
    } else {
      for (size_t r = 0; r < size; ++r) {
        sample_y[r] = model->training[indices[r]];
        for (size_t j = 0; j < p; ++j) sample_x[r * p + j] = datamunge_cmat_f64_get(x, indices[r], j);
      }
    }
    tree.random_seed = options.seed * UINT64_C(1000003) + (uint64_t)t * UINT64_C(7919) + UINT64_C(1);
    status = datamunge_stats_DecisionTreeRegressor_create(train_x, train_y, &tree, &record->tree);
    if (status != DATAMUNGE_OK) break;
  }
done:
  datamunge_free(sample_x);
  datamunge_free(sample_y);
  datamunge_free(pool);
  datamunge_free(indices);
  return status;
}

/** @brief Evaluates one tree, expanding optional compact query rows to the original row order. */
static datamunge_status evaluate_tree(const Model* model, size_t t, datamunge_cmat_f64 query,
    const QueryAdapter* adapter, double* predictions, size_t* leaves) {
  datamunge_cmat_f64 x = query;
  datamunge_cvec_sz rows = {0};
  if (adapter) {
    DATAMUNGE_TRY(adapter->design(adapter->user, t, &x, &rows));
    const int identity = !rows.size && x.rows == query.rows;
    if (!identity && (x.rows != rows.size || rows.size > query.rows || (rows.size && !rows.data)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: incompatible query row map");
    for (size_t r = 0; r < rows.size; ++r) {
      const size_t i = datamunge_cvec_sz_get(rows, r);
      if (i >= query.rows || (r && datamunge_cvec_sz_get(rows, r - 1) >= i))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: invalid query row map");
    }
  }
  DATAMUNGE_TRY(datamunge_stats_DecisionTreeRegressor_predict(model->trees[t].tree, x,
      datamunge_vec_f64_of(predictions, predictions ? x.rows : 0), datamunge_vec_sz_of(leaves, leaves ? x.rows : 0)));
  if (adapter && x.rows != query.rows) {
    size_t k = rows.size;
    for (size_t r = query.rows; r-- > 0;) {
      if (k && datamunge_cvec_sz_get(rows, k - 1) == r) {
        --k;
        if (predictions) predictions[r] = predictions[k];
        if (leaves) leaves[r] = leaves[k];
      } else {
        if (predictions) predictions[r] = missing();
        if (leaves) leaves[r] = SIZE_MAX;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Packs training indices into contiguous leaf groups, retaining each group's original row order. */
static void cache_memberships(ForestTree* tree, size_t nodes, const size_t* leaves, size_t n) {
  size_t* offsets = tree->leaf_offsets;
  for (size_t i = 0; i < n; ++i)
    if (leaves[i] != SIZE_MAX) ++offsets[leaves[i]];
  for (size_t node = 1; node < nodes; ++node) offsets[node] += offsets[node - 1];
  offsets[nodes] = offsets[nodes - 1];
  for (size_t i = n; i-- > 0;)
    if (leaves[i] != SIZE_MAX) tree->members[--offsets[leaves[i]]] = i;
}

/** @brief Updates full and out-of-bag averages and caches training leaf membership. */
static datamunge_status fit_diagnostics(Model* model, datamunge_cmat_f64 x,
    const QueryAdapter* adapter, const unsigned char* bags) {
  const size_t n = model->n;
  double* work = datamunge_calloc(2 * n, sizeof *work);
  size_t* counts = datamunge_calloc(3 * n, sizeof *counts);
  if (!work || !counts) {
    datamunge_free(counts);
    datamunge_free(work);
    return no_memory();
  }
  double* fitted = model->training + n;
  double* oob_path = fitted + n;
  double* preds = work;
  double* oob_sum = work + n;
  size_t* all_count = counts;
  size_t* oob_count = counts + n;
  size_t* leaves = counts + 2 * n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t t = 0; t < model->count; ++t) {
    ForestTree* record = &model->trees[t];
    record->members = model->members + t * n;
    const size_t nodes = datamunge_stats_DecisionTreeRegressor_view(record->tree).node_count;
    record->leaf_offsets = datamunge_calloc(nodes + 1, sizeof *record->leaf_offsets);
    if (!record->leaf_offsets) { status = no_memory(); goto done; }
    status = evaluate_tree(model, t, x, adapter, preds, leaves);
    if (status != DATAMUNGE_OK) goto done;
    cache_memberships(record, nodes, leaves, n);
    const unsigned char* bag = bags + t * n;
    for (size_t i = 0; i < n; ++i) {
      if (isnan(preds[i])) continue;
      fitted[i] += preds[i];
      ++all_count[i];
      if (bag[i]) continue;
      oob_sum[i] += preds[i];
      ++oob_count[i];
    }
    double sse = 0.0;
    size_t considered = 0;
    for (size_t i = 0; i < n; ++i) {
      if (!oob_count[i]) continue;
      const double r = model->training[i] - oob_sum[i] / (double)oob_count[i];
      sse += r * r;
      ++considered;
    }
    oob_path[t] = considered ? sqrt(sse / (double)considered) : missing();
  }
  double sum = 0.0, sse = 0.0, tss = 0.0;
  size_t considered = 0;
  for (size_t i = 0; i < n; ++i) {
    fitted[i] = all_count[i] ? fitted[i] / (double)all_count[i] : missing();
    sum += model->training[i];
  }
  const double mean = sum / (double)n;
  for (size_t i = 0; i < n; ++i) {
    if (!oob_count[i]) continue;
    const double dr = model->training[i] - oob_sum[i] / (double)oob_count[i];
    const double dt = model->training[i] - mean;
    sse += dr * dr;
    tss += dt * dt;
    ++considered;
  }
  model->oob_rmse = considered ? sqrt(sse / (double)considered) : missing();
  model->oob_r_squared = considered && tss > 0.0 ? 1.0 - sse / tss : missing();
done:
  datamunge_free(counts);
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_stats_RandomForestRegressor_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_RandomForestRegressorOptions* options, const datamunge_stats_RandomForestFitAdapter* adapter,
    datamunge_stats_RandomForestRegressor** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: missing output");
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_RandomForestRegressorOptions_check(options));
  if (!x.rows || x.rows != y.size || !y.data || (!adapter && x.cols && !x.data) ||
      (adapter && (!adapter->design || !adapter->training.design)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: incompatible training views");
  const Options opts = options ? *options : datamunge_stats_RandomForestRegressorOptions_default();
  if (!adapter && !opts.max_depth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DecisionTreeRegressor: max_depth must be at least 1");
  const size_t n = x.rows, p = x.cols, trees = opts.n_trees;
  if (trees > SIZE_MAX / sizeof(ForestTree) || trees > SIZE_MAX / sizeof(double) ||
      n > (SIZE_MAX / sizeof(double) - trees) / 2 || n > SIZE_MAX / sizeof(size_t) / trees ||
      n > SIZE_MAX / sizeof(size_t) / 3 || n > SIZE_MAX / sizeof(Response) || p > SIZE_MAX / sizeof(size_t))
    return too_large();
  const double rounded = round(opts.sample_fraction * (double)n);
  const double draws = rounded > 1.0 ? rounded : 1.0;
  const double capped = !opts.bootstrap && draws > (double)n ? (double)n : draws;
  if (capped >= (double)(SIZE_MAX / sizeof(size_t)) ||
      (!adapter && p && capped >= (double)(SIZE_MAX / sizeof(double) / p)))
    return too_large();
  const size_t size = (size_t)capped;

  Model* model = datamunge_calloc(1, sizeof *model);
  if (!model) return no_memory();
  model->n = n;
  model->p = p;
  model->custom_design = adapter != NULL;
  model->features = opts.max_features;
  if (!model->features) {
    model->features = (size_t)((double)p / 3.0);
    if (!model->features) model->features = 1;
  }
  if (model->features > p) model->features = p;
  model->trees = datamunge_calloc(trees, sizeof *model->trees);
  if (model->trees) model->count = trees;
  model->training = datamunge_calloc(2 * n + trees, sizeof *model->training);
  model->members = datamunge_calloc(trees * n, sizeof *model->members);
  model->ordered = datamunge_calloc(n, sizeof *model->ordered);
  unsigned char* bags = datamunge_calloc(trees * n, sizeof *bags);
  datamunge_status status = DATAMUNGE_OK;
  if (!model->trees || !model->training || !model->members || !model->ordered || !bags) {
    status = no_memory();
  } else {
    for (size_t i = 0; i < n; ++i) {
      model->training[i] = datamunge_cvec_f64_get(y, i);
      model->ordered[i] = (Response){model->training[i], i};
    }
    qsort(model->ordered, n, sizeof *model->ordered, response_order);
    status = fit_trees(model, x, opts, adapter, size, bags);
    if (status == DATAMUNGE_OK) status = fit_diagnostics(model, x, adapter ? &adapter->training : NULL, bags);
  }
  datamunge_free(bags);
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_stats_RandomForestRegressor_free(model);
  return status;
}

void datamunge_stats_RandomForestRegressor_free(datamunge_stats_RandomForestRegressor* model) {
  if (!model) return;
  for (size_t t = 0; t < model->count; ++t) {
    ForestTree* tree = &model->trees[t];
    datamunge_stats_DecisionTreeRegressor_free(tree->tree);
    datamunge_free(tree->map);
    datamunge_free(tree->leaf_offsets);
  }
  datamunge_free(model->trees);
  datamunge_free(model->training);
  datamunge_free(model->members);
  datamunge_free(model->ordered);
  datamunge_free(model);
}

datamunge_stats_RandomForestRegressorView datamunge_stats_RandomForestRegressor_view(
    const datamunge_stats_RandomForestRegressor* model) {
  if (!model) return (datamunge_stats_RandomForestRegressorView){0};
  return (datamunge_stats_RandomForestRegressorView){
      model->p, model->features, model->count, datamunge_cvec_f64_of(model->training + model->n, model->n),
      datamunge_cvec_f64_of(model->training + 2 * model->n, model->count), model->oob_rmse, model->oob_r_squared};
}

const datamunge_stats_DecisionTreeRegressor* datamunge_stats_RandomForestRegressor_tree(
    const datamunge_stats_RandomForestRegressor* model, size_t tree) {
  return model && tree < model->count ? model->trees[tree].tree : NULL;
}

/** @brief Checks whether a query can be evaluated against the fitted tree designs. */
static int query_compatible(const Model* model, datamunge_cmat_f64 x, const QueryAdapter* adapter) {
  return model && x.cols == model->p &&
      (adapter ? adapter->design != NULL : !model->custom_design && (!x.rows || !x.cols || x.data));
}

datamunge_status datamunge_stats_RandomForestRegressor_predict(
    const datamunge_stats_RandomForestRegressor* model, datamunge_cmat_f64 x,
    const datamunge_stats_RandomForestQueryAdapter* adapter, datamunge_vec_f64 mean, datamunge_mat_f64 trees) {
  const int want_mean = mean.data || mean.size;
  const int want_trees = trees.data || trees.rows || trees.cols;
  if (!query_compatible(model, x, adapter) ||
      (want_mean && (mean.size != x.rows || (x.rows && !mean.data))) ||
      (want_trees && (trees.rows != x.rows || trees.cols != model->count || (x.rows && !trees.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor::predict: incompatible views");
  const size_t n = x.rows;
  if ((!n || (!want_mean && !want_trees)) && !adapter) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double) / 2 || n > SIZE_MAX / sizeof(size_t)) return too_large();
  double* work = datamunge_calloc(want_mean ? 2 * n : n, sizeof *work);
  size_t* count = want_mean ? datamunge_calloc(n, sizeof *count) : NULL;
  if (!work || (want_mean && !count)) {
    datamunge_free(count);
    datamunge_free(work);
    return no_memory();
  }
  double* sum = want_mean ? work + n : NULL;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t t = 0; t < model->count; ++t) {
    status = evaluate_tree(model, t, x, adapter, work, NULL);
    if (status != DATAMUNGE_OK) break;
    for (size_t i = 0; i < n; ++i) {
      if (want_trees) *datamunge_mat_f64_at(trees, i, t) = work[i];
      if (want_mean && !isnan(work[i])) {
        sum[i] += work[i];
        ++count[i];
      }
    }
  }
  if (status == DATAMUNGE_OK && want_mean)
    for (size_t i = 0; i < n; ++i) *datamunge_vec_f64_at(mean, i) = count[i] ? sum[i] / (double)count[i] : missing();
  datamunge_free(count);
  datamunge_free(work);
  return status;
}

/** @brief Computes weighted quantiles for one query row in training and tree order. */
static void write_quantiles(const Model* model, const size_t* query, size_t row, size_t rows,
    datamunge_cvec_f64 probabilities, datamunge_cvec_sz order, datamunge_mat_f64 out, double* weights) {
  const size_t m = model->n;
  memset(weights, 0, m * sizeof *weights);
  size_t used = 0;
  for (size_t t = 0; t < model->count; ++t) {
    const ForestTree* tree = &model->trees[t];
    const size_t leaf = query[t * rows + row];
    if (leaf == SIZE_MAX) continue;
    const size_t start = tree->leaf_offsets[leaf], end = tree->leaf_offsets[leaf + 1];
    if (start == end) continue;
    ++used;
    const double share = 1.0 / (double)(end - start);
    const size_t* members = tree->members;
    for (size_t i = start; i < end; ++i) weights[members[i]] += share;
  }
  if (used)
    for (size_t i = 0; i < m; ++i) weights[i] /= (double)used;
  for (size_t k = 0; k < probabilities.size; ++k) {
    double value = missing();
    if (used) {
      const size_t last = order.size ? datamunge_cvec_sz_get(order, m - 1) : model->ordered[m - 1].row;
      value = model->training[last];
      const double probability = datamunge_cvec_f64_get(probabilities, k);
      double cumulative = 0.0;
      for (size_t j = 0; j < m; ++j) {
        const size_t i = order.size ? datamunge_cvec_sz_get(order, j) : model->ordered[j].row;
        const double w = weights[i];
        cumulative += w;
        if (cumulative >= probability - 1e-12 && w > 0.0) {
          value = model->training[i];
          break;
        }
      }
    }
    *datamunge_mat_f64_at(out, row, k) = value;
  }
}

/** @brief Verifies the shape and uniqueness of a caller-specified response permutation. */
static datamunge_status check_order(datamunge_cvec_sz order, size_t n) {
  if (!order.size) return DATAMUNGE_OK;
  if (order.size != n || !order.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: incompatible response order");
  unsigned char* seen = datamunge_calloc(n, sizeof *seen);
  if (!seen) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t j = 0; j < n; ++j) {
    const size_t i = datamunge_cvec_sz_get(order, j);
    if (i >= n || seen[i]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor: response order must be a permutation");
      break;
    }
    seen[i] = 1;
  }
  datamunge_free(seen);
  return status;
}

datamunge_status datamunge_stats_RandomForestRegressor_predict_quantiles(
    const datamunge_stats_RandomForestRegressor* model, datamunge_cmat_f64 x,
    const datamunge_stats_RandomForestQueryAdapter* adapter, datamunge_cvec_f64 probabilities,
    datamunge_cvec_sz response_order, datamunge_mat_f64 out) {
  if (probabilities.size && !probabilities.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor::predict_quantiles: missing probabilities");
  for (size_t k = 0; k < probabilities.size; ++k) {
    const double p = datamunge_cvec_f64_get(probabilities, k);
    if (!(p >= 0.0 && p <= 1.0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor::predict_quantiles: probabilities must lie in [0, 1]");
  }
  if (!query_compatible(model, x, adapter) || out.rows != x.rows || out.cols != probabilities.size ||
      (out.rows && out.cols && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor::predict_quantiles: incompatible views");
  DATAMUNGE_TRY(check_order(response_order, model->n));
  if (!x.rows && !adapter) return DATAMUNGE_OK;
  if (x.rows > SIZE_MAX / sizeof(size_t) / model->count) return too_large();
  size_t* query = datamunge_calloc(x.rows * model->count, sizeof *query);
  double* weights = datamunge_calloc(model->n, sizeof *weights);
  if (!query || !weights) {
    datamunge_free(weights);
    datamunge_free(query);
    return no_memory();
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t t = 0; t < model->count; ++t) {
    status = evaluate_tree(model, t, x, adapter, NULL, query + t * x.rows);
    if (status != DATAMUNGE_OK) break;
  }
  if (status == DATAMUNGE_OK)
    for (size_t r = 0; r < x.rows; ++r) write_quantiles(model, query, r, x.rows, probabilities, response_order, out, weights);
  datamunge_free(weights);
  datamunge_free(query);
  return status;
}

datamunge_status datamunge_stats_RandomForestRegressor_feature_importance(
    const datamunge_stats_RandomForestRegressor* model, datamunge_vec_f64 out) {
  if (!model || out.size != model->p || (out.size && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RandomForestRegressor::feature_importance: incompatible output");
  if (!model->p) return DATAMUNGE_OK;
  size_t capacity = 0;
  for (size_t t = 0; t < model->count; ++t) {
    const size_t p = datamunge_stats_DecisionTreeRegressor_view(model->trees[t].tree).predictors;
    if (p > capacity) capacity = p;
  }
  double* sums = datamunge_calloc(model->p, sizeof *sums);
  double* values = datamunge_calloc(capacity, sizeof *values);
  size_t* counts = datamunge_calloc(model->p, sizeof *counts);
  datamunge_status status = DATAMUNGE_OK;
  if (!sums || !values || !counts) {
    status = no_memory();
    goto done;
  }
  for (size_t t = 0; t < model->count; ++t) {
    const ForestTree* tree = &model->trees[t];
    const size_t p = datamunge_stats_DecisionTreeRegressor_view(tree->tree).predictors;
    status = datamunge_stats_DecisionTreeRegressor_feature_importance(tree->tree, datamunge_vec_f64_of(values, p));
    if (status != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < model->p; ++j) {
      const size_t column = tree->map ? tree->map[j] : j;
      if (column == SIZE_MAX) continue;
      sums[j] += values[column];
      ++counts[j];
    }
  }
  double total = 0.0;
  for (size_t j = 0; j < model->p; ++j) {
    if (counts[j]) sums[j] /= (double)counts[j];
    total += sums[j];
  }
  for (size_t j = 0; j < model->p; ++j) *datamunge_vec_f64_at(out, j) = total > 0.0 ? sums[j] / total : sums[j];
done:
  datamunge_free(counts);
  datamunge_free(values);
  datamunge_free(sums);
  return status;
}

datamunge_stats_RandomForestRegressorDiagnostics datamunge_stats_RandomForestRegressor_diagnostics(
    const datamunge_stats_RandomForestRegressor* model) {
  if (!model) return (datamunge_stats_RandomForestRegressorDiagnostics){1.0, copysign(NAN, -1.0)};
  const double* y = model->training;
  const double* fitted = y + model->n;
  double sum = 0.0, tss = 0.0, rss = 0.0;
  for (size_t i = 0; i < model->n; ++i) sum += y[i];
  const double mean = sum / (double)model->n;
  for (size_t i = 0; i < model->n; ++i) {
    const double dr = y[i] - fitted[i], dt = y[i] - mean;
    tss += dt * dt;
    rss += dr * dr;
  }
  return (datamunge_stats_RandomForestRegressorDiagnostics){tss > 0.0 ? 1.0 - rss / tss : 1.0, sqrt(rss / (double)model->n)};
}
