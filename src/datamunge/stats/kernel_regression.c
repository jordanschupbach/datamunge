/** @file kernel_regression.c
 *  @brief Native radial local averages, conditional bandwidth search and diagnostics.
 */
#include <datamunge/stats/kernel_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/interval_layers.h>
#include <datamunge/stats/regression_plots.h>

#include <math.h>
#include <stdint.h>

/** @brief Propagates the first error through local workspace cleanup. */
#define TRY(expression) do { status = (expression); if (status != DATAMUNGE_OK) goto done; } while (0)
/** @brief Borrows packed numeric storage. */
#define CV(data, n) datamunge_cvec_f64_of(data, n)
/** @brief Reads a strided double view. */
#define GET(v, i) datamunge_cvec_f64_get(v, i)
/** @brief Borrows a literal as text. */
#define TEXT(s) datamunge_text_of(s)

/** @brief Read-only fitted data and their backing allocations. */
struct datamunge_stats_KernelRegression {
  datamunge_stats_KernelRegressionView view; /**< Borrowed results and model dimensions. */
  datamunge_stats_KernelRegressionKernel kernel; /**< Radial weighting kernel. */
  double baseline;    /**< Training-only response mean. */
  double* x;          /**< Packed standardized training design. */
  double* features;   /**< Predictor means, scales, minima and maxima. */
  double* training;   /**< Packed columns for response and five training diagnostics. */
  double* bandwidths; /**< Grid, complete objectives and conditional objectives. */
  size_t* cv_count;   /**< Covered training rows per candidate. */
};

/** @brief Reused workspace for one query's distances and unnormalized weights. */
typedef struct Workspace {
  long double* distance; /**< Distance in standardized design units. */
  long double* weight;   /**< Temporary log or raw weights. */
} Workspace;

/** @brief Positive quiet NaN used by the historical C++ API, independent of the C compiler's NAN. */
static double missing_value(void) {
  return copysign(NAN, 1.0);
}

/** @brief Reports an unaddressable model or query workspace. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KernelRegression: workspace exceeds storage capacity");
}

/** @brief Reports an allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "KernelRegression: out of memory");
}

datamunge_stats_KernelRegressionOptions datamunge_stats_KernelRegressionOptions_default(void) {
  return (datamunge_stats_KernelRegressionOptions){
      .kernel = DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN, .bandwidth = -1, .n_bandwidth = 50, .standardize = true};
}

datamunge_status datamunge_stats_KernelRegressionOptions_check(const datamunge_stats_KernelRegressionOptions* o) {
  if (!o) return DATAMUNGE_OK;
  if (!isfinite(o->bandwidth) || o->bandwidth == 0 || !o->n_bandwidth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "KernelRegression: finite nonzero bandwidth and positive grid size required");
  switch (o->kernel) {
    case DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN:
    case DATAMUNGE_STATS_KERNEL_REGRESSION_EPANECHNIKOV:
    case DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM:
    case DATAMUNGE_STATS_KERNEL_REGRESSION_TRIANGULAR:
      return DATAMUNGE_OK;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: invalid kernel");
  }
}

const char* datamunge_stats_KernelRegressionKernel_name(datamunge_stats_KernelRegressionKernel kernel) {
  switch (kernel) {
    case DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN:     return "gaussian";
    case DATAMUNGE_STATS_KERNEL_REGRESSION_EPANECHNIKOV: return "epanechnikov";
    case DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM:      return "uniform";
    case DATAMUNGE_STATS_KERNEL_REGRESSION_TRIANGULAR:   return "triangular";
    default:                                          return "invalid";
  }
}

void datamunge_stats_KernelRegression_free(datamunge_stats_KernelRegression* m) {
  if (!m) return;
  datamunge_free(m->x);
  datamunge_free(m->features);
  datamunge_free(m->training);
  datamunge_free(m->bandwidths);
  datamunge_free(m->cv_count);
  datamunge_free(m);
}

/** @brief Computes errors on exactly the covered response subset and against a fixed baseline. */
static datamunge_stats_KernelRegressionErrors errors(datamunge_cvec_f64 actual, datamunge_cvec_f64 predicted,
    double baseline) {
  size_t count = 0;
  long double mean = 0;
  double first = 0;
  bool constant = true;
  for (size_t i = 0; i < actual.size; ++i) {
    if (!isfinite(GET(predicted, i))) continue;
    const double y = GET(actual, i);
    if (!count) first = y;
    else if (y != first) constant = false;
    mean += y;
    ++count;
  }
  if (!count) {
    const double missing = missing_value();
    return (datamunge_stats_KernelRegressionErrors){0, actual.size ? 0 : missing, missing, missing, missing, missing, missing};
  }
  mean /= count;
  long double sse = 0, absolute = 0, tss = 0, baseline_sse = 0;
  for (size_t i = 0; i < actual.size; ++i) {
    const double fit = GET(predicted, i);
    if (!isfinite(fit)) continue;
    const long double y = GET(actual, i), e = y - fit, d = y - mean, b = y - baseline;
    sse += e * e;
    absolute += fabsl(e);
    tss += d * d;
    baseline_sse += b * b;
  }
  return (datamunge_stats_KernelRegressionErrors){count, (double)count / actual.size, (double)(sse / count),
      (double)sqrtl(sse / count), (double)(absolute / count),
      !constant && tss > 0 ? (double)(1 - sse / tss) : missing_value(), (double)sqrtl(baseline_sse / count)};
}

/** @brief Applies the training-derived feature centering and scaling in extended precision. */
static double standardize(const datamunge_stats_KernelRegression* m, size_t j, double value) {
  return (double)(((long double)value - m->features[j]) / m->features[m->view.predictors + j]);
}

/** @brief Validates training values and freezes predictor moments and the baseline. */
static datamunge_status preprocess(datamunge_stats_KernelRegression* m, datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    bool scale_features) {
  const size_t n = x.rows, p = x.cols;
  long double response_mean = 0;
  for (size_t i = 0; i < n; ++i) {
    const double yi = GET(y, i);
    if (!isfinite(yi)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: retained responses must be finite");
    m->training[i] = yi;
    response_mean += (long double)yi / n;
  }
  m->baseline = (double)response_mean;
  double *means = m->features, *scales = means + p, *minima = scales + p, *maxima = minima + p;
  for (size_t j = 0; j < p; ++j) {
    minima[j] = INFINITY;
    maxima[j] = -INFINITY;
    means[j] = 0;
    scales[j] = 1;
    long double mean = 0;
    for (size_t i = 0; i < n; ++i) {
      const double value = datamunge_cmat_f64_get(x, i, j);
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: retained predictors must be finite");
      mean += (long double)value / n;
      if (value < minima[j]) minima[j] = value;
      if (value > maxima[j]) maxima[j] = value;
    }
    if (!scale_features) continue;
    if (minima[j] == maxima[j]) {
      means[j] = minima[j];
      continue;
    }
    long double ss = 0;
    for (size_t i = 0; i < n; ++i) {
      const long double delta = datamunge_cmat_f64_get(x, i, j) - mean;
      ss += delta * delta;
    }
    means[j] = (double)mean;
    scales[j] = (double)sqrtl(ss / n);
    if (!isfinite(scales[j]) || scales[j] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: unrepresentable predictor scale");
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const double value = standardize(m, j, datamunge_cmat_f64_get(x, i, j));
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: unrepresentable standardized design");
      m->x[i * p + j] = value;
    }
  return DATAMUNGE_OK;
}

/** @brief Finds the first nearest training row and stores all nonexcluded distances. */
static size_t distances(const datamunge_stats_KernelRegression* m, const double* query, size_t exclude,
    Workspace work, long double* nearest) {
  const size_t n = m->view.observations, p = m->view.predictors;
  size_t anchor = n;
  *nearest = INFINITY;
  for (size_t i = 0; i < n; ++i) {
    if (i == exclude) continue;
    long double d = 0;
    for (size_t j = 0; j < p; ++j) d = hypotl(d, (long double)query[j] - m->x[i * p + j]);
    work.distance[i] = d;
    if (d < *nearest) {
      *nearest = d;
      anchor = i;
    }
  }
  return anchor;
}

/** @brief Computes relative Gaussian weights, preserving the maximum across retained rows. */
static datamunge_status gaussian_weights(const datamunge_stats_KernelRegression* m, const double* query,
    size_t anchor, size_t exclude, double h, long double* weight) {
  const size_t n = m->view.observations, p = m->view.predictors;
  if (anchor == n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "KernelRegression: relative Gaussian weight geometry is not representable");
  long double maximum = -INFINITY;
  for (size_t i = 0; i < n; ++i) {
    if (i == exclude) continue;
    long double norm_delta = 0, dot_delta = 0;
    for (size_t j = 0; j < p; ++j) {
      const long double a = m->x[anchor * p + j], b = m->x[i * p + j], delta = b - a;
      norm_delta += delta * (a + b);
      dot_delta += delta * query[j];
    }
    const long double log_weight = -(norm_delta - 2 * dot_delta) / (long double)h / h / 2;
    if (!isfinite(log_weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
          "KernelRegression: relative Gaussian weight geometry is not representable");
    weight[i] = log_weight;
    if (log_weight > maximum) maximum = log_weight;
  }
  for (size_t i = 0; i < n; ++i)
    weight[i] = i == exclude ? 0 : expl(weight[i] - maximum);
  return DATAMUNGE_OK;
}

/** @brief Evaluates a compact radial kernel at a nonnegative scaled distance. */
static long double compact_weight(datamunge_stats_KernelRegressionKernel kernel, long double u) {
  if (u > 1) return 0;
  switch (kernel) {
    case DATAMUNGE_STATS_KERNEL_REGRESSION_EPANECHNIKOV: return .75L * (1 - u * u);
    case DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM:      return 1;
    case DATAMUNGE_STATS_KERNEL_REGRESSION_TRIANGULAR:   return 1 - u;
    default:                                          return 0;
  }
}

/** @brief Fills a requested weight row with the missing-result marker. */
static void missing_weights(datamunge_vec_f64 weights) {
  for (size_t i = 0; i < weights.size; ++i) *datamunge_vec_f64_at(weights, i) = missing_value();
}

/** @brief Computes a local mean, optional weights, and optional training self-weight. */
static datamunge_status local_fit(const datamunge_stats_KernelRegression* m, const double* query, double h,
    size_t exclude, Workspace work, datamunge_vec_f64 weights, size_t self, double* leverage,
    datamunge_stats_KernelRegressionPrediction* result) {
  const size_t n = m->view.observations;
  long double nearest;
  const size_t anchor = distances(m, query, exclude, work, &nearest);
  *result = (datamunge_stats_KernelRegressionPrediction){
      missing_value(), 0, missing_value(), (double)nearest, DATAMUNGE_STATS_KERNEL_REGRESSION_NO_SUPPORT};
  if (m->kernel == DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN) {
    DATAMUNGE_TRY(gaussian_weights(m, query, anchor, exclude, h, work.weight));
  } else {
    for (size_t i = 0; i < n; ++i)
      work.weight[i] = i == exclude ? 0 : compact_weight(m->kernel, work.distance[i] / h);
  }
  long double total = 0;
  for (size_t i = 0; i < n; ++i) total += work.weight[i];
  if (!(total > 0)) {
    missing_weights(weights);
    if (leverage) *leverage = missing_value();
    return DATAMUNGE_OK;
  }
  long double prediction = 0, square_sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double w = work.weight[i] / total;
    const double rounded = (double)w;
    if (weights.size) *datamunge_vec_f64_at(weights, i) = rounded;
    if (i == self && leverage) *leverage = rounded;
    prediction += w * m->training[i];
    square_sum += w * w;
    if (rounded > 0) ++result->positive_weights;
  }
  result->prediction = (double)prediction;
  result->effective_n = (double)(1 / square_sum);
  if (isfinite(result->prediction)) result->state = DATAMUNGE_STATS_KERNEL_REGRESSION_OK;
  return DATAMUNGE_OK;
}

/** @brief Initializes explicit/default candidates and selects the first complete finite minimum. */
static datamunge_status select_bandwidth(datamunge_stats_KernelRegression* m,
    datamunge_stats_KernelRegressionOptions opts, Workspace work, double* prediction) {
  const size_t count = m->view.bandwidth_grid.size, n = m->view.observations, p = m->view.predictors;
  double *grid = m->bandwidths, *objective = grid + count, *conditional = objective + count;
  if (opts.bandwidth_candidates.size) {
    if (!opts.bandwidth_candidates.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: CV candidates must be positive and finite");
    for (size_t k = 0; k < count; ++k) grid[k] = GET(opts.bandwidth_candidates, k);
  } else {
    const double low = .01 * sqrt((double)p), high = 2 * sqrt((double)p);
    for (size_t k = 0; k < count; ++k) {
      const double t = count == 1 ? 0 : (double)k / (count - 1);
      grid[k] = exp(log(low) + t * (log(high) - log(low)));
    }
  }
  for (size_t k = 0; k < count; ++k)
    if (!isfinite(grid[k]) || grid[k] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: CV candidates must be positive and finite");
  double best = INFINITY;
  for (size_t k = 0; k < count; ++k) {
    for (size_t i = 0; i < n; ++i) {
      datamunge_stats_KernelRegressionPrediction fit;
      DATAMUNGE_TRY(local_fit(m, m->x + i * p, grid[k], i, work, (datamunge_vec_f64){0}, n, NULL, &fit));
      prediction[i] = fit.prediction;
    }
    const datamunge_stats_KernelRegressionErrors e = errors(m->view.observed, CV(prediction, n), m->baseline);
    m->cv_count[k] = e.n;
    conditional[k] = e.mse;
    objective[k] = e.n == n && isfinite(e.mse) ? e.mse : INFINITY;
    if (objective[k] < best) {
      best = objective[k];
      m->view.bandwidth = grid[k];
    }
  }
  if (!isfinite(best))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
        "KernelRegression: no bandwidth has complete finite leave-one-out coverage; supply a "
        "broader candidate grid or a fixed bandwidth and inspect coverage");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRegression_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_KernelRegressionOptions* options, datamunge_stats_KernelRegression** out) {
  DATAMUNGE_TRY(datamunge_stats_KernelRegressionOptions_check(options));
  const datamunge_stats_KernelRegressionOptions opts =
      options ? *options : datamunge_stats_KernelRegressionOptions_default();
  const size_t n = x.rows, p = x.cols, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n < 2 || !p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: at least two complete rows and one predictor required");
  if (!out || !x.data || !y.data || y.size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: mismatched training data or missing output");
  const bool selected = opts.bandwidth < 0;
  const size_t c = selected ? (opts.bandwidth_candidates.size ? opts.bandwidth_candidates.size : opts.n_bandwidth) : 0;
  if (p > max / n || p > max / 4 || n > max / 6 || c > max / 3 ||
      c > (size_t)PTRDIFF_MAX / sizeof(size_t) || n > (size_t)PTRDIFF_MAX / sizeof(long double) / 2)
    return too_large();

  datamunge_stats_KernelRegression* m = datamunge_calloc(1, sizeof(*m));
  if (!m) return no_memory();
  long double* temp = datamunge_alloc(2 * n * sizeof(*temp));
  m->x = datamunge_alloc(n * p * sizeof(double));
  m->features = datamunge_alloc(4 * p * sizeof(double));
  m->training = datamunge_alloc(6 * n * sizeof(double));
  if (selected) {
    m->bandwidths = datamunge_alloc(3 * c * sizeof(double));
    m->cv_count = datamunge_alloc(c * sizeof(size_t));
  }
  datamunge_status status;
  if (!temp || !m->x || !m->features || !m->training || (selected && (!m->bandwidths || !m->cv_count))) {
    status = no_memory();
    goto done;
  }

  double *observed = m->training, *fitted = observed + n, *full = fitted + n;
  double *leverage = full + n, *effective = leverage + n, *loo_effective = effective + n;
  m->kernel = opts.kernel;
  m->view = (datamunge_stats_KernelRegressionView){
      .observations = n, .predictors = p, .bandwidth = opts.bandwidth, .selected = selected,
      .feature_mean = CV(m->features, p), .feature_scale = CV(m->features + p, p), .observed = CV(observed, n),
      .fitted = CV(fitted, n), .full_fitted = CV(full, n), .leverage = CV(leverage, n),
      .effective_n = CV(effective, n), .loo_effective_n = CV(loo_effective, n),
      .bandwidth_grid = CV(m->bandwidths, c), .cv_mse = CV(selected ? m->bandwidths + c : NULL, c)};
  const Workspace work = {temp, temp + n};
  TRY(preprocess(m, x, y, opts.standardize));
  if (selected) TRY(select_bandwidth(m, opts, work, fitted));
  for (size_t i = 0; i < n; ++i) {
    datamunge_stats_KernelRegressionPrediction f, loo;
    TRY(local_fit(m, m->x + i * p, m->view.bandwidth, n, work, (datamunge_vec_f64){0}, i, leverage + i, &f));
    TRY(local_fit(m, m->x + i * p, m->view.bandwidth, i, work, (datamunge_vec_f64){0}, n, NULL, &loo));
    full[i] = f.prediction;
    fitted[i] = loo.prediction;
    effective[i] = f.effective_n;
    loo_effective[i] = loo.effective_n;
  }
  *out = m;
done:
  datamunge_free(temp);
  if (status != DATAMUNGE_OK) datamunge_stats_KernelRegression_free(m);
  return status;
}

datamunge_stats_KernelRegressionView datamunge_stats_KernelRegression_view(const datamunge_stats_KernelRegression* m) {
  return m->view;
}

datamunge_status datamunge_stats_KernelRegression_training_residuals(const datamunge_stats_KernelRegression* m,
    datamunge_vec_f64 out) {
  if (!m || out.size != m->view.observations || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: residual output shape mismatch");
  for (size_t i = 0; i < out.size; ++i)
    *datamunge_vec_f64_at(out, i) = GET(m->view.observed, i) - GET(m->view.fitted, i);
  return DATAMUNGE_OK;
}

/** @brief Returns the requested weight row, or an empty vector when weights are omitted. */
static datamunge_vec_f64 weight_row(datamunge_mat_f64 weights, size_t i) {
  if (!weights.data) return (datamunge_vec_f64){0};
  return (datamunge_vec_f64){datamunge_mat_f64_at(weights, i, 0), weights.cols, weights.col_stride};
}

datamunge_status datamunge_stats_KernelRegression_predict_rows(const datamunge_stats_KernelRegression* m,
    size_t rows, datamunge_stats_KernelRegressionFeatureAt feature_at, void* context,
    datamunge_stats_KernelRegressionPrediction* predictions, datamunge_mat_f64 weights) {
  if (!m || (rows && !feature_at) ||
      ((weights.data || weights.rows || weights.cols) &&
       (weights.rows != rows || weights.cols != m->view.observations || (rows && !weights.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: query or weight output shape mismatch");
  if (!rows) return DATAMUNGE_OK;
  const size_t n = m->view.observations, p = m->view.predictors;
  double* query = datamunge_alloc(p * sizeof(*query));
  long double* temp = datamunge_alloc(2 * n * sizeof(*temp));
  datamunge_status status = DATAMUNGE_OK;
  if (!query || !temp) { status = no_memory(); goto done; }
  const Workspace work = {temp, temp + n};
  for (size_t i = 0; i < rows; ++i) {
    datamunge_stats_KernelRegressionPrediction result = {missing_value(), 0, missing_value(), missing_value(), DATAMUNGE_STATS_KERNEL_REGRESSION_OK};
    for (size_t j = 0; j < p; ++j) {
      double value;
      bool present;
      TRY(feature_at(context, i, j, &value, &present));
      if (!present) {
        result.state = DATAMUNGE_STATS_KERNEL_REGRESSION_MISSING_PREDICTOR;
        break;
      }
      if (!isfinite(value)) {
        result.state = DATAMUNGE_STATS_KERNEL_REGRESSION_NONFINITE_PREDICTOR;
        break;
      }
      query[j] = standardize(m, j, value);
      if (!isfinite(query[j])) {
        result.state = DATAMUNGE_STATS_KERNEL_REGRESSION_NONFINITE_PREDICTOR;
        break;
      }
    }
    const datamunge_vec_f64 row = weight_row(weights, i);
    if (result.state == DATAMUNGE_STATS_KERNEL_REGRESSION_OK) {
      TRY(local_fit(m, query, m->view.bandwidth, n, work, row, n, NULL, &result));
    } else {
      missing_weights(row);
    }
    if (predictions) predictions[i] = result;
  }
done:
  datamunge_free(temp);
  datamunge_free(query);
  return status;
}

/** @brief Supplies one raw coordinate of a strided matrix. */
static datamunge_status matrix_feature(void* context, size_t row, size_t column, double* out, bool* present) {
  *out = datamunge_cmat_f64_get(*(const datamunge_cmat_f64*)context, row, column);
  *present = true;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRegression_predict(const datamunge_stats_KernelRegression* m,
    datamunge_cmat_f64 x, datamunge_stats_KernelRegressionPrediction* predictions, datamunge_mat_f64 weights) {
  if (!m || (x.cols != m->view.predictors && (x.rows || x.cols)) || (x.rows && !x.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: query or weight output shape mismatch");
  return datamunge_stats_KernelRegression_predict_rows(m, x.rows, matrix_feature, &x, predictions, weights);
}

datamunge_status datamunge_stats_KernelRegression_smoothing_matrix(const datamunge_stats_KernelRegression* m,
    datamunge_mat_f64 out) {
  if (!m || !out.data || out.rows != m->view.observations || out.cols != m->view.observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: smoothing matrix output shape mismatch");
  const size_t n = m->view.observations, p = m->view.predictors;
  long double* temp = datamunge_alloc(2 * n * sizeof(*temp));
  if (!temp) return no_memory();
  const Workspace work = {temp, temp + n};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    datamunge_stats_KernelRegressionPrediction fit;
    TRY(local_fit(m, m->x + i * p, m->view.bandwidth, n, work, weight_row(out, i), n, NULL, &fit));
  }
done:
  datamunge_free(temp);
  return status;
}

datamunge_status datamunge_stats_KernelRegression_score(const datamunge_stats_KernelRegression* m,
    datamunge_cvec_f64 actual, datamunge_cvec_f64 predicted, datamunge_stats_KernelRegressionErrors* out) {
  if (!m || !out || actual.size != predicted.size || (actual.size && (!actual.data || !predicted.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression::score: score shape mismatch");
  for (size_t i = 0; i < actual.size; ++i)
    if (!isfinite(GET(actual, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression::score: observed responses must be finite");
  *out = errors(actual, predicted, m->baseline);
  return DATAMUNGE_OK;
}

datamunge_stats_KernelRegressionErrors datamunge_stats_KernelRegression_training_errors(
    const datamunge_stats_KernelRegression* m, bool leave_one_out) {
  return errors(m->view.observed, leave_one_out ? m->view.fitted : m->view.full_fitted, m->baseline);
}

datamunge_stats_KernelRegressionSummary datamunge_stats_KernelRegression_summary(const datamunge_stats_KernelRegression* m) {
  const datamunge_stats_KernelRegressionView* v = &m->view;
  datamunge_stats_KernelRegressionSummary out = {
      datamunge_stats_KernelRegression_training_errors(m, true), datamunge_stats_KernelRegression_training_errors(m, false), 0, false};
  for (size_t i = 0; i < v->observations; ++i) out.effective_df += GET(v->leverage, i);
  if (v->selected) {
    double lo = m->bandwidths[0], hi = lo;
    for (size_t i = 1; i < v->bandwidth_grid.size; ++i) {
      const double h = m->bandwidths[i];
      if (h < lo) lo = h;
      if (h > hi) hi = h;
    }
    out.search_boundary = v->bandwidth == lo || v->bandwidth == hi;
  }
  return out;
}

datamunge_status datamunge_stats_KernelRegression_bandwidth_diagnostics(const datamunge_stats_KernelRegression* m,
    datamunge_stats_KernelRegressionBandwidthDiagnostic* rows, size_t count) {
  if (!m || !rows || count != (m->view.selected ? m->view.bandwidth_grid.size : 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression: bandwidth diagnostic output shape mismatch");
  const size_t n = m->view.observations;
  if (!m->view.selected) {
    const datamunge_stats_KernelRegressionErrors e = datamunge_stats_KernelRegression_training_errors(m, true);
    const bool eligible = e.n == n && isfinite(e.mse);
    rows[0] = (datamunge_stats_KernelRegressionBandwidthDiagnostic){
        m->view.bandwidth, e.n, (double)e.n / n, e.mse, eligible ? e.mse : INFINITY, eligible, true};
    return DATAMUNGE_OK;
  }
  bool marked = false;
  for (size_t i = 0; i < count; ++i) {
    const double h = m->bandwidths[i], objective = m->bandwidths[count + i];
    const size_t covered = m->cv_count[i];
    const bool chosen = !marked && h == m->view.bandwidth;
    rows[i] = (datamunge_stats_KernelRegressionBandwidthDiagnostic){
        h, covered, (double)covered / n, m->bandwidths[2 * count + i], objective, isfinite(objective), chosen};
    if (chosen) marked = true;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRegression_fit_grid(const datamunge_stats_KernelRegression* m, datamunge_vec_f64 grid) {
  if (!m || m->view.predictors != 1 || grid.size < 2 || !grid.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "KernelRegression::plot_fit: one direct numeric predictor and resolution>=2 required");
  const double min = m->features[2], max = m->features[3], range = max - min;
  const double pad = range > 0 ? .05 * range : fmax(1.0, .05 * fabs(min));
  const double low = min - pad, high = max + pad;
  if (!isfinite(low) || !isfinite(high))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression::plot_fit: unrepresentable plotting range");
  for (size_t i = 0; i < grid.size; ++i) {
    const double t = (double)i / (grid.size - 1);
    *datamunge_vec_f64_at(grid, i) = (1 - t) * low + t * high;
  }
  return DATAMUNGE_OK;
}

/** @brief Draws contiguous finite runs, leaving unsupported curve intervals as gaps. */
static datamunge_status add_curve(datamunge_plot_PlotBuilder* plot, const double* x, const double* y, size_t n,
    datamunge_text label) {
  const datamunge_plot_RGB color = {220, 38, 38, 1};
  for (size_t first = 0; first < n;) {
    if (!isfinite(y[first])) {
      ++first;
      continue;
    }
    size_t last = first + 1;
    while (last < n && isfinite(y[last])) ++last;
    const size_t count = last - first;
    if (count > 1) {
      DATAMUNGE_TRY(datamunge_plot_line(plot, x + first, count, y + first, count, label, color, 2.0));
    } else {
      DATAMUNGE_TRY(datamunge_plot_points(plot, x + first, 1, y + first, 1, label, color, 4.0));
    }
    label = TEXT(NULL);
    first = last;
  }
  return DATAMUNGE_OK;
}

/** @brief Sets the title and axis labels for a finished figure. */
static datamunge_status labels(datamunge_plot_PlotBuilder* plot, const char* title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, TEXT(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_KernelRegression_plot_fit(datamunge_plot_PlotBuilder* plot, const double* x,
    const double* y, size_t count, const double* grid, const double* predicted, size_t grid_count,
    datamunge_text x_name, datamunge_text y_name) {
  if ((count && (!x || !y)) || (grid_count && (!grid || !predicted)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression::plot_fit: missing plot data");
  if (count)
    DATAMUNGE_TRY(datamunge_plot_points(plot, x, count, y, count, TEXT("observed"),
        (datamunge_plot_RGB){148, 163, 184, 1}, 4.0));
  DATAMUNGE_TRY(add_curve(plot, grid, predicted, grid_count, TEXT("kernel fit")));
  return labels(plot, "Kernel Regression Fit", x_name, y_name);
}

datamunge_status datamunge_stats_KernelRegression_plot_predicted_vs_actual(const datamunge_stats_KernelRegression* m,
    datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions opts = {
      TEXT("Predicted vs Actual (leave-one-out)"), TEXT("Actual"), TEXT("Predicted"), TEXT("LOO predictions"), true, true};
  return datamunge_stats_plot_predicted_vs_actual(plot, m->view.observed, m->view.fitted, &opts);
}

datamunge_status datamunge_stats_KernelRegression_plot_residuals_vs_fitted(const datamunge_stats_KernelRegression* m,
    datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions opts = {TEXT("Residuals vs Fitted (leave-one-out)"),
      TEXT("LOO prediction"), TEXT("Residual"), TEXT("LOO residuals"), true, true};
  return datamunge_stats_plot_residuals_vs_fitted(plot, m->view.observed, m->view.fitted, &opts);
}

datamunge_status datamunge_stats_KernelRegression_plot_cv_curve(const datamunge_stats_KernelRegression* m,
    datamunge_plot_PlotBuilder* plot) {
  if (!m->view.selected)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KernelRegression::plot_cv_curve: fixed bandwidth has no selection curve");
  const size_t n = m->view.bandwidth_grid.size;
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) / 2 || n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return too_large();
  size_t* order = datamunge_alloc(n * sizeof(*order));
  double* x = datamunge_alloc(2 * n * sizeof(*x));
  datamunge_status status;
  if (!order || !x) { status = no_memory(); goto done; }
  double* y = x + n;
  TRY(datamunge_plot_interval_order(m->view.bandwidth_grid, true, order));
  double chosen = missing_value();
  for (size_t i = 0; i < n; ++i) {
    const size_t k = order[i];
    const double h = m->bandwidths[k], objective = m->bandwidths[n + k];
    x[i] = log10(h);
    y[i] = isfinite(objective) ? objective : missing_value();
    if (isfinite(objective) && h == m->view.bandwidth) chosen = objective;
  }
  TRY(add_curve(plot, x, y, n, TEXT("complete LOO MSE")));
  const double selected = log10(m->view.bandwidth);
  TRY(datamunge_plot_points(plot, &selected, 1, &chosen, 1, TEXT("chosen h"), (datamunge_plot_RGB){37, 99, 235, 1}, 6));
  TRY(labels(plot, "Conditional Bandwidth Cross-Validation", TEXT("log10 bandwidth"), TEXT("complete LOO MSE")));
done:
  datamunge_free(x);
  datamunge_free(order);
  return status;
}

#undef TEXT
#undef GET
#undef CV
#undef TRY
