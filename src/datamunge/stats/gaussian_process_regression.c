/** @file gaussian_process_regression.c
 *  @brief Native profiled GP likelihood, Cholesky conditioning and prediction diagnostics.
 */
#include <datamunge/stats/gaussian_process_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/regression_plots.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

/** @brief Forward a failing status through local cleanup. */
#define TRY(expr) do { status = (expr); if (status != DATAMUNGE_OK) goto done; } while (0)
/** @brief Read a possibly strided double vector. */
#define GET(v, i) datamunge_cvec_f64_get(v, i)
/** @brief Write a possibly strided double vector. */
#define SET(v, i, value) (*datamunge_vec_f64_at(v, i) = (value))
/** @brief Borrow a packed double vector. */
#define CV(p, n) datamunge_cvec_f64_of(p, n)
/** @brief Borrow a writable packed double vector. */
#define MV(p, n) datamunge_vec_f64_of(p, n)
/** @brief Borrow a packed double matrix. */
#define CM(p, r, c) datamunge_cmat_f64_of(p, r, c)
/** @brief Borrow a writable packed double matrix. */
#define MM(p, r, c) datamunge_mat_f64_of(p, r, c)
/** @brief Borrow a literal as text. */
#define TEXT(s) datamunge_text_of(s)

/** @brief Circle constant in Gaussian log densities. */
static const double pi = 0x1.921fb54442d18p+1;

/** @brief Owned training model and read-only result descriptors. */
struct datamunge_stats_GaussianProcessRegression {
  datamunge_stats_GaussianProcessRegressionView view; /**< Public region descriptors and fitted parameters. */
  double* x;       /**< Standardized training coordinates. */
  double* features;/**< Predictor means then scales. */
  double* factor;  /**< Row-major lower Cholesky factor. */
  double* training;/**< Observed, fitted, posterior, LOO SD, and coefficients in contiguous columns. */
  double* grids;   /**< Length scales, their profile likelihoods, and noise ratios in contiguous columns. */
  datamunge_stats_GaussianProcessCandidate* search; /**< Candidate grid records. */
};

/** @brief Reports when a workspace would exceed addressable storage. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "GaussianProcessRegression: workspace exceeds storage capacity");
}

/** @brief Reports a failed model or temporary workspace allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "GaussianProcessRegression: out of memory");
}

/** @brief Tests whether the view has exactly n valid output slots. */
static bool valid_vec(datamunge_vec_f64 v, size_t n) {
  return v.size == n && (!n || v.data);
}

/** @brief Computes the RBF correlation without inverting or squaring the length scale. */
static double correlation(const double* a, const double* b, size_t p, double ell) {
  double norm = 0;
  for (size_t j = 0; j < p; ++j) {
    const double difference = a[j] - b[j];
    const double scaled = isfinite(difference) ? difference / ell : (a[j] * .5 - b[j] * .5) / (ell * .5);
    norm = hypot(norm, scaled);
  }
  return exp(-.5 * norm * norm);
}

/** @brief Accumulates an inner product in input order. */
static double dot(const double* a, const double* b, size_t n) {
  double result = 0;
  for (size_t i = 0; i < n; ++i) result += a[i] * b[i];
  return result;
}

/** @brief Generates the same inclusive geometric grid with a singleton at its lower endpoint. */
static void geometric_grid(double lo, double hi, size_t count, double* grid) {
  const double low = log(lo), span = log(hi) - low;
  for (size_t i = 0; i < count; ++i) {
    const double t = count == 1 ? 0 : (double)i / (double)(count - 1);
    grid[i] = exp(low + t * span);
  }
}

/** @brief Clips rounding-sized negative variances and reports material failures. */
static datamunge_status check_variance(double* value, double scale, size_t n) {
  const double tolerance = 128 * DBL_EPSILON * (double)n * scale;
  if (!isfinite(*value) || *value < -tolerance)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
        "GaussianProcessRegression: invalid posterior variance; consider increasing jitter_ratio");
  if (!(*value > 0)) *value = 0;
  return DATAMUNGE_OK;
}

datamunge_stats_GaussianProcessRegressionOptions datamunge_stats_GaussianProcessRegressionOptions_default(void) {
  return (datamunge_stats_GaussianProcessRegressionOptions){-1, -1, 20, 15, true, 1e-8};
}

datamunge_status datamunge_stats_GaussianProcessRegressionOptions_check(
    const datamunge_stats_GaussianProcessRegressionOptions* options) {
  if (!options) return DATAMUNGE_OK;
  if (!isfinite(options->length_scale) || options->length_scale == 0 || !isfinite(options->noise_ratio) ||
      !isfinite(options->jitter_ratio) || options->jitter_ratio < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "GaussianProcessRegression: finite length/noise settings and nonnegative jitter required");
  if (!options->n_length_scale_grid || !options->n_noise_grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: grid sizes must be positive");
  return DATAMUNGE_OK;
}

void datamunge_stats_GaussianProcessRegression_free(datamunge_stats_GaussianProcessRegression* m) {
  if (!m) return;
  datamunge_free(m->x);
  datamunge_free(m->features);
  datamunge_free(m->factor);
  datamunge_free(m->training);
  datamunge_free(m->grids);
  datamunge_free(m->search);
  datamunge_free(m);
}

/** @brief Computes population moments and packs standardized training coordinates and responses. */
static datamunge_status preprocess(datamunge_stats_GaussianProcessRegression* m, datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, double* standardized_y) {
  const size_t n = x.rows, p = x.cols;
  const double count = (double)n;
  double *means = m->features, *scales = means + p, *observed = m->training;
  for (size_t j = 0; j < p; ++j) {
    means[j] = 0;
    scales[j] = 1;
    if (!m->view.options.standardize) continue;
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += datamunge_cmat_f64_get(x, i, j);
    means[j] = sum / count;
    double ss = 0;
    for (size_t i = 0; i < n; ++i) {
      const double d = datamunge_cmat_f64_get(x, i, j) - means[j];
      ss += d * d;
    }
    const double scale = sqrt(ss / count);
    if (!isfinite(means[j]) || !isfinite(scale))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
          "GaussianProcessRegression: predictor standardization overflow; rescale inputs");
    scales[j] = scale < 1e-12 ? 1 : scale;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const double value = (datamunge_cmat_f64_get(x, i, j) - means[j]) / scales[j];
      if (!isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: non-finite standardized predictor");
      m->x[i * p + j] = value;
    }
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    observed[i] = GET(y, i);
    sum += observed[i];
  }
  const double mean = sum / count;
  double ss = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = observed[i] - mean;
    ss += d * d;
  }
  const double scale = sqrt(ss / count);
  if (!isfinite(mean) || !isfinite(scale))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "GaussianProcessRegression: response standardization overflow; rescale responses");
  m->view.response_mean = mean;
  m->view.response_scale = scale < 1e-12 ? 1 : scale;
  for (size_t i = 0; i < n; ++i) standardized_y[i] = (observed[i] - mean) / m->view.response_scale;
  return DATAMUNGE_OK;
}

/** @brief Fills the symmetric kernel's off-diagonal entries for a scale and amplitude. */
static void kernel_off_diagonal(const datamunge_stats_GaussianProcessRegression* m, double ell,
    double amplitude, double* kernel) {
  const size_t n = m->view.observations, p = m->view.predictors;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < i; ++j)
      kernel[i * n + j] = kernel[j * n + i] = amplitude * correlation(m->x + i * p, m->x + j * p, p, ell);
}

/** @brief Evaluates the bounded likelihood grid and accepts the first strictly best candidate. */
static datamunge_status profile(datamunge_stats_GaussianProcessRegression* m, size_t nl, size_t ne,
    double* kernel, const double* standardized_y, double* work) {
  datamunge_stats_GaussianProcessRegressionView* v = &m->view;
  const size_t n = v->observations;
  double *length = m->grids, *likelihood = length + nl, *noise = likelihood + nl;
  if (v->options.length_scale > 0) length[0] = v->options.length_scale;
  else geometric_grid(.1 * sqrt((double)v->predictors), 3 * sqrt((double)v->predictors), nl, length);
  if (v->options.noise_ratio >= 0) noise[0] = v->options.noise_ratio;
  else geometric_grid(1e-4, 1, ne, noise);
  double best = -INFINITY;
  for (size_t li = 0; li < nl; ++li) {
    const double ell = length[li];
    kernel_off_diagonal(m, ell, 1, kernel);
    likelihood[li] = -INFINITY;
    for (size_t ni = 0; ni < ne; ++ni) {
      const double eta = noise[ni], diagonal = 1 + eta + v->options.jitter_ratio;
      double s = NAN, ll = -INFINITY;
      if (isfinite(diagonal)) {
        for (size_t i = 0; i < n; ++i) kernel[i * n + i] = diagonal;
        int ok;
        DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(CM(kernel, n, n), MM(m->factor, n, n), &ok));
        if (ok) {
          DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(CM(m->factor, n, n), ok,
              CV(standardized_y, n), MV(work, n)));
          const double quad = dot(standardized_y, work, n);
          if (isfinite(quad) && quad >= 0) {
            const double amplitude = fmax(1e-12, quad / (double)n);
            double logdet = 0;
            for (size_t i = 0; i < n; ++i) logdet += 2 * log(m->factor[i * n + i]);
            const double candidate = -.5 * ((double)n * log(amplitude) + logdet + quad / amplitude + (double)n * log(2 * pi));
            if (isfinite(candidate) && isfinite(amplitude * diagonal)) {
              s = amplitude;
              ll = candidate;
            }
          }
        }
      }
      m->search[li * ne + ni] = (datamunge_stats_GaussianProcessCandidate){ell, eta, s, ll, ll - (double)n * log(v->response_scale), false};
      if (ll > likelihood[li]) likelihood[li] = ll;
      if (ll > best) {
        best = ll;
        v->length_scale = ell;
        v->noise_ratio = eta;
        v->signal_variance = s;
      }
    }
  }
  if (!isfinite(best))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GaussianProcessRegression: no finite positive-definite candidate");
  v->log_likelihood = best;
  for (size_t i = 0; i < v->search_count; ++i)
    m->search[i].selected = m->search[i].length_scale == v->length_scale && m->search[i].noise_ratio == v->noise_ratio;
  return DATAMUNGE_OK;
}

/** @brief Factors the chosen kernel, then obtains each inverse diagonal from its identity column. */
static datamunge_status train(datamunge_stats_GaussianProcessRegression* m, double* kernel,
    const double* standardized_y, double* work) {
  const datamunge_stats_GaussianProcessRegressionView v = m->view;
  const size_t n = v.observations;
  const double ridge = v.noise_ratio + v.options.jitter_ratio;
  kernel_off_diagonal(m, v.length_scale, v.signal_variance, kernel);
  for (size_t i = 0; i < n; ++i)
    kernel[i * n + i] = v.signal_variance * (1 + v.noise_ratio + v.options.jitter_ratio);
  int ok;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(CM(kernel, n, n), MM(m->factor, n, n), &ok));
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GaussianProcessRegression: final kernel matrix was not SPD");
  const datamunge_cmat_f64 factor = CM(m->factor, n, n);
  double *fitted = m->training + n, *posterior = fitted + n, *loo_sd = posterior + n, *alpha = loo_sd + n;
  DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(factor, ok, CV(standardized_y, n), MV(alpha, n)));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) work[j] = j == i ? 1 : 0;
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(factor, ok, CV(work, n), MV(work, n)));
    const double inverse_ii = work[i];
    fitted[i] = (standardized_y[i] - alpha[i] / inverse_ii) * v.response_scale + v.response_mean;
    posterior[i] = (standardized_y[i] - v.signal_variance * ridge * alpha[i]) * v.response_scale + v.response_mean;
    double variance = 1 / inverse_ii - v.signal_variance * v.options.jitter_ratio;
    DATAMUNGE_TRY(check_variance(&variance, v.signal_variance * (1 + v.noise_ratio), n));
    loo_sd[i] = sqrt(variance) * v.response_scale;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_GaussianProcessRegression_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_GaussianProcessRegressionOptions* options, datamunge_stats_GaussianProcessRegression** out) {
  DATAMUNGE_TRY(datamunge_stats_GaussianProcessRegressionOptions_check(options));
  const datamunge_stats_GaussianProcessRegressionOptions opts =
      options ? *options : datamunge_stats_GaussianProcessRegressionOptions_default();
  const size_t n = x.rows, p = x.cols, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (!p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: at least one predictor is required");
  if (!n || y.size != n || !y.data || !x.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: nonempty matched training data required");
  const size_t nl = opts.length_scale > 0 ? 1 : opts.n_length_scale_grid;
  const size_t ne = opts.noise_ratio >= 0 ? 1 : opts.n_noise_grid;
  const size_t max_candidates = (size_t)PTRDIFF_MAX / sizeof(datamunge_stats_GaussianProcessCandidate);
  if (p > max / n || n > max / n || p > max / 2 || n > max / 5 ||
      ne > max || nl > (max - ne) / 2 || nl > max_candidates / ne) return too_large();
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(GET(y, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: retained responses must be finite");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j)
      if (!isfinite(datamunge_cmat_f64_get(x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: retained predictors must be finite");

  datamunge_stats_GaussianProcessRegression* m = datamunge_calloc(1, sizeof(*m));
  if (!m) return no_memory();
  double* kernel = datamunge_alloc(n * n * sizeof(double));
  double* work = datamunge_alloc(2 * n * sizeof(double));
  m->x = datamunge_alloc(n * p * sizeof(double));
  m->features = datamunge_alloc(2 * p * sizeof(double));
  m->factor = datamunge_alloc(n * n * sizeof(double));
  m->training = datamunge_alloc(5 * n * sizeof(double));
  m->grids = datamunge_alloc((2 * nl + ne) * sizeof(double));
  m->search = datamunge_alloc(nl * ne * sizeof(*m->search));
  datamunge_status status;
  if (!kernel || !work || !m->x || !m->features || !m->factor || !m->training || !m->grids || !m->search) {
    status = no_memory();
    goto done;
  }
  m->view = (datamunge_stats_GaussianProcessRegressionView){
      .options = opts, .observations = n, .predictors = p, .feature_scale = CV(m->features + p, p),
      .length_grid = CV(m->grids, nl), .length_profile = CV(m->grids + nl, nl), .observed = CV(m->training, n),
      .fitted = CV(m->training + n, n), .posterior = CV(m->training + 2 * n, n), .loo_sd = CV(m->training + 3 * n, n),
      .search = m->search, .search_count = nl * ne};
  TRY(preprocess(m, x, y, work));
  TRY(profile(m, nl, ne, kernel, work, work + n));
  TRY(train(m, kernel, work, work + n));
  *out = m;
done:
  if (status != DATAMUNGE_OK) datamunge_stats_GaussianProcessRegression_free(m);
  datamunge_free(work);
  datamunge_free(kernel);
  return status;
}

datamunge_stats_GaussianProcessRegressionView datamunge_stats_GaussianProcessRegression_view(
    const datamunge_stats_GaussianProcessRegression* model) {
  return model->view;
}

datamunge_stats_GaussianProcessFitSummary datamunge_stats_GaussianProcessRegression_summary(
    const datamunge_stats_GaussianProcessRegression* model) {
  const datamunge_stats_GaussianProcessRegressionView v = model->view;
  double tss = 0, rss = 0, psse = 0;
  for (size_t i = 0; i < v.observations; ++i) {
    const double y = v.observed.data[i], d = y - v.response_mean;
    const double e = y - v.fitted.data[i], e_post = y - v.posterior.data[i];
    tss += d * d;
    rss += e * e;
    psse += e_post * e_post;
  }
  const double n = (double)v.observations, noise = v.noise_ratio * v.signal_variance;
  return (datamunge_stats_GaussianProcessFitSummary){
      datamunge_stats_GaussianProcessRegression_log_marginal_likelihood_original(model), noise,
      v.signal_variance * v.response_scale * v.response_scale, noise * v.response_scale * v.response_scale,
      sqrt(rss / n), tss > 0 ? 1 - rss / tss : 1, sqrt(psse / n)};
}

double datamunge_stats_GaussianProcessRegression_log_marginal_likelihood_original(
    const datamunge_stats_GaussianProcessRegression* model) {
  return model->view.log_likelihood - (double)model->view.observations * log(model->view.response_scale);
}

datamunge_status datamunge_stats_GaussianProcessRegression_interval_quantile(double level, double* out) {
  if (!out || !isfinite(level) || !(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: level must be finite and in (0,1)");
  return datamunge_random_normal_quantile(fmin(nextafter(1.0, 0.0), .5 + .5 * level), 0, 1, out);
}

/** @brief Standardizes one expanded query row with the retained feature moments. */
static datamunge_status query_row(const datamunge_stats_GaussianProcessRegression* m, datamunge_cmat_f64 query,
    size_t row, double* out, const char* message) {
  const size_t p = m->view.predictors;
  for (size_t j = 0; j < p; ++j) {
    out[j] = (datamunge_cmat_f64_get(query, row, j) - m->features[j]) / m->features[p + j];
    if (!isfinite(out[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
  }
  return DATAMUNGE_OK;
}

/** @brief Packs the cross-covariance between a standardized query and all training rows. */
static void kernel_vector(const datamunge_stats_GaussianProcessRegression* m, const double* query, double* cross) {
  const size_t n = m->view.observations, p = m->view.predictors;
  for (size_t i = 0; i < n; ++i)
    cross[i] = m->view.signal_variance * correlation(query, m->x + i * p, p, m->view.length_scale);
}

/** @brief Solves L white=cross in the original forward substitution order. */
static void whiten(const datamunge_stats_GaussianProcessRegression* m, const double* cross, double* white) {
  const size_t n = m->view.observations;
  for (size_t i = 0; i < n; ++i) {
    double value = cross[i];
    for (size_t j = 0; j < i; ++j) value -= m->factor[i * n + j] * white[j];
    white[i] = value / m->factor[i * n + i];
  }
}

/** @brief Tests the design width and storage for a native query. */
static bool valid_query(const datamunge_stats_GaussianProcessRegression* m, datamunge_cmat_f64 query) {
  return m && (query.cols == m->view.predictors || (!query.rows && !query.cols)) && (!query.rows || query.data);
}

datamunge_status datamunge_stats_GaussianProcessRegression_predict(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_cmat_f64 query, double level,
    bool observation_noise, datamunge_stats_GaussianProcessRegressionPrediction out) {
  double z;
  DATAMUNGE_TRY(datamunge_stats_GaussianProcessRegression_interval_quantile(level, &z));
  const size_t rows = query.rows;
  if (!valid_query(m, query) || !valid_vec(out.fit, rows) || !valid_vec(out.se_fit, rows) ||
      !valid_vec(out.lower, rows) || !valid_vec(out.upper, rows))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: prediction shape mismatch");
  if (!rows) return DATAMUNGE_OK;
  const datamunge_stats_GaussianProcessRegressionView* v = &m->view;
  const size_t n = v->observations, p = v->predictors;
  if (p > (size_t)PTRDIFF_MAX / sizeof(double) - 2 * n) return too_large();
  double* point = datamunge_alloc((p + 2 * n) * sizeof(double));
  if (!point) return no_memory();
  double *cross = point + p, *white = cross + n;
  const double* alpha = m->training + 4 * n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < rows; ++i) {
    TRY(query_row(m, query, i, point, "GaussianProcessRegression: query predictors must be finite after standardization"));
    kernel_vector(m, point, cross);
    whiten(m, cross, white);
    const double mean = v->response_mean + v->response_scale * dot(cross, alpha, n);
    double variance = v->signal_variance - dot(white, white, n);
    TRY(check_variance(&variance, v->signal_variance, n));
    if (observation_noise) variance += v->noise_ratio * v->signal_variance;
    const double sd = sqrt(variance) * v->response_scale;
    if (!isfinite(mean) || !isfinite(sd)) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GaussianProcessRegression: prediction overflow");
      goto done;
    }
    SET(out.fit, i, mean);
    SET(out.se_fit, i, sd);
    SET(out.lower, i, mean - z * sd);
    SET(out.upper, i, mean + z * sd);
  }
done:
  datamunge_free(point);
  return status;
}

datamunge_status datamunge_stats_GaussianProcessRegression_covariance(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_cmat_f64 query, bool prior,
    bool observation_noise, datamunge_mat_f64 out) {
  const size_t rows = query.rows;
  if (!valid_query(m, query) || out.rows != rows || out.cols != rows || (rows && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: covariance shape mismatch");
  if (!rows) return DATAMUNGE_OK;
  const datamunge_stats_GaussianProcessRegressionView* v = &m->view;
  const size_t n = v->observations, p = v->predictors, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if ((prior ? p : p + n) > (max - n) / rows) return too_large();
  const size_t white_count = prior ? 0 : rows * n;
  double* points = datamunge_alloc((rows * p + white_count + n) * sizeof(double));
  if (!points) return no_memory();
  double *white = points + rows * p, *cross = white + white_count;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < rows; ++i) {
    double* point = points + i * p;
    TRY(query_row(m, query, i, point, "GaussianProcessRegression: covariance query must be finite"));
    if (!prior) {
      kernel_vector(m, point, cross);
      whiten(m, cross, white + i * n);
    }
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j <= i; ++j) {
      double value = v->signal_variance * correlation(points + i * p, points + j * p, p, v->length_scale);
      if (prior) {
        value = value * v->response_scale * v->response_scale;
      } else {
        value -= dot(white + i * n, white + j * n, n);
        if (i == j) {
          TRY(check_variance(&value, v->signal_variance, n));
          if (observation_noise) value += v->noise_ratio * v->signal_variance;
        }
        value *= v->response_scale * v->response_scale;
        if (!isfinite(value)) {
          status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GaussianProcessRegression: covariance overflow");
          goto done;
        }
      }
      *datamunge_mat_f64_at(out, i, j) = *datamunge_mat_f64_at(out, j, i) = value;
    }
done:
  datamunge_free(points);
  return status;
}

datamunge_status datamunge_stats_GaussianProcessRegression_observation_intervals(
    const datamunge_stats_GaussianProcessRegression* m, double level, datamunge_cvec_f64 fit,
    datamunge_cvec_f64 latent_sd, datamunge_vec_f64 sd, datamunge_vec_f64 lower, datamunge_vec_f64 upper) {
  const size_t n = fit.size;
  double z;
  DATAMUNGE_TRY(datamunge_stats_GaussianProcessRegression_interval_quantile(level, &z));
  if (!m || latent_sd.size != n || (n && (!fit.data || !latent_sd.data)) || !valid_vec(sd, n) ||
      !valid_vec(lower, n) || !valid_vec(upper, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: interval shape mismatch");
  const datamunge_stats_GaussianProcessRegressionView* v = &m->view;
  const double noise_sd = sqrt(v->noise_ratio * v->signal_variance) * v->response_scale;
  for (size_t i = 0; i < n; ++i) {
    const double sigma = hypot(GET(latent_sd, i), noise_sd), mean = GET(fit, i);
    SET(sd, i, sigma);
    SET(lower, i, mean - z * sigma);
    SET(upper, i, mean + z * sigma);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_GaussianProcessRegression_score(datamunge_cvec_f64 actual,
    datamunge_cvec_u8 present, datamunge_cvec_f64 fit, datamunge_cvec_f64 sd, datamunge_cvec_f64 latent_lower,
    datamunge_cvec_f64 latent_upper, datamunge_cvec_f64 obs_lower, datamunge_cvec_f64 obs_upper,
    datamunge_stats_GaussianProcessScore* out) {
  const size_t count = actual.size;
  const datamunge_cvec_f64 columns[] = {actual, fit, sd, latent_lower, latent_upper, obs_lower, obs_upper};
  if (!out || (present.size && (!present.data || present.size != count)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::score: score shape mismatch");
  for (size_t i = 0; i < sizeof(columns) / sizeof(columns[0]); ++i)
    if (columns[i].size != count || (count && !columns[i].data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::score: score shape mismatch");
  size_t used = 0;
  double sum = 0, sse = 0, absolute = 0, latent_cover = 0, obs_cover = 0, width = 0, nlpd = 0;
  for (size_t i = 0; i < count; ++i) {
    if (present.size && !datamunge_cvec_u8_get(present, i)) continue;
    const double y = GET(actual, i), mean = GET(fit, i);
    if (!isfinite(y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::score: response must be finite");
    if (!isfinite(mean)) continue;
    const double error = y - mean, sigma = GET(sd, i);
    ++used;
    sum += y;
    sse += error * error;
    absolute += fabs(error);
    latent_cover += y >= GET(latent_lower, i) && y <= GET(latent_upper, i);
    obs_cover += y >= GET(obs_lower, i) && y <= GET(obs_upper, i);
    width += GET(obs_upper, i) - GET(obs_lower, i);
    nlpd += sigma > 0 ? .5 * log(2 * pi) + log(sigma) + .5 * (error / sigma) * (error / sigma) : NAN;
  }
  if (!used)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::score: no scoreable rows");
  const double n = (double)used, average = sum / n;
  double tss = 0;
  for (size_t i = 0; i < count; ++i) {
    if ((present.size && !datamunge_cvec_u8_get(present, i)) || !isfinite(GET(fit, i))) continue;
    const double d = GET(actual, i) - average;
    tss += d * d;
  }
  *out = (datamunge_stats_GaussianProcessScore){used, sqrt(sse / n), absolute / n,
      tss > 0 ? 1 - sse / tss : (sse == 0 ? 1.0 : 0.0), latent_cover / n, obs_cover / n, width / n, nlpd / n};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_GaussianProcessRegression_residuals(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_vec_f64 residual, datamunge_vec_f64 z) {
  if (!m || !valid_vec(residual, m->view.observations) || !valid_vec(z, m->view.observations))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression: residual shape mismatch");
  const datamunge_stats_GaussianProcessRegressionView* v = &m->view;
  for (size_t i = 0; i < v->observations; ++i) {
    const double value = GET(v->observed, i) - GET(v->fitted, i), sigma = GET(v->loo_sd, i);
    SET(residual, i, value);
    SET(z, i, sigma > 0 ? value / sigma : NAN);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_GaussianProcessRegression_fit_grid(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_vec_f64 grid) {
  if (!m || m->view.predictors != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "GaussianProcessRegression::plot_fit: requires one raw named numeric predictor");
  if (grid.size < 2 || !grid.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::plot_fit: grid resolution must be at least two");
  double lo = INFINITY, hi = -lo;
  for (size_t i = 0; i < m->view.observations; ++i) {
    const double x = m->x[i] * m->features[1] + m->features[0];
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  const double pad = fmax(1e-6, (hi - lo) * .05);
  lo -= pad;
  hi += pad;
  for (size_t i = 0; i < grid.size; ++i) SET(grid, i, lo + (hi - lo) * (double)i / (double)(grid.size - 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_GaussianProcessRegression_plot_fit(datamunge_plot_PlotBuilder* plot,
    const double* x, const double* y, size_t count, const double* grid, const double* predicted,
    const double* lower, const double* upper, size_t grid_count, datamunge_text x_name, datamunge_text y_name) {
  if (!grid_count || !grid || !predicted || !lower || !upper || (count && (!x || !y)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::plot_fit: missing data");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(x[i]) || !isfinite(y[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::plot_fit: overlay values must be finite");
  if (count) DATAMUNGE_TRY(datamunge_plot_points(plot, x, count, y, count, TEXT("Observed"), (datamunge_plot_RGB){125, 125, 125, .55}, 4));
  const datamunge_plot_RGB band = {180, 120, 190, 1};
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, grid_count, lower, grid_count, TEXT("Latent bounds"), band, 1.5));
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, grid_count, upper, grid_count, TEXT(NULL), band, 1.5));
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, grid_count, predicted, grid_count,
      TEXT("Posterior mean"), (datamunge_plot_RGB){37, 99, 235, 1}, 3));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, TEXT("GP mean and pointwise latent interval")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x_name));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y_name);
}

datamunge_status datamunge_stats_GaussianProcessRegression_plot_length_scale_profile(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_plot_PlotBuilder* plot) {
  if (m->view.options.length_scale > 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GaussianProcessRegression::plot_length_scale_profile: length scale was fixed");
  const size_t n = m->view.length_grid.size;
  DATAMUNGE_TRY(datamunge_plot_line(plot, m->grids, n, m->grids + n, n, TEXT("Profile LML"),
      (datamunge_plot_RGB){37, 99, 235, 1}, 3));
  DATAMUNGE_TRY(datamunge_plot_points(plot, &m->view.length_scale, 1, &m->view.log_likelihood, 1,
      TEXT("Selected"), (datamunge_plot_RGB){220, 90, 35, 1}, 6));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, TEXT("Profile likelihood over noise ratio")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, TEXT("Length scale")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, TEXT("Log LML (standardized y)"));
}

datamunge_status datamunge_stats_GaussianProcessRegression_plot_predicted_vs_actual(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions options = {
      TEXT("Conditional deletion predictions"), TEXT("Observed"), TEXT("Conditional LOO mean"), TEXT(NULL), true, true};
  return datamunge_stats_plot_predicted_vs_actual(plot, m->view.observed, m->view.fitted, &options);
}

datamunge_status datamunge_stats_GaussianProcessRegression_plot_residuals_vs_fitted(
    const datamunge_stats_GaussianProcessRegression* m, datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions options = {
      TEXT("Conditional deletion residuals"), TEXT("Conditional LOO mean"), TEXT("Observed minus LOO mean"), TEXT(NULL), true, true};
  return datamunge_stats_plot_residuals_vs_fitted(plot, m->view.observed, m->view.fitted, &options);
}

#undef TEXT
#undef MM
#undef CM
#undef MV
#undef CV
#undef SET
#undef GET
#undef TRY
