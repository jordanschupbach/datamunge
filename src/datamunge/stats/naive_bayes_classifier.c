/** @file naive_bayes_classifier.c
 *  @brief Native naïve Bayes fit, row deletion, evidence and diagnostic figures.
 */
#include <datamunge/stats/naive_bayes_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <string.h>

/** @brief Sufficient statistics and fitted variance for one class Gaussian. */
typedef struct Gaussian {
  double mean;     /**< Class mean. */
  double ss;       /**< Class centered sum of squares. */
  double variance; /**< Population variance plus the fitted floor. */
} Gaussian;

/** @brief Count and fitted log probability for one class and category. */
typedef struct Category {
  double count;    /**< Class observations with the level. */
  double log_prob; /**< Smoothed log probability. */
} Category;

/** @brief Describes a predictor and its parameter block. */
typedef struct Predictor {
  size_t levels;       /**< Number of levels, zero for a numeric predictor. */
  size_t offset;       /**< Beginning of the applicable parameter block. */
  double overall_mean; /**< Numeric training mean across classes. */
  double overall_ss;   /**< Numeric centered sum of squares across classes. */
  double min;          /**< Lowest numeric training value. */
  double max;          /**< Highest numeric training value. */
} Predictor;

/** @brief Owns model parameters, fitted rows and diagnostic counts. */
struct datamunge_stats_NaiveBayesClassifier {
  size_t n;           /**< Complete training rows. */
  size_t p;           /**< Predictor count. */
  size_t k;           /**< Class count. */
  Predictor* columns; /**< Predictor metadata in formula order. */
  Gaussian* numeric;  /**< Per-class Gaussian blocks. */
  Category* discrete; /**< Class-major categorical blocks. */
  double* x;          /**< Packed complete training matrix. */
  double* count;      /**< Number of rows in each class, in double precision. */
  double* priors;     /**< Fitted class priors. */
  size_t* actual;     /**< True classes of the training rows. */
  size_t* fitted;     /**< Full-fit predictions. */
  size_t* loo;        /**< Deleted-row predictions. */
  size_t correct;     /**< Full-fit correct count. */
  size_t loo_correct; /**< Deleted-row correct count. */
  int custom_priors;  /**< True if class priors were supplied. */
  double laplace;     /**< Additive categorical smoothing. */
  double smoothing;   /**< Relative variance smoothing. */
  double floor;       /**< Variance floor from the full fit. */
};

/** @brief Short name for the native fit in private kernels. */
typedef datamunge_stats_NaiveBayesClassifier Model;

/** @brief Reports incompatible shapes or indices. */
static datamunge_status invalid(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: incompatible input or output shape");
}

/** @brief Reports an unallocatable dimension. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NaiveBayesClassifier: dimensions are too large");
}

/** @brief Reports allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "NaiveBayesClassifier: out of memory");
}

/** @brief Returns the greater operand, keeping the first on ties and unordered comparisons. */
static double greater(double a, double b) { return a < b ? b : a; }

/** @brief Returns the first maximum index, using the legacy IEEE comparison order. */
static size_t argmax(const double* v, size_t k) {
  size_t best = 0;
  for (size_t j = 1; j < k; ++j)
    if (v[best] < v[j]) best = j;
  return best;
}

/** @brief Evaluates the Gaussian log density with the original operation order. */
static double log_gaussian(double value, double mean, double variance) {
  const double d = value - mean;
  return -0.5 * 1.8378770664093453 - 0.5 * log(variance) - 0.5 * d * d / variance;
}

datamunge_stats_NaiveBayesClassifierOptions datamunge_stats_NaiveBayesClassifierOptions_default(void) {
  return (datamunge_stats_NaiveBayesClassifierOptions){1.0, 1e-9, {0}};
}

datamunge_status datamunge_stats_NaiveBayesClassifierOptions_check(
    const datamunge_stats_NaiveBayesClassifierOptions* options) {
  if (!options) return invalid();
  if (!(options->laplace_smoothing >= 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: laplace_smoothing must be non-negative");
  return DATAMUNGE_OK;
}

void datamunge_stats_NaiveBayesClassifier_free(datamunge_stats_NaiveBayesClassifier* model) {
  if (!model) return;
  datamunge_free(model->columns);
  datamunge_free(model->numeric);
  datamunge_free(model->discrete);
  datamunge_free(model->x);
  datamunge_free(model->count);
  datamunge_free(model->priors);
  datamunge_free(model->actual);
  datamunge_free(model->fitted);
  datamunge_free(model->loo);
  datamunge_free(model);
}

/** @brief Maps a finite nonnegative integral double to a categorical level. */
static int valid_level(double value, size_t levels) {
  return value >= 0.0 && value < (double)levels && (double)(size_t)value == value;
}

/** @brief Allocates inspected dimensions and computes the parameter block offsets. */
static datamunge_status allocate_fit(Model* m, datamunge_cvec_sz levels) {
  if (m->p > SIZE_MAX / sizeof *m->columns || m->n > SIZE_MAX / sizeof(double) / m->p ||
      m->n > SIZE_MAX / sizeof(size_t) || m->k > SIZE_MAX / (2 * sizeof(double)))
    return too_large();
  m->columns = datamunge_calloc(m->p, sizeof *m->columns);
  if (!m->columns) return no_memory();
  size_t num = 0, cat = 0;
  for (size_t j = 0; j < m->p; ++j) {
    Predictor* f = m->columns + j;
    f->levels = datamunge_cvec_sz_get(levels, j);
    if (f->levels) {
      if (f->levels > (SIZE_MAX / sizeof(Category) - cat) / m->k) return too_large();
      f->offset = cat;
      cat += m->k * f->levels;
    } else {
      if (m->k > SIZE_MAX / sizeof(Gaussian) - num) return too_large();
      f->offset = num;
      num += m->k;
    }
  }
  m->numeric = num ? datamunge_calloc(num, sizeof *m->numeric) : NULL;
  m->discrete = cat ? datamunge_calloc(cat, sizeof *m->discrete) : NULL;
  m->x = datamunge_alloc(m->n * m->p * sizeof *m->x);
  m->count = datamunge_calloc(m->k, sizeof *m->count);
  m->priors = datamunge_alloc(m->k * sizeof *m->priors);
  m->actual = datamunge_alloc(m->n * sizeof *m->actual);
  m->fitted = datamunge_alloc(m->n * sizeof *m->fitted);
  m->loo = datamunge_alloc(m->n * sizeof *m->loo);
  if ((num && !m->numeric) || (cat && !m->discrete) || !m->x || !m->count || !m->priors ||
      !m->actual || !m->fitted || !m->loo)
    return no_memory();
  return DATAMUNGE_OK;
}

/** @brief Validates and saves training rows, counts classes, and resolves prior probabilities. */
static datamunge_status set_rows(Model* m, datamunge_cmat_f64 x, datamunge_cvec_sz y, datamunge_cvec_f64 priors) {
  for (size_t i = 0; i < m->n; ++i) {
    const size_t label = datamunge_cvec_sz_get(y, i);
    if (label >= m->k) return invalid();
    m->actual[i] = label;
    m->count[label] += 1.0;
    for (size_t j = 0; j < m->p; ++j) {
      const double v = datamunge_cmat_f64_get(x, i, j);
      if (m->columns[j].levels && !valid_level(v, m->columns[j].levels)) return invalid();
      m->x[i * m->p + j] = v;
    }
  }
  for (size_t k = 0; k < m->k; ++k)
    if (m->count[k] == 0.0) return invalid();
  m->custom_priors = priors.size != 0;
  if (!m->custom_priors) {
    for (size_t k = 0; k < m->k; ++k) m->priors[k] = m->count[k] / (double)m->n;
    return DATAMUNGE_OK;
  }
  if (!priors.data || priors.size != m->k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: priors must have one entry per class");
  double total = 0.0;
  for (size_t k = 0; k < m->k; ++k) {
    const double v = datamunge_cvec_f64_get(priors, k);
    if (!(v > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: priors must be positive");
    total += v;
    m->priors[k] = v;
  }
  if (fabs(total - 1.0) > 1e-9)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: priors must sum to 1");
  return DATAMUNGE_OK;
}

/** @brief Computes a numeric predictor's class and pooled moments in row order. */
static void fit_gaussian(Model* m, size_t j) {
  Predictor* f = m->columns + j;
  Gaussian* g = m->numeric + f->offset;
  f->min = INFINITY;
  f->max = -INFINITY;
  for (size_t i = 0; i < m->n; ++i) {
    const double v = m->x[i * m->p + j];
    const size_t c = m->actual[i];
    g[c].mean += v / m->count[c];
    f->overall_mean += v / (double)m->n;
    if (v < f->min) f->min = v;
    if (f->max < v) f->max = v;
  }
  for (size_t i = 0; i < m->n; ++i) {
    const double v = m->x[i * m->p + j];
    Gaussian* param = g + m->actual[i];
    const double local = v - param->mean, global = v - f->overall_mean;
    param->ss += local * local;
    f->overall_ss += global * global;
  }
}

/** @brief Counts and smooths a categorical predictor's class-level table. */
static void fit_categories(Model* m, size_t j) {
  const Predictor* f = m->columns + j;
  Category* table = m->discrete + f->offset;
  const size_t levels = f->levels;
  for (size_t i = 0; i < m->n; ++i) ++table[m->actual[i] * levels + (size_t)m->x[i * m->p + j]].count;
  for (size_t c = 0; c < m->k; ++c) {
    const double total = m->count[c] + m->laplace * (double)levels;
    for (size_t l = 0; l < levels; ++l) {
      Category* cell = table + c * levels + l;
      cell->log_prob = log((cell->count + m->laplace) / total);
    }
  }
}

/** @brief Fits predictor likelihoods with the shared Gaussian variance floor. */
static void fit_predictors(Model* m) {
  double maximum = 0.0;
  for (size_t j = 0; j < m->p; ++j) {
    if (m->columns[j].levels) continue;
    fit_gaussian(m, j);
    maximum = greater(maximum, m->columns[j].overall_ss / (double)m->n);
  }
  m->floor = m->smoothing * maximum;
  for (size_t j = 0; j < m->p; ++j) {
    const Predictor* f = m->columns + j;
    if (f->levels) {
      fit_categories(m, j);
    } else {
      Gaussian* g = m->numeric + f->offset;
      for (size_t c = 0; c < m->k; ++c) g[c].variance = g[c].ss / m->count[c] + m->floor;
    }
  }
}

/** @brief Returns the log likelihood of one observed value conditional on a class. */
static double evidence(const Model* m, const Predictor* f, double x, size_t label) {
  if (f->levels) return m->discrete[f->offset + label * f->levels + (size_t)x].log_prob;
  const Gaussian* g = m->numeric + f->offset + label;
  return log_gaussian(x, g->mean, g->variance);
}

/** @brief Copies the log priors and accumulates conditional evidence in predictor order. */
static void joint(const Model* m, datamunge_cvec_f64 x, const double* log_priors, double* out) {
  memcpy(out, log_priors, m->k * sizeof *out);
  for (size_t j = 0; j < m->p; ++j) {
    const Predictor* f = m->columns + j;
    const double value = datamunge_cvec_f64_get(x, j);
    if (f->levels) {
      const Category* cell = m->discrete + f->offset + (size_t)value;
      for (size_t k = 0; k < m->k; ++k) out[k] += cell[k * f->levels].log_prob;
    } else {
      const Gaussian* g = m->numeric + f->offset;
      for (size_t k = 0; k < m->k; ++k) out[k] += log_gaussian(value, g[k].mean, g[k].variance);
    }
  }
}

/** @brief Computes the pooled Gaussian variance floor of the deleted-row fit. */
static double deleted_floor(const Model* m, const double* x) {
  double maximum = 0.0;
  const double remaining = (double)(m->n - 1);
  const double adjust = (double)m->n / remaining;
  for (size_t j = 0; j < m->p; ++j) {
    const Predictor* f = m->columns + j;
    if (f->levels) continue;
    const double dev = x[j] - f->overall_mean;
    const double ss = greater(0.0, f->overall_ss - adjust * dev * dev);
    maximum = greater(maximum, ss / remaining);
  }
  return m->smoothing * maximum;
}

/** @brief Computes class log joints after downdating the parameters without row i. */
static void deleted_joint(const Model* m, size_t i, double* lp) {
  const size_t c = m->actual[i];
  const double* x = m->x + i * m->p;
  const double nc = m->count[c] - 1.0;
  const double floor = deleted_floor(m, x);
  for (size_t k = 0; k < m->k; ++k) {
    const double count = k == c ? nc : m->count[k];
    lp[k] = count == 0.0 ? -INFINITY : log(m->custom_priors ? m->priors[k] : count / (double)(m->n - 1));
  }
  for (size_t j = 0; j < m->p; ++j) {
    const Predictor* f = m->columns + j;
    const double value = x[j];
    if (f->levels) {
      const size_t level = (size_t)value;
      for (size_t k = 0; k < m->k; ++k) {
        if (!isfinite(lp[k])) continue;
        const double count = m->discrete[f->offset + k * f->levels + level].count - (k == c ? 1.0 : 0.0);
        const double total = k == c ? nc : m->count[k];
        lp[k] += log((count + m->laplace) / (total + m->laplace * (double)f->levels));
      }
    } else {
      for (size_t k = 0; k < m->k; ++k) {
        if (!isfinite(lp[k])) continue;
        const Gaussian* g = m->numeric + f->offset + k;
        double mean = g->mean, variance = g->ss / m->count[k];
        if (k == c) {
          const double dev = value - g->mean;
          mean = (g->mean * m->count[c] - value) / nc;
          variance = greater(0.0, g->ss - m->count[c] / nc * dev * dev) / nc;
        }
        lp[k] += log_gaussian(value, mean, variance + floor);
      }
    }
  }
}

/** @brief Fills the log-prior buffer using the current rounding environment. */
static void log_priors(const Model* m, double* out) {
  for (size_t k = 0; k < m->k; ++k) out[k] = log(m->priors[k]);
}

/** @brief Computes fitted class labels and diagnostic counts with shared work buffers. */
static datamunge_status fit_diagnostics(Model* m) {
  double* work = datamunge_alloc(2 * m->k * sizeof *work);
  if (!work) return no_memory();
  double* lp = work + m->k;
  log_priors(m, work);
  for (size_t i = 0; i < m->n; ++i) {
    joint(m, datamunge_cvec_f64_of(m->x + i * m->p, m->p), work, lp);
    const size_t pred = argmax(lp, m->k), truth = m->actual[i];
    m->fitted[i] = pred;
    m->correct += pred == truth;
    deleted_joint(m, i, lp);
    m->loo[i] = argmax(lp, m->k);
    m->loo_correct += m->loo[i] == truth;
  }
  datamunge_free(work);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_NaiveBayesClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_sz y, datamunge_cvec_sz levels, size_t classes,
    const datamunge_stats_NaiveBayesClassifierOptions* options, datamunge_stats_NaiveBayesClassifier** out) {
  if (!out) return invalid();
  *out = NULL;
  const datamunge_stats_NaiveBayesClassifierOptions defaults = datamunge_stats_NaiveBayesClassifierOptions_default();
  if (!options) options = &defaults;
  DATAMUNGE_TRY(datamunge_stats_NaiveBayesClassifierOptions_check(options));
  if (!x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NaiveBayesClassifier: at least one predictor is required");
  if (!x.rows)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "NaiveBayesClassifier: no complete rows remain after dropping missing values");
  if (classes < 2 || classes > x.rows || y.size != x.rows || levels.size != x.cols || !x.data || !y.data || !levels.data)
    return invalid();
  Model* m = datamunge_calloc(1, sizeof *m);
  if (!m) return no_memory();
  m->n = x.rows;
  m->p = x.cols;
  m->k = classes;
  m->laplace = options->laplace_smoothing;
  m->smoothing = options->var_smoothing;
  datamunge_status status = allocate_fit(m, levels);
  if (status == DATAMUNGE_OK) status = set_rows(m, x, y, options->priors);
  if (status == DATAMUNGE_OK) {
    fit_predictors(m);
    status = fit_diagnostics(m);
  }
  if (status == DATAMUNGE_OK) *out = m;
  else datamunge_stats_NaiveBayesClassifier_free(m);
  return status;
}

datamunge_stats_NaiveBayesTraining datamunge_stats_NaiveBayesClassifier_training(
    const datamunge_stats_NaiveBayesClassifier* model) {
  return (datamunge_stats_NaiveBayesTraining){datamunge_cvec_f64_of(model->priors, model->k),
      datamunge_cvec_sz_of(model->actual, model->n), datamunge_cvec_sz_of(model->fitted, model->n),
      datamunge_cvec_sz_of(model->loo, model->n), model->floor};
}

datamunge_status datamunge_stats_NaiveBayesClassifier_confusion_matrix(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_mat_f64 out) {
  if (!model || !out.data || out.rows != model->k || out.cols != model->k) return invalid();
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) *datamunge_mat_f64_at(out, i, j) = 0.0;
  for (size_t i = 0; i < model->n; ++i)
    *datamunge_mat_f64_at(out, model->actual[i], model->fitted[i]) += 1.0;
  return DATAMUNGE_OK;
}

double datamunge_stats_NaiveBayesClassifier_accuracy(const datamunge_stats_NaiveBayesClassifier* model, int loo) {
  return (double)(loo ? model->loo_correct : model->correct) / (double)model->n;
}

datamunge_status datamunge_stats_NaiveBayesClassifier_parameter(
    const datamunge_stats_NaiveBayesClassifier* model, size_t feature, size_t label, size_t level,
    datamunge_stats_NaiveBayesParameter* out) {
  if (!model || !out || feature >= model->p || label >= model->k) return invalid();
  const Predictor* f = model->columns + feature;
  if (f->levels) {
    if (level >= f->levels) return invalid();
    const Category* cell = model->discrete + f->offset + label * f->levels + level;
    *out = (datamunge_stats_NaiveBayesParameter){cell->count, 0.0, 0.0, exp(cell->log_prob)};
  } else {
    if (level) return invalid();
    const Gaussian* g = model->numeric + f->offset + label;
    *out = (datamunge_stats_NaiveBayesParameter){model->count[label], g->mean, sqrt(g->variance), 0.0};
  }
  return DATAMUNGE_OK;
}

/** @brief Validates all discrete levels in one complete row. */
static int valid_row(const Model* m, datamunge_cvec_f64 x) {
  for (size_t j = 0; j < m->p; ++j)
    if (m->columns[j].levels && !valid_level(datamunge_cvec_f64_get(x, j), m->columns[j].levels))
      return 0;
  return 1;
}

/** @brief Centers, exponentiates and normalizes the class scores. */
static void normalize(double* scores, size_t k) {
  const double top = scores[argmax(scores, k)];
  double total = 0.0;
  for (size_t j = 0; j < k; ++j) {
    scores[j] = exp(scores[j] - top);
    total += scores[j];
  }
  for (size_t j = 0; j < k; ++j) scores[j] /= total;
}

datamunge_status datamunge_stats_NaiveBayesClassifier_predict(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_cmat_f64 x, datamunge_mat_f64 probabilities,
    datamunge_vec_sz labels) {
  if (!model || model->p != x.cols || (x.rows && !x.data)) return invalid();
  const size_t k = model->k;
  if ((probabilities.rows || probabilities.cols || probabilities.data) &&
      (probabilities.rows != x.rows || probabilities.cols != k || (x.rows && !probabilities.data)))
    return invalid();
  if ((labels.size || labels.data) && (labels.size != x.rows || (x.rows && !labels.data))) return invalid();
  if (!x.rows) return DATAMUNGE_OK;
  double* work = datamunge_alloc(2 * k * sizeof *work);
  if (!work) return no_memory();
  double* lp = work + k;
  log_priors(model, work);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < x.rows; ++i) {
    const datamunge_cvec_f64 row = {x.data + (ptrdiff_t)i * x.row_stride, x.cols, x.col_stride};
    if (!valid_row(model, row)) {
      status = invalid();
      break;
    }
    joint(model, row, work, lp);
    normalize(lp, k);
    if (probabilities.data)
      for (size_t j = 0; j < k; ++j) *datamunge_mat_f64_at(probabilities, i, j) = lp[j];
    if (labels.data) *datamunge_vec_sz_at(labels, i) = argmax(lp, k);
  }
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_stats_NaiveBayesClassifier_posterior_terms(
    const datamunge_stats_NaiveBayesClassifier* model, datamunge_cvec_f64 x, datamunge_mat_f64 out) {
  if (!model || !x.data || x.size != model->p || !out.data || out.rows != x.size + 3 ||
      out.cols != model->k || !valid_row(model, x)) return invalid();
  double* terms = datamunge_alloc(model->k * sizeof *terms);
  if (!terms) return no_memory();
  for (size_t k = 0; k < model->k; ++k) {
    const double prior = log(model->priors[k]);
    *datamunge_mat_f64_at(out, 0, k) = prior;
    double sum = 0.0;
    sum += prior;
    for (size_t j = 0; j < model->p; ++j) {
      const double term = evidence(model, model->columns + j, datamunge_cvec_f64_get(x, j), k);
      *datamunge_mat_f64_at(out, j + 1, k) = term;
      sum += term;
    }
    *datamunge_mat_f64_at(out, x.size + 1, k) = terms[k] = sum;
  }
  normalize(terms, model->k);
  for (size_t k = 0; k < model->k; ++k) *datamunge_mat_f64_at(out, x.size + 2, k) = terms[k];
  datamunge_free(terms);
  return DATAMUNGE_OK;
}

/** @brief Checks the plot builder operations used for points, markers, text and ranges. */
static int valid_plot(const datamunge_plot_PlotBuilder* plot) {
  return plot && plot->vt && plot->vt->add_series && plot->vt->settings && plot->vt->set_text &&
         plot->vt->series_count && plot->vt->series_at && plot->vt->edit_series;
}

/** @brief Draws observed classes in label order and row order within a class. */
static datamunge_status draw_observed(const datamunge_stats_NaiveBayesScatter* in, datamunge_plot_PlotBuilder* plot,
                                      double* x, double* y) {
  for (size_t c = 0; c < in->class_count; ++c) {
    size_t n = 0;
    for (size_t i = 0; i < in->actual.size; ++i) {
      if (datamunge_cvec_sz_get(in->actual, i) != c) continue;
      bool present = false;
      DATAMUNGE_TRY(in->coordinates(i, in->user, x + n, y + n, &present));
      n += present;
    }
    DATAMUNGE_TRY(datamunge_plot_points(plot, x, n, y, n, in->classes[c], datamunge_plot_class_color(c), 4.0));
    DATAMUNGE_TRY(datamunge_plot_marker(plot, datamunge_plot_class_marker(c)));
  }
  return DATAMUNGE_OK;
}

/** @brief Overlays the cases whose predictions disagree with their observed labels. */
static datamunge_status draw_errors(const datamunge_stats_NaiveBayesScatter* in, datamunge_plot_PlotBuilder* plot,
                                    double* x, double* y) {
  size_t n = 0;
  for (size_t i = 0; i < in->actual.size; ++i) {
    const size_t actual = datamunge_cvec_sz_get(in->actual, i), predicted = datamunge_cvec_sz_get(in->predicted, i);
    if (actual == SIZE_MAX || predicted == SIZE_MAX || actual == predicted) continue;
    bool present = false;
    DATAMUNGE_TRY(in->coordinates(i, in->user, x + n, y + n, &present));
    n += present;
  }
  if (!n) return DATAMUNGE_OK;
  return datamunge_plot_points(plot, x, n, y, n, datamunge_text_of("misclassified"),
      (datamunge_plot_RGB){15, 15, 15, 1.0}, 9.0);
}

/** @brief Sets the heading and axis names of a classifier figure. */
static datamunge_status plot_text(datamunge_plot_PlotBuilder* plot, const char* title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_NaiveBayesClassifier_plot_classification(
    const datamunge_stats_NaiveBayesScatter* input, datamunge_plot_PlotBuilder* plot) {
  if (!input || !input->classes || !input->class_count || !input->coordinates || !valid_plot(plot) ||
      input->actual.size != input->predicted.size ||
      (input->actual.size && (!input->actual.data || !input->predicted.data))) return invalid();
  const size_t n = input->actual.size;
  if (n > SIZE_MAX / (2 * sizeof(double))) return too_large();
  double* xy = datamunge_alloc(2 * (n ? n : 1) * sizeof *xy);
  if (!xy) return no_memory();
  datamunge_status status = draw_observed(input, plot, xy, xy + n);
  if (status == DATAMUNGE_OK) status = draw_errors(input, plot, xy, xy + n);
  datamunge_free(xy);
  DATAMUNGE_TRY(status);
  return plot_text(plot, "Naive Bayes Classification", input->x_label, input->y_label);
}

/** @brief Borrows grid axes, model and log joint workspace for class-region callbacks. */
typedef struct Region {
  const Model* model;      /**< Fitted classifier. */
  size_t x;                /**< Horizontal training feature. */
  size_t y;                /**< Vertical training feature. */
  const double* priors;    /**< Log priors for this call. */
  double* scores;          /**< Log joint scratch for one grid cell. */
} Region;

/** @brief Predicts the raw argmax of every grid point in a horizontal row. */
static datamunge_status region_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  const Region* r = user;
  double point[2];
  point[r->y] = y;
  for (size_t i = 0; i < n; ++i) {
    point[r->x] = x[i];
    joint(r->model, datamunge_cvec_f64_of(point, 2), r->priors, r->scores);
    out[i] = argmax(r->scores, r->model->k);
  }
  *done = n;
  return DATAMUNGE_OK;
}

/** @brief Borrows the original training coordinates at one retained row. */
static datamunge_status region_point(size_t row, void* user, double* x, double* y, bool* present) {
  const Region* r = user;
  *x = r->model->x[2 * row + r->x];
  *y = r->model->x[2 * row + r->y];
  *present = true;
  return DATAMUNGE_OK;
}

/** @brief Computes the original padded bounding box for the two axes. */
static void padded_limits(const Model* m, size_t x, size_t y, double limits[4]) {
  const Predictor* horizontal = m->columns + x;
  const Predictor* vertical = m->columns + y;
  const double x_pad = greater(1e-6, (horizontal->max - horizontal->min) * 0.05);
  const double y_pad = greater(1e-6, (vertical->max - vertical->min) * 0.10);
  limits[0] = horizontal->min - x_pad;
  limits[1] = horizontal->max + x_pad;
  limits[2] = vertical->min - y_pad;
  limits[3] = vertical->max + y_pad;
}

datamunge_status datamunge_stats_NaiveBayesClassifier_plot_decision_regions(
    const datamunge_stats_NaiveBayesClassifier* model, size_t x_feature, size_t y_feature, const datamunge_text names[2],
    const datamunge_text* labels, size_t resolution, const double* limits, datamunge_plot_PlotBuilder* plot) {
  if (!model || model->p != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "NaiveBayesClassifier::plot_decision_regions: model must have exactly 2 predictors");
  if (!names || !labels || !valid_plot(plot) || x_feature >= 2 || y_feature >= 2 || x_feature == y_feature)
    return invalid();
  if (model->columns[x_feature].levels || model->columns[y_feature].levels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "NaiveBayesClassifier::plot_decision_regions: both predictors must be numeric");
  if (model->k > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  datamunge_plot_RGB* fills = datamunge_alloc(model->k * sizeof *fills);
  double* work = datamunge_alloc(2 * model->k * sizeof *work);
  double* coordinates = datamunge_alloc(2 * model->n * sizeof *coordinates);
  datamunge_status status = DATAMUNGE_OK;
  if (!fills || !work || !coordinates) {
    status = no_memory();
    goto done;
  }
  double automatic[4];
  if (!limits) {
    padded_limits(model, x_feature, y_feature, automatic);
    limits = automatic;
  }
  log_priors(model, work);
  for (size_t c = 0; c < model->k; ++c) fills[c] = datamunge_plot_tint(datamunge_plot_class_color(c), 0.8);
  Region region = {model, x_feature, y_feature, work, work + model->k};
  status = datamunge_plot_add_class_regions(plot, region_row, &region, limits[0], limits[1], limits[2], limits[3],
      resolution, fills, model->k);
  if (status == DATAMUNGE_OK) {
    const datamunge_stats_NaiveBayesScatter input = {datamunge_cvec_sz_of(model->actual, model->n), {0},
        labels, model->k, region_point, &region, names[x_feature], names[y_feature]};
    status = draw_observed(&input, plot, coordinates, coordinates + model->n);
  }
done:
  datamunge_free(coordinates);
  datamunge_free(work);
  datamunge_free(fills);
  DATAMUNGE_TRY(status);
  return plot_text(plot, "Naive Bayes decision regions", names[x_feature], names[y_feature]);
}
