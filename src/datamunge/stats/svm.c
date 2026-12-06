/** @file svm.c
 *  @brief Native deterministic one-vs-one SVM and pairwise optimality diagnostics.
 */
#include <datamunge/stats/svm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief Sparse term of the binary decision function. */
typedef struct Support {
  size_t row;     /**< Complete training-row index. */
  double alpha_y; /**< Signed dual coefficient. */
} Support;

/** @brief Owns one binary model's dense diagnostics and sparse decision terms. */
typedef struct Pair {
  datamunge_stats_SVMPair stats; /**< Summary, with primal and gap evaluated on request. */
  size_t* members;             /**< Complete training-row indices in pair order. */
  double* alpha;               /**< Dense coefficients. */
  double* decisions;           /**< Dense training decisions. */
  Support* support;            /**< Retained support terms in pair order. */
} Pair;

/** @brief Owns training preprocessing, retained rows and binary models. */
struct datamunge_stats_SVM {
  datamunge_stats_SVMOptions opt; /**< Kernel and solver controls. */
  double gamma;                  /**< Effective kernel gamma. */
  double* x;                     /**< Packed scaled training rows. */
  double* mean;                  /**< Training centers. */
  double* scale;                 /**< Training scales. */
  size_t* y;                     /**< Complete row class IDs. */
  size_t* fitted;                /**< Full-fit class IDs. */
  size_t* per_class;             /**< Unique support count per class. */
  Pair* pairs;                   /**< In lexicographic class-pair order. */
  size_t n;                      /**< Number of training rows. */
  size_t p;                      /**< Number of predictors. */
  size_t k;                      /**< Number of classes. */
  size_t pair_count;             /**< Number of pair slots. */
  size_t support_count;          /**< Number of unique support rows. */
  size_t correct;                /**< Number of correct training predictions. */
};

/** @brief Short name for the native model in private kernels. */
typedef datamunge_stats_SVM Model;

/** @brief Reports incompatible shapes or indices. */
static datamunge_status invalid(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM: incompatible input or output shape");
}

/** @brief Reports a size exceeding the representable allocation extent. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SVM: dimensions are too large");
}

/** @brief Reports failed allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "SVM: out of memory");
}

/** @brief Returns the greater operand, retaining the first on ties or unordered comparisons. */
static double max_value(double a, double b) { return a < b ? b : a; }

/** @brief Returns the lesser operand, retaining the first on ties or unordered comparisons. */
static double min_value(double a, double b) { return b < a ? b : a; }

datamunge_stats_SVMOptions datamunge_stats_SVMOptions_default(void) {
  return (datamunge_stats_SVMOptions){DATAMUNGE_STATS_SVM_RADIAL, 1.0, -1.0, 0.0, 3, 1e-3, 50, 1};
}

datamunge_status datamunge_stats_SVMOptions_check(const datamunge_stats_SVMOptions* o) {
  if (!o) return invalid();
  if (!isfinite(o->cost) || o->cost <= 0.0 || !isfinite(o->gamma) || !isfinite(o->coef0) || !isfinite(o->tolerance) ||
      o->tolerance <= 0.0 || !o->max_passes || o->max_passes > SIZE_MAX / 20 || o->degree < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "SVM: finite positive cost/tolerance, finite gamma/coef0, positive degree and valid max_passes required");
  return DATAMUNGE_OK;
}

void datamunge_stats_SVM_free(datamunge_stats_SVM* model) {
  if (!model) return;
  if (model->pairs)
    for (size_t i = 0; i < model->pair_count; ++i) {
      Pair* pair = model->pairs + i;
      datamunge_free(pair->members);
      datamunge_free(pair->alpha);
      datamunge_free(pair->decisions);
      datamunge_free(pair->support);
    }
  datamunge_free(model->pairs);
  datamunge_free(model->x);
  datamunge_free(model->mean);
  datamunge_free(model->scale);
  datamunge_free(model->y);
  datamunge_free(model->fitted);
  datamunge_free(model->per_class);
  datamunge_free(model);
}

/** @brief Checks the complete design with the same priority as the formula fit. */
static datamunge_status check_design(datamunge_cmat_f64 x, datamunge_cvec_sz y, size_t classes) {
  if (!x.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM: at least one predictor is required");
  if (!x.rows || !x.data || y.size != x.rows || !y.data) return invalid();
  if (x.rows > SIZE_MAX / sizeof(double) / x.cols || x.rows > SIZE_MAX / sizeof(size_t)) return too_large();
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(datamunge_cmat_f64_get(x, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM: predictors must be finite");
  if (classes < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM: response must have at least 2 distinct classes, found %zu", classes);
  if (classes > x.rows) return invalid();
  return DATAMUNGE_OK;
}

/** @brief Allocates independent training and model buffers. */
static datamunge_status allocate_model(Model* m) {
  if (m->k > SIZE_MAX / (m->k - 1)) return too_large();
  m->pair_count = m->k * (m->k - 1) / 2;
  if (m->pair_count > SIZE_MAX / sizeof *m->pairs) return too_large();
  m->pairs = datamunge_calloc(m->pair_count, sizeof *m->pairs);
  m->x = datamunge_alloc(m->n * m->p * sizeof *m->x);
  m->mean = datamunge_calloc(m->p, sizeof *m->mean);
  m->scale = datamunge_alloc(m->p * sizeof *m->scale);
  m->y = datamunge_alloc(m->n * sizeof *m->y);
  m->fitted = datamunge_alloc(m->n * sizeof *m->fitted);
  m->per_class = datamunge_calloc(m->k, sizeof *m->per_class);
  if (!m->pairs || !m->x || !m->mean || !m->scale || !m->y || !m->fitted || !m->per_class)
    return no_memory();
  return DATAMUNGE_OK;
}

/** @brief Stores class indices and counts, then resolves predictor means and sample deviations. */
static datamunge_status set_training(Model* m, datamunge_cmat_f64 x, datamunge_cvec_sz y, size_t* counts) {
  for (size_t i = 0; i < m->n; ++i) {
    const size_t label = datamunge_cvec_sz_get(y, i);
    if (label >= m->k) return invalid();
    m->y[i] = label;
    ++counts[label];
  }
  for (size_t k = 0; k < m->k; ++k)
    if (!counts[k]) return invalid();
  for (size_t j = 0; j < m->p; ++j) {
    m->scale[j] = 1.0;
    if (m->opt.scale) {
      double sum = 0.0;
      for (size_t i = 0; i < m->n; ++i) sum += datamunge_cmat_f64_get(x, i, j);
      m->mean[j] = sum / (double)m->n;
      double ss = 0.0;
      for (size_t i = 0; i < m->n; ++i) {
        const double d = datamunge_cmat_f64_get(x, i, j) - m->mean[j];
        ss += d * d;
      }
      const double v = ss / (double)(m->n - 1);
      if (v > 1e-12) m->scale[j] = sqrt(v);
    }
  }
  for (size_t i = 0; i < m->n; ++i)
    for (size_t j = 0; j < m->p; ++j)
      m->x[i * m->p + j] = (datamunge_cmat_f64_get(x, i, j) - m->mean[j]) / m->scale[j];
  return DATAMUNGE_OK;
}

/** @brief Evaluates the selected kernel on packed scaled feature rows. */
static double kernel(const Model* m, const double* a, const double* b) {
  double sum = 0.0;
  if (m->opt.kernel == DATAMUNGE_STATS_SVM_RADIAL) {
    for (size_t i = 0; i < m->p; ++i) {
      const double d = a[i] - b[i];
      sum += d * d;
    }
    return exp(-m->gamma * sum);
  }
  if (m->opt.kernel < DATAMUNGE_STATS_SVM_LINEAR || m->opt.kernel > DATAMUNGE_STATS_SVM_SIGMOID)
    return 0.0;
  for (size_t i = 0; i < m->p; ++i) sum += a[i] * b[i];
  if (m->opt.kernel == DATAMUNGE_STATS_SVM_LINEAR) return sum;
  const double value = m->gamma * sum + m->opt.coef0;
  if (m->opt.kernel == DATAMUNGE_STATS_SVM_POLYNOMIAL) return pow(value, (double)m->opt.degree);
  return tanh(value);
}

/** @brief Accumulates a dense decision in pair row order, beginning with the supplied bias. */
static double dense_decision(const double* gram_row, const double* alpha, const double* sign, size_t n, double sum) {
  for (size_t k = 0; k < n; ++k) sum += alpha[k] * sign[k] * gram_row[k];
  return sum;
}

/** @brief Updates two dual coordinates and the intercept when the SMO step is feasible. */
static int smo_step(const double* gram, const double* y, double* alpha, size_t n, size_t i, size_t j,
                    double error_i, double cost, double* bias) {
  const double* ki = gram + i * n;
  const double* kj = gram + j * n;
  const double error_j = dense_decision(kj, alpha, y, n, *bias) - y[j];
  const double ai = alpha[i], aj = alpha[j];
  double lower, upper;
  if (y[i] != y[j]) {
    lower = max_value(0.0, aj - ai);
    upper = min_value(cost, cost + aj - ai);
  } else {
    lower = max_value(0.0, ai + aj - cost);
    upper = min_value(cost, ai + aj);
  }
  if (lower >= upper) return 0;
  const double eta = 2.0 * ki[j] - ki[i] - kj[j];
  if (eta >= 0.0) return 0;
  double next_j = aj - y[j] * (error_i - error_j) / eta;
  next_j = next_j < lower ? lower : (upper < next_j ? upper : next_j);
  if (fabs(next_j - aj) < 1e-7) return 0;
  const double next_i = ai + y[i] * y[j] * (aj - next_j);
  const double b1 = *bias - error_i - y[i] * (next_i - ai) * ki[i] - y[j] * (next_j - aj) * ki[j];
  const double b2 = *bias - error_j - y[i] * (next_i - ai) * ki[j] - y[j] * (next_j - aj) * kj[j];
  alpha[i] = next_i;
  alpha[j] = next_j;
  if (next_i > 0.0 && next_i < cost) *bias = b1;
  else if (next_j > 0.0 && next_j < cost) *bias = b2;
  else *bias = 0.5 * (b1 + b2);
  return 1;
}

/** @brief Runs deterministic pair coordinate sweeps with the original random-cell mapping. */
static void train_pair(const Model* m, Pair* pair, const double* gram, const double* y) {
  const size_t n = pair->stats.observations;
  const size_t limit = 20 * m->opt.max_passes;
  const size_t sweep_cap = limit < 200 ? 200 : limit;
  size_t passes = 0;
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, UINT64_C(0x5A17) + n);
  double* a = pair->alpha;
  double* b = &pair->stats.bias;
  const double cost = m->opt.cost, tol = m->opt.tolerance;
  while (passes < m->opt.max_passes && pair->stats.sweeps < sweep_cap) {
    ++pair->stats.sweeps;
    size_t changed = 0;
    for (size_t i = 0; i < n; ++i) {
      const double error = dense_decision(gram + i * n, a, y, n, *b) - y[i];
      const double direction = y[i] * error;
      if (!((direction < -tol && a[i] < cost) || (direction > tol && a[i] > 0.0))) continue;
      size_t j = i;
      while (j == i) {
        const double u = (double)(datamunge_random_SplitMix64_next(&rng) >> 11) * (1.0 / 9007199254740992.0);
        j = (size_t)(u * (double)n) % n;
      }
      changed += (size_t)smo_step(gram, y, a, n, i, j, error, cost, b);
    }
    passes = changed ? 0 : passes + 1;
  }
}

/** @brief Records the dense optimum diagnostics and compacts the sparse prediction terms. */
static datamunge_status finish_pair(const Model* m, Pair* pair, const double* gram, const double* y, uint8_t* supported) {
  datamunge_stats_SVMPair* d = &pair->stats;
  const size_t n = d->observations;
  const double tol = min_value(1e-8, m->opt.cost * 1e-6);
  double alpha_sum = 0.0, equality = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double unbiassed = dense_decision(gram + i * n, pair->alpha, y, n, 0.0);
    const double decision = unbiassed + d->bias, margin = y[i] * decision, alpha = pair->alpha[i];
    pair->decisions[i] = decision;
    d->norm_squared += alpha * y[i] * unbiassed;
    d->hinge_loss += max_value(0.0, 1.0 - margin);
    alpha_sum += alpha;
    equality += alpha * y[i];
    if (alpha < m->opt.cost - tol) d->max_kkt_violation = max_value(d->max_kkt_violation, 1.0 - margin);
    if (alpha > tol) d->max_kkt_violation = max_value(d->max_kkt_violation, margin - 1.0);
    d->support_count += alpha > 1e-8;
  }
  d->dual = alpha_sum - 0.5 * d->norm_squared;
  d->equality_residual = fabs(equality);
  if (!d->support_count) return DATAMUNGE_OK;
  if (d->support_count > SIZE_MAX / sizeof *pair->support) return too_large();
  pair->support = datamunge_alloc(d->support_count * sizeof *pair->support);
  if (!pair->support) return no_memory();
  size_t next = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!(pair->alpha[i] > 1e-8)) continue;
    const size_t row = pair->members[i];
    pair->support[next++] = (Support){row, pair->alpha[i] * y[i]};
    supported[row] = 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Builds the symmetric Gram matrix for one pair. */
static datamunge_status pair_kernel(const Model* m, const Pair* pair, double* gram) {
  const size_t n = pair->stats.observations;
  for (size_t i = 0; i < n; ++i) {
    const double* x = m->x + pair->members[i] * m->p;
    for (size_t j = i; j < n; ++j) {
      const double value = kernel(m, x, m->x + pair->members[j] * m->p);
      if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM: non-finite kernel value");
      gram[i * n + j] = value;
      gram[j * n + i] = value;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Fits a pair, using a temporary Gram matrix and retained global row indices. */
static datamunge_status fit_pair(const Model* m, Pair* pair, size_t first, size_t second, size_t n, uint8_t* supported) {
  if (n > SIZE_MAX / sizeof(double) / n) return too_large();
  pair->stats.positive_class = first;
  pair->stats.negative_class = second;
  pair->stats.observations = n;
  pair->members = datamunge_alloc(n * sizeof *pair->members);
  pair->alpha = datamunge_calloc(n, sizeof *pair->alpha);
  pair->decisions = datamunge_alloc(n * sizeof *pair->decisions);
  double* y = datamunge_alloc(n * sizeof *y);
  double* gram = datamunge_alloc(n * n * sizeof *gram);
  datamunge_status status = DATAMUNGE_OK;
  if (!pair->members || !pair->alpha || !pair->decisions || !y || !gram) {
    status = no_memory();
    goto done;
  }
  size_t count = 0;
  for (size_t i = 0; i < m->n; ++i) {
    if (m->y[i] != first && m->y[i] != second) continue;
    pair->members[count] = i;
    y[count++] = m->y[i] == first ? 1.0 : -1.0;
  }
  status = pair_kernel(m, pair, gram);
  if (status == DATAMUNGE_OK) {
    train_pair(m, pair, gram, y);
    status = finish_pair(m, pair, gram, y, supported);
  }
done:
  datamunge_free(y);
  datamunge_free(gram);
  return status;
}

/** @brief Evaluates one sparse binary decision in fitted support order. */
static double sparse_decision(const Model* m, const Pair* p, const double* x) {
  double value = p->stats.bias;
  for (size_t j = 0; j < p->stats.support_count; ++j) {
    const Support* sv = p->support + j;
    value += sv->alpha_y * kernel(m, m->x + sv->row * m->p, x);
  }
  return value;
}

/** @brief Returns the first class with the largest accumulated vote count. */
static size_t vote_class(const Model* m, const double* x, size_t* votes, double* decisions) {
  if (votes) memset(votes, 0, m->k * sizeof *votes);
  for (size_t j = 0; j < m->pair_count; ++j) {
    const Pair* pair = m->pairs + j;
    const double decision = sparse_decision(m, pair, x);
    if (decisions) decisions[j] = decision;
    if (votes) ++votes[decision >= 0.0 ? pair->stats.positive_class : pair->stats.negative_class];
  }
  size_t best = 0;
  if (votes)
    for (size_t j = 1; j < m->k; ++j)
      if (votes[best] < votes[j]) best = j;
  return best;
}

/** @brief Trains all pairs and computes support and training prediction totals. */
static datamunge_status train(Model* m, datamunge_cmat_f64 x, datamunge_cvec_sz y) {
  size_t* counts = datamunge_calloc(m->k, sizeof *counts);
  uint8_t* supported = datamunge_calloc(m->n, sizeof *supported);
  datamunge_status status = DATAMUNGE_OK;
  if (!counts || !supported) {
    status = no_memory();
    goto done;
  }
  status = set_training(m, x, y, counts);
  if (status != DATAMUNGE_OK) goto done;
  size_t pair = 0;
  for (size_t i = 0; i < m->k; ++i)
    for (size_t j = i + 1; j < m->k; ++j) {
      status = fit_pair(m, m->pairs + pair, i, j, counts[i] + counts[j], supported);
      if (status != DATAMUNGE_OK) goto done;
      ++pair;
    }
  for (size_t i = 0; i < m->n; ++i) {
    if (supported[i]) {
      ++m->support_count;
      ++m->per_class[m->y[i]];
    }
    m->fitted[i] = vote_class(m, m->x + i * m->p, counts, NULL);
    m->correct += m->fitted[i] == m->y[i];
  }
done:
  datamunge_free(supported);
  datamunge_free(counts);
  return status;
}

datamunge_status datamunge_stats_SVM_fit(datamunge_cmat_f64 x, datamunge_cvec_sz y, size_t classes,
                                        const datamunge_stats_SVMOptions* options, datamunge_stats_SVM** out) {
  if (!out) return invalid();
  *out = NULL;
  const datamunge_stats_SVMOptions defaults = datamunge_stats_SVMOptions_default();
  if (!options) options = &defaults;
  DATAMUNGE_TRY(datamunge_stats_SVMOptions_check(options));
  DATAMUNGE_TRY(check_design(x, y, classes));
  Model* m = datamunge_calloc(1, sizeof *m);
  if (!m) return no_memory();
  m->n = x.rows;
  m->p = x.cols;
  m->k = classes;
  m->opt = *options;
  m->gamma = options->gamma > 0.0 ? options->gamma : 1.0 / (double)x.cols;
  datamunge_status status = allocate_model(m);
  if (status == DATAMUNGE_OK) status = train(m, x, y);
  if (status == DATAMUNGE_OK) *out = m;
  else datamunge_stats_SVM_free(m);
  return status;
}

datamunge_stats_SVMTraining datamunge_stats_SVM_training(const datamunge_stats_SVM* model) {
  return (datamunge_stats_SVMTraining){datamunge_cvec_sz_of(model->y, model->n),
      datamunge_cvec_sz_of(model->fitted, model->n), datamunge_cvec_sz_of(model->per_class, model->k),
      model->support_count, model->pair_count, model->gamma};
}

double datamunge_stats_SVM_training_accuracy(const datamunge_stats_SVM* model) {
  return (double)model->correct / (double)model->n;
}

datamunge_status datamunge_stats_SVM_confusion_matrix(const datamunge_stats_SVM* model, datamunge_mat_f64 out) {
  if (!model || !out.data || out.rows != model->k || out.cols != model->k) return invalid();
  for (size_t i = 0; i < model->k; ++i)
    for (size_t j = 0; j < model->k; ++j) *datamunge_mat_f64_at(out, i, j) = 0.0;
  for (size_t i = 0; i < model->n; ++i)
    *datamunge_mat_f64_at(out, model->y[i], model->fitted[i]) += 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SVM_kernel_matrix(const datamunge_stats_SVM* model, datamunge_mat_f64 out) {
  if (!model || !out.data || out.rows != model->n || out.cols != model->n) return invalid();
  for (size_t i = 0; i < model->n; ++i)
    for (size_t j = i; j < model->n; ++j) {
      const double value = kernel(model, model->x + i * model->p, model->x + j * model->p);
      *datamunge_mat_f64_at(out, i, j) = value;
      *datamunge_mat_f64_at(out, j, i) = value;
    }
  return DATAMUNGE_OK;
}

/** @brief Checks an optional output view; all-zero extents and pointer omit it. */
static int output_matches(datamunge_mat_f64 out, size_t rows, size_t cols) {
  return (!out.data && !out.rows && !out.cols) || (out.rows == rows && out.cols == cols && (!rows || out.data));
}

datamunge_status datamunge_stats_SVM_predict(const datamunge_stats_SVM* model,
    datamunge_cmat_f64 x, datamunge_vec_sz labels, datamunge_mat_f64 votes, datamunge_mat_f64 decisions) {
  if (!model || x.cols != model->p || (x.rows && !x.data) ||
      !output_matches(votes, x.rows, model->k) || !output_matches(decisions, x.rows, model->pair_count))
    return invalid();
  if ((labels.data || labels.size) && (labels.size != x.rows || (x.rows && !labels.data))) return invalid();
  if (!x.rows) return DATAMUNGE_OK;
  double* row = datamunge_alloc(model->p * sizeof *row);
  size_t* tally = labels.data || votes.data ? datamunge_alloc(model->k * sizeof *tally) : NULL;
  double* margins = decisions.data ? datamunge_alloc(model->pair_count * sizeof *margins) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!row || ((labels.data || votes.data) && !tally) || (decisions.data && !margins)) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < x.rows; ++i) {
    for (size_t j = 0; j < model->p; ++j)
      row[j] = (datamunge_cmat_f64_get(x, i, j) - model->mean[j]) / model->scale[j];
    const size_t best = vote_class(model, row, tally, margins);
    if (labels.data) *datamunge_vec_sz_at(labels, i) = best;
    if (votes.data)
      for (size_t j = 0; j < model->k; ++j) *datamunge_mat_f64_at(votes, i, j) = (double)tally[j];
    if (decisions.data)
      for (size_t j = 0; j < model->pair_count; ++j) *datamunge_mat_f64_at(decisions, i, j) = margins[j];
  }
done:
  datamunge_free(margins);
  datamunge_free(tally);
  datamunge_free(row);
  return status;
}

datamunge_status datamunge_stats_SVM_pair(const datamunge_stats_SVM* model, size_t pair, datamunge_stats_SVMPair* out) {
  if (!model || !out || pair >= model->pair_count) return invalid();
  *out = model->pairs[pair].stats;
  out->primal = 0.5 * out->norm_squared + model->opt.cost * out->hinge_loss;
  out->gap = out->primal - out->dual;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SVM_pair_row(
    const datamunge_stats_SVM* model, size_t pair, size_t row, datamunge_stats_SVMPairRow* out) {
  if (!model || !out || pair >= model->pair_count || row >= model->pairs[pair].stats.observations) return invalid();
  const Pair* p = model->pairs + pair;
  const size_t i = p->members[row], label = model->y[i];
  const double y = label == p->stats.positive_class ? 1.0 : -1.0, margin = y * p->decisions[row];
  *out = (datamunge_stats_SVMPairRow){i, label, y, p->alpha[row], p->decisions[row], margin, max_value(0.0, 1.0 - margin)};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SVM_error(datamunge_cvec_sz actual, datamunge_cvec_sz predicted, double* out) {
  if (!out || actual.size != predicted.size || (actual.size && (!actual.data || !predicted.data))) return invalid();
  size_t seen = 0, wrong = 0;
  for (size_t i = 0; i < actual.size; ++i) {
    const size_t a = datamunge_cvec_sz_get(actual, i), p = datamunge_cvec_sz_get(predicted, i);
    if (a == SIZE_MAX || p == SIZE_MAX) continue;
    ++seen;
    wrong += a != p;
  }
  if (!seen) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM::error: no evaluable rows");
  *out = (double)wrong / (double)seen;
  return DATAMUNGE_OK;
}

/** @brief Carries the fitted model and vote workspace for a grid traversal. */
typedef struct Region {
  const Model* model; /**< Fitted SVM. */
  size_t x;           /**< Horizontal feature index. */
  size_t y;           /**< Vertical feature index. */
  size_t* votes;      /**< Reused tally for one grid point. */
} Region;

/** @brief Classifies the grid centers of one horizontal strip. */
static datamunge_status classify_row(void* user, const double* x, size_t n, double y, size_t* labels, size_t* done) {
  const Region* r = user;
  double point[2];
  const Model* m = r->model;
  point[r->y] = (y - m->mean[r->y]) / m->scale[r->y];
  for (size_t i = 0; i < n; ++i) {
    point[r->x] = (x[i] - m->mean[r->x]) / m->scale[r->x];
    labels[i] = vote_class(m, point, r->votes, NULL);
  }
  *done = n;
  return DATAMUNGE_OK;
}

/** @brief Restores the original units of one scaled training coordinate. */
static double unscale(const Model* m, size_t row, size_t feature) {
  return m->x[row * m->p + feature] * m->scale[feature] + m->mean[feature];
}

/** @brief Computes the padded training range, using the last maximum on ties. */
static void plot_limits(const Model* m, size_t feature, double fraction, double* lo, double* hi) {
  double low = unscale(m, 0, feature), high = low;
  for (size_t i = 1; i < m->n; ++i) {
    const double value = unscale(m, i, feature);
    if (value < low) low = value;
    if (!(value < high)) high = value;
  }
  const double pad = max_value(1e-6, fraction * (high - low));
  *lo = low - pad;
  *hi = high + pad;
}

datamunge_status datamunge_stats_SVM_plot_decision_regions(const datamunge_stats_SVM* model,
    size_t x, size_t y, const datamunge_text names[2], const datamunge_text* classes, size_t resolution,
    const double* limits, datamunge_plot_PlotBuilder* plot) {
  if (!model || model->p != 2 || x >= 2 || y >= 2 || x == y || !names || !classes ||
      !plot || !plot->vt || !plot->vt->set_text || !plot->vt->settings || !plot->vt->add_series)
    return invalid();
  double automatic[4];
  if (!limits) {
    plot_limits(model, x, 0.05, automatic, automatic + 1);
    plot_limits(model, y, 0.10, automatic + 2, automatic + 3);
    limits = automatic;
  }
  for (size_t i = 0; i < 4; ++i)
    if (!isfinite(limits[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM::plot_decision_regions: finite limits required");
  if (model->k > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  datamunge_plot_RGB* fills = datamunge_alloc(model->k * sizeof *fills);
  size_t* votes = datamunge_alloc(model->k * sizeof *votes);
  double* px = datamunge_alloc(2 * model->n * sizeof *px);
  datamunge_status status = DATAMUNGE_OK;
  if (!fills || !votes || !px) {
    status = no_memory();
    goto done;
  }
  double* py = px + model->n;
  for (size_t c = 0; c < model->k; ++c) fills[c] = datamunge_plot_tint(datamunge_plot_class_color(c), 0.85);
  Region r = {model, x, y, votes};
  status = datamunge_plot_add_class_regions(plot, classify_row, &r, limits[0], limits[1], limits[2], limits[3],
      resolution, fills, model->k);
  for (size_t c = 0; c < model->k && status == DATAMUNGE_OK; ++c) {
    size_t count = 0;
    for (size_t i = 0; i < model->n; ++i) {
      if (model->y[i] != c) continue;
      px[count] = unscale(model, i, x);
      py[count++] = unscale(model, i, y);
    }
    status = datamunge_plot_points(plot, px, count, py, count, classes[c], datamunge_plot_class_color(c), 4.0);
  }
done:
  datamunge_free(px);
  datamunge_free(votes);
  datamunge_free(fills);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, names[x]));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, names[y]));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("SVM decision regions"));
}
