/** @file regularized_discriminant.c
 *  @brief Stable Gaussian classification with pooled and spherical covariance regularization. */
#include <datamunge/stats/regularized_discriminant.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static const size_t MAX_LD = (size_t)PTRDIFF_MAX / sizeof(long double);

/* libstdc++ std::lerp. */
static long double lerpl_(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

static datamunge_status check_storage(size_t rows, size_t cols) {
  if (cols > 0 && rows > MAX_LD / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "discriminant analysis: dense workspace exceeds storage capacity");
  return DATAMUNGE_OK;
}

static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW,
                           "discriminant analysis: fitted parameter exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static int finite_matrix(datamunge_cmat_f64 x) {
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      if (!isfinite(AT(x, i, j))) return 0;
  return 1;
}

/* std::string ordering: unsigned bytes, then length. */
static int label_compare(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  if (c != 0) return c;
  return a.size < b.size ? -1 : a.size > b.size ? 1 : 0;
}

/* Stable merge sort of row indices by label. */
static void sort_rows(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = label_compare(labels[idx[j]], labels[idx[i]]) < 0 ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

datamunge_stats_RegularizedDiscriminantOptions datamunge_stats_RegularizedDiscriminantOptions_default(void) {
  datamunge_stats_RegularizedDiscriminantOptions o = {0, 0, DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_SAMPLE, NULL, 0};
  return o;
}

void datamunge_stats_RegularizedDiscriminantFit_clear(datamunge_stats_RegularizedDiscriminantFit* fit) {
  if (!fit) return;
  if (fit->labels)
    for (size_t k = 0; k < fit->classes; ++k) datamunge_free(fit->labels[k]);
  datamunge_free(fit->labels);
  datamunge_free(fit->label_sizes);
  datamunge_free(fit->priors);
  datamunge_free(fit->means);
  datamunge_free(fit->mean_offsets);
  datamunge_free(fit->covariances);
  datamunge_free(fit->lower);
  datamunge_free(fit->deviations);
  datamunge_free(fit->log_weight);
  memset(fit, 0, sizeof *fit);
}

#define NOMEM() datamunge_error(DATAMUNGE_NO_MEMORY, "discriminant analysis: out of memory")

datamunge_status datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64 predictors,
                                                              const datamunge_text* labels, size_t label_count,
                                                              const datamunge_stats_RegularizedDiscriminantOptions* opt,
                                                              datamunge_stats_RegularizedDiscriminantFit* out) {
  memset(out, 0, sizeof *out);
  const datamunge_stats_RegularizedDiscriminantOptions defaults = datamunge_stats_RegularizedDiscriminantOptions_default();
  const datamunge_stats_RegularizedDiscriminantOptions* o = opt ? opt : &defaults;
  const size_t n = predictors.rows, p = predictors.cols;
  if (n < 2 || p == 0 || label_count != n || !finite_matrix(predictors) || !(o->pooling >= 0 && o->pooling <= 1) ||
      !(o->shrinkage >= 0 && o->shrinkage <= 1) ||
      (o->normalization != DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_SAMPLE &&
       o->normalization != DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_MAXIMUM_LIKELIHOOD))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: invalid data or regularization");
  for (size_t i = 0; i < n; ++i)
    if (labels[i].size == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: class labels must be nonempty");

  datamunge_status st = DATAMUNGE_OK;
  size_t* order = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_calloc(n, sizeof(size_t));
  size_t* starts = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  long double *pooled = NULL, *within = NULL, *prior_weights = NULL, *divisor = NULL, *origins = NULL,
              *offsets = NULL, *differences = NULL, *covariance = NULL;
  if (!order || !tmp || !starts) {
    st = NOMEM();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  sort_rows(order, tmp, n, labels);
  size_t classes = 0;
  for (size_t i = 0; i < n; ++i)
    if (i == 0 || label_compare(labels[order[i - 1]], labels[order[i]]) != 0) starts[classes++] = i;
  starts[classes] = n;
  if (classes < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: at least two observed classes are required");
    goto done;
  }
  {
    int bad = o->priors_size != 0 && o->priors_size != classes;
    for (size_t k = 0; k < o->priors_size; ++k)
      if (!(isfinite(o->priors[k]) && o->priors[k] > 0)) bad = 1;
    if (bad) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: supply one positive prior weight per class");
      goto done;
    }
  }
  if ((st = check_storage(p, p)) != DATAMUNGE_OK || (st = check_storage(classes, p * p)) != DATAMUNGE_OK) goto done;
  {
    const unsigned penalty = o->normalization == DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_SAMPLE ? 1u : 0u;
    const long double pooling = o->pooling, shrinkage = o->shrinkage;
    out->classes = classes;
    out->p = p;
    out->labels = (char**)datamunge_calloc(classes, sizeof(char*));
    out->label_sizes = (size_t*)datamunge_calloc(classes, sizeof(size_t));
    out->priors = (double*)datamunge_calloc(classes, sizeof(double));
    out->means = (double*)datamunge_calloc(classes * p, sizeof(double));
    out->mean_offsets = (long double*)datamunge_calloc(classes * p, sizeof(long double));
    out->covariances = (double*)datamunge_calloc(classes * p * p, sizeof(double));
    out->lower = (long double*)datamunge_calloc(classes * p * p, sizeof(long double));
    out->deviations = (long double*)datamunge_calloc(classes * p, sizeof(long double));
    out->log_weight = (long double*)datamunge_calloc(classes, sizeof(long double));
    within = (long double*)datamunge_calloc(classes * p * p, sizeof(long double));
    pooled = (long double*)datamunge_calloc(p * p, sizeof(long double));
    prior_weights = (long double*)datamunge_calloc(classes, sizeof(long double));
    divisor = (long double*)datamunge_calloc(classes, sizeof(long double));
    origins = (long double*)datamunge_calloc(p, sizeof(long double));
    offsets = (long double*)datamunge_calloc(p, sizeof(long double));
    differences = (long double*)datamunge_calloc(p, sizeof(long double));
    if (!out->labels || !out->label_sizes || !out->priors || !out->means || !out->mean_offsets || !out->covariances ||
        !out->lower || !out->deviations || !out->log_weight || !within || !pooled || !prior_weights || !divisor ||
        !origins || !offsets || !differences) {
      st = NOMEM();
      goto done;
    }
    for (size_t k = 0; k < classes; ++k) {
      const size_t* rows = order + starts[k];
      const size_t count = starts[k + 1] - starts[k];
      const datamunge_text label = labels[rows[0]];
      out->labels[k] = (char*)datamunge_calloc(label.size + 1, 1);
      if (!out->labels[k]) {
        st = NOMEM();
        goto done;
      }
      memcpy(out->labels[k], label.data, label.size);
      out->label_sizes[k] = label.size;
      prior_weights[k] = o->priors_size == 0 ? (long double)count : o->priors[k];
      divisor[k] = lerpl_((long double)(count - penalty), (long double)(n - classes * penalty), pooling);
      if (divisor[k] <= 0) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "discriminant analysis: a class has no covariance degrees of freedom");
        goto done;
      }
      for (size_t j = 0; j < p; ++j) {
        origins[j] = AT(predictors, rows[0], j);
        offsets[j] = 0;
        for (size_t r = 0; r < count; ++r) offsets[j] += AT(predictors, rows[r], j) - origins[j];
        offsets[j] /= count;
        double* mean = &out->means[k * p + j];
        if ((st = output(origins[j] + offsets[j], mean)) != DATAMUNGE_OK) goto done;
        out->mean_offsets[k * p + j] = offsets[j] - (*mean - origins[j]);
      }
      long double* scatter = within + k * p * p;
      for (size_t r = 0; r < count; ++r) {
        for (size_t j = 0; j < p; ++j) differences[j] = (AT(predictors, rows[r], j) - origins[j]) - offsets[j];
        for (size_t j = 0; j < p; ++j)
          for (size_t a = 0; a <= j; ++a) scatter[j * p + a] += differences[j] * differences[a];
      }
      for (size_t j = 0; j < p; ++j)
        for (size_t a = 0; a <= j; ++a) pooled[j * p + a] += scatter[j * p + a];
    }
    long double total_prior = 0.0L;
    for (size_t k = 0; k < classes; ++k) total_prior += prior_weights[k];
    const double pivot_tolerance = 8 * sqrt(DBL_EPSILON);
    for (size_t k = 0; k < classes; ++k) {
      const long double prior = prior_weights[k] / total_prior;
      out->priors[k] = (double)prior;
      covariance = within + k * p * p;
      long double average = 0;
      for (size_t j = 0; j < p; ++j) {
        for (size_t a = 0; a <= j; ++a)
          covariance[j * p + a] = lerpl_(covariance[j * p + a], pooled[j * p + a], pooling) / divisor[k];
        average += covariance[j * p + j] / p;
      }
      long double* deviations = out->deviations + k * p;
      double* reported = out->covariances + k * p * p;
      for (size_t j = 0; j < p; ++j) {
        for (size_t a = 0; a < j; ++a) covariance[j * p + a] *= 1 - shrinkage;
        covariance[j * p + j] = lerpl_(covariance[j * p + j], average, shrinkage);
        if (!(covariance[j * p + j] > 0)) {
          st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "discriminant analysis: a class covariance has a constant direction");
          goto done;
        }
        deviations[j] = sqrtl(covariance[j * p + j]);
        for (size_t a = 0; a <= j; ++a) {
          double v = 0;
          if ((st = output(covariance[j * p + a], &v)) != DATAMUNGE_OK) goto done;
          reported[j * p + a] = reported[a * p + j] = v;
        }
        if (reported[j * p + j] == 0) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "discriminant analysis: covariance variance underflows double precision");
          goto done;
        }
      }
      for (size_t j = 0; j < p; ++j) {
        for (size_t a = 0; a < j; ++a)
          covariance[j * p + a] = covariance[a * p + j] = (covariance[j * p + a] / deviations[j]) / deviations[a];
        covariance[j * p + j] = 1;
      }
      long double* lower = out->lower + k * p * p;
      int ok = 0;
      if ((st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(covariance, p, p), datamunge_mat_ld_of(lower, p, p),
                                             &ok)) != DATAMUNGE_OK)
        goto done;
      if (!ok) {
        st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "discriminant analysis: class covariance is singular");
        goto done;
      }
      long double log_weight = logl(prior);
      for (size_t j = 0; j < p; ++j) {
        if (!(lower[j * p + j] > pivot_tolerance)) {
          st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "discriminant analysis: class covariance is numerically singular");
          goto done;
        }
        log_weight -= logl(deviations[j]) + logl(lower[j * p + j]);
      }
      out->log_weight[k] = log_weight;
    }
  }
done:
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(starts);
  datamunge_free(within);
  datamunge_free(pooled);
  datamunge_free(prior_weights);
  datamunge_free(divisor);
  datamunge_free(origins);
  datamunge_free(offsets);
  datamunge_free(differences);
  if (st != DATAMUNGE_OK) datamunge_stats_RegularizedDiscriminantFit_clear(out);
  return st;
}

datamunge_status datamunge_stats_RegularizedDiscriminantFit_predict(const datamunge_stats_RegularizedDiscriminantFit* fit,
                                                                    datamunge_cmat_f64 predictors, size_t* class_index,
                                                                    datamunge_mat_f64 posterior) {
  const size_t n = predictors.rows, p = predictors.cols, count = fit ? fit->classes : 0;
  if (count == 0 || p != fit->p || !finite_matrix(predictors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: incompatible prediction rows");
  DATAMUNGE_TRY(check_storage(n, count));
  if (posterior.rows != n || posterior.cols != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discriminant analysis: posterior must be rows x classes");
  long double* standardized = (long double*)datamunge_calloc(p, sizeof(long double));
  long double* scores = (long double*)datamunge_calloc(count, sizeof(long double));
  if (!standardized || !scores) {
    datamunge_free(standardized);
    datamunge_free(scores);
    return NOMEM();
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t k = 0; k < count; ++k) {
      const long double* lower = fit->lower + k * p * p;
      const long double* deviations = fit->deviations + k * p;
      long double squared_distance = 0;
      for (size_t j = 0; j < p; ++j) {
        const long double difference =
            ((long double)AT(predictors, i, j) - fit->means[k * p + j]) - fit->mean_offsets[k * p + j];
        long double value = difference / deviations[j];
        for (size_t a = 0; a < j; ++a) value -= lower[j * p + a] * standardized[a];
        standardized[j] = value / lower[j * p + j];
        squared_distance += standardized[j] * standardized[j];
      }
      scores[k] = fit->log_weight[k] - .5L * squared_distance;
    }
    size_t winner = 0;
    for (size_t k = 1; k < count; ++k)
      if (scores[winner] < scores[k]) winner = k;
    class_index[i] = winner;
    const long double maximum = scores[winner];
    long double total = 0;
    for (size_t k = 0; k < count; ++k) {
      scores[k] = expl(scores[k] - maximum);
      total += scores[k];
    }
    for (size_t k = 0; k < count; ++k) AT(posterior, i, k) = (double)(scores[k] / total);
  }
  datamunge_free(standardized);
  datamunge_free(scores);
  return DATAMUNGE_OK;
}
