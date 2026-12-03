/** @file conformal.c
 *  @brief Split conformal quantile, coverage law, classification sets and regression intervals
 *         (conformal.h). The order statistic is taken from a merge-sorted copy. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/conformal.h>
#include <math.h>
#include <string.h>

/** @brief Rejects alpha outside (0, 1). */
static datamunge_status cf_level(double alpha, const char* who) {
  if (!(alpha > 0.0 && alpha < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: alpha must be in (0, 1)", who);
  return DATAMUNGE_OK;
}

/** @brief ceil((n + 1)(1 - alpha)), guarded against rounding just above an integer. */
static size_t cf_rank(size_t n, double alpha) {
  const double r = ((double)n + 1.0) * (1.0 - alpha), c = ceil(r - 1e-9);
  return (size_t)(1.0 < c ? c : 1.0);
}

/** @brief Ascending merge sort of @p v using @p tmp. */
static void cf_sort(double* v, double* tmp, size_t n) {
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

/** @brief The quantile without the level check. */
static datamunge_status cf_quantile(const double* scores, size_t n, double alpha, double* out) {
  size_t  k;
  double* v;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conformal: empty calibration set");
  k = cf_rank(n, alpha);
  if (k > n) {
    *out = INFINITY;
    return DATAMUNGE_OK;
  }
  v = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "conformal: out of memory");
  memcpy(v, scores, n * sizeof(double));
  cf_sort(v, v + n, n);
  *out = v[k - 1];
  datamunge_free(v);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_conformal_quantile(const double* scores, size_t n, double alpha, double* out) {
  DATAMUNGE_TRY(cf_level(alpha, "conformal_quantile"));
  return cf_quantile(scores, n, alpha, out);
}

datamunge_status datamunge_stats_conformal_coverage(size_t n, double alpha, datamunge_stats_ConformalCoverage* out) {
  datamunge_stats_ConformalCoverage c = {0, 1.0, 0.0, 0.0, 0.0};
  double                            a, b;
  DATAMUNGE_TRY(cf_level(alpha, "conformal_coverage"));
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "conformal_coverage: n must be at least 1");
  c.rank = cf_rank(n, alpha);
  if (c.rank <= n) {
    a        = (double)c.rank;
    b        = (double)(n + 1 - c.rank);
    c.mean   = a / (a + b);
    c.beta_a = a;
    c.beta_b = b;
    c.sd     = sqrt(a * b / ((a + b) * (a + b) * (a + b + 1.0)));
  }
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_conformal_score_parse(datamunge_text name, datamunge_stats_ConformalScore* out) {
  if (name.size == 3 && memcmp(name.data, "lac", 3) == 0) *out = DATAMUNGE_STATS_CONFORMAL_LAC;
  else if (name.size == 3 && memcmp(name.data, "aps", 3) == 0) *out = DATAMUNGE_STATS_CONFORMAL_APS;
  else return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: score must be 'lac' or 'aps'");
  return DATAMUNGE_OK;
}

/** @brief Nonconformity without the index check. */
static double cf_score(datamunge_stats_ConformalScore score, const double* p, size_t size, size_t k) {
  if (score == DATAMUNGE_STATS_CONFORMAL_APS) {
    /* Total probability of every class at least as likely as class k (ties included). */
    double       sum = 0.0;
    const double pk  = p[k];
    size_t       j;
    for (j = 0; j < size; ++j)
      if (p[j] >= pk) sum += p[j];
    return sum;
  }
  return 1.0 - p[k];
}

datamunge_status datamunge_stats_conformal_nonconformity(datamunge_stats_ConformalScore score,
                                                         const double* probabilities, size_t size, size_t k,
                                                         double* out) {
  if (k >= size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: class index out of range");
  *out = cf_score(score, probabilities, size, k);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_conformal_classifier_calibrate(double alpha, datamunge_text score,
                                                                int class_conditional,
                                                                const datamunge_text* class_names, size_t class_count,
                                                                const double* const* rows, const size_t* row_sizes,
                                                                size_t n, const size_t* labels, size_t label_count,
                                                                double* scores, double* class_quantiles,
                                                                double* quantile) {
  const size_t                   K = class_count;
  datamunge_stats_ConformalScore kind;
  size_t                         i, k;
  double                         q = 0;
  DATAMUNGE_TRY(cf_level(alpha, "SplitConformalClassifier"));
  DATAMUNGE_TRY(datamunge_stats_conformal_score_parse(score, &kind));
  if (K < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: need at least 2 classes");
  if (label_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "SplitConformalClassifier: labels must match the number of calibration rows");
  for (i = 0; i < n; ++i) {
    if (row_sizes[i] != K)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "SplitConformalClassifier: probability columns must match the number of classes");
    if (labels[i] >= K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: label out of range");
    scores[i] = cf_score(kind, rows[i], K, labels[i]);
  }
  DATAMUNGE_TRY(cf_quantile(scores, n, alpha, &q));
  for (k = 0; k < K; ++k) class_quantiles[k] = q;
  if (class_conditional) {
    double* sk = (double*)datamunge_alloc((n + 1) * sizeof(double));
    if (!sk) return datamunge_error(DATAMUNGE_NO_MEMORY, "SplitConformalClassifier: out of memory");
    for (k = 0; k < K; ++k) {
      size_t           m = 0;
      datamunge_status st;
      for (i = 0; i < n; ++i)
        if (labels[i] == k) sk[m++] = scores[i];
      if (m == 0) {
        datamunge_free(sk);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: class '%.*s' has no calibration rows",
                               (int)class_names[k].size, class_names[k].data ? class_names[k].data : "");
      }
      st = cf_quantile(sk, m, alpha, &class_quantiles[k]);
      if (st != DATAMUNGE_OK) {
        datamunge_free(sk);
        return st;
      }
    }
    datamunge_free(sk);
  }
  *quantile = q;
  return DATAMUNGE_OK;
}

/** @brief Membership of a row of exactly K probabilities (strided). */
static size_t cf_member(const datamunge_stats_ConformalClassifier* c, const double* p, char* in) {
  const size_t K   = c->class_count;
  size_t       k, size = 0;
  for (k = 0; k < K; ++k) {
    in[k] = cf_score(c->score, p, K, k) <= c->class_quantiles[k] ? 1 : 0;
    size += (size_t)in[k];
  }
  if (size == 0 && c->nonempty && K > 0) {
    size_t best = 0;
    for (k = 1; k < K; ++k)
      if (p[best] < p[k]) best = k;
    in[best] = 1;
    size     = 1;
  }
  return size;
}

datamunge_status datamunge_stats_ConformalClassifier_membership(const datamunge_stats_ConformalClassifier* c,
                                                                const double* probabilities, size_t size, char* out) {
  if (size != c->class_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: wrong number of probabilities");
  cf_member(c, probabilities, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ConformalClassifier_p_values(const datamunge_stats_ConformalClassifier* c,
                                                              const double* probabilities, size_t size, double* out) {
  const size_t K = c->class_count;
  size_t       k, i;
  if (size != K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: wrong number of probabilities");
  for (k = 0; k < K; ++k) {
    const double s  = cf_score(c->score, probabilities, K, k);
    double       ge = 0.0, n = 0.0;
    for (i = 0; i < c->n_calibration; ++i) {
      if (c->class_conditional && c->labels[i] != k) continue;
      n += 1.0;
      ge += c->scores[i] >= s ? 1.0 : 0.0;
    }
    out[k] = (1.0 + ge) / (n + 1.0);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ConformalClassifier_evaluate(const datamunge_stats_ConformalClassifier* c,
                                                              datamunge_cmat_f64 test, const size_t* labels,
                                                              size_t label_count,
                                                              datamunge_stats_ConformalClassifierEvaluation* out,
                                                              size_t* set_sizes, double* class_coverage,
                                                              size_t* size_counts) {
  const size_t m = test.rows, K = c->class_count;
  size_t       i, k, covered = 0, total = 0, empty = 0;
  double *     buf, *row, *class_n, *class_hit;
  char*        in;
  if (label_count != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier::evaluate: labels must match test rows");
  if (m > 0 && test.cols < K)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalClassifier: wrong number of probabilities");
  buf = (double*)datamunge_alloc((3 * K + 1) * sizeof(double) + K + 1);
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "SplitConformalClassifier: out of memory");
  row       = buf;
  class_n   = row + K;
  class_hit = class_n + K;
  in        = (char*)(class_hit + K + 1);
  for (k = 0; k < K; ++k) class_n[k] = class_hit[k] = 0.0;
  for (k = 0; k <= K; ++k) size_counts[k] = 0;
  for (i = 0; i < m; ++i) {
    size_t sz;
    for (k = 0; k < K; ++k) row[k] = datamunge_cmat_f64_get(test, i, k);
    sz           = cf_member(c, row, in);
    set_sizes[i] = sz;
    ++size_counts[sz];
    total += sz;
    if (sz == 0) ++empty;
    if (labels[i] < K) {
      class_n[labels[i]] += 1.0;
      if (in[labels[i]]) ++covered, class_hit[labels[i]] += 1.0;
    }
  }
  out->coverage         = m ? (double)covered / (double)m : 0.0;
  out->average_set_size = m ? (double)total / (double)m : 0.0;
  out->empty_rate       = m ? (double)empty / (double)m : 0.0;
  for (k = 0; k < K; ++k) class_coverage[k] = class_n[k] > 0.0 ? class_hit[k] / class_n[k] : NAN;
  datamunge_free(buf);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_conformal_regressor_calibrate(double alpha, const double* lower, size_t lower_size,
                                                               const double* upper, size_t upper_size,
                                                               const double* scale, size_t scale_size,
                                                               const double* truth, size_t n, double* scores,
                                                               double* quantile) {
  size_t i;
  DATAMUNGE_TRY(cf_level(alpha, "SplitConformalRegressor"));
  if (lower_size != n || upper_size != n || scale_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalRegressor: predictions and truth must have equal length");
  for (i = 0; i < n; ++i) {
    const double a = lower[i] - truth[i], b = truth[i] - upper[i];
    if (!(scale[i] > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SplitConformalRegressor: scales must be positive");
    scores[i] = (a < b ? b : a) / scale[i];
  }
  return cf_quantile(scores, n, alpha, quantile);
}

void datamunge_stats_conformal_interval(double quantile, double lower, double upper, double scale, double out[2]) {
  if (isinf(quantile)) {
    out[0] = -INFINITY;
    out[1] = INFINITY;
    return;
  }
  out[0] = lower - quantile * scale;
  out[1] = upper + quantile * scale;
}

datamunge_status datamunge_stats_conformal_regressor_evaluate(double quantile, const double* lower, size_t lower_size,
                                                              const double* upper, size_t upper_size,
                                                              const double* scale, size_t scale_size,
                                                              const double* truth, size_t n,
                                                              datamunge_stats_ConformalRegressorEvaluation* out,
                                                              char* covered, double* widths) {
  double hits = 0.0, width = 0.0;
  size_t i;
  if (lower_size != n || upper_size != n || scale_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "SplitConformalRegressor::evaluate: predictions and truth must have equal length");
  for (i = 0; i < n; ++i) {
    double iv[2];
    datamunge_stats_conformal_interval(quantile, lower[i], upper[i], scale[i], iv);
    covered[i] = truth[i] >= iv[0] && truth[i] <= iv[1] ? 1 : 0;
    widths[i]  = iv[1] - iv[0];
    hits += covered[i];
    width += iv[1] - iv[0];
  }
  out->coverage      = n ? hits / (double)n : 0.0;
  out->average_width = n ? width / (double)n : 0.0;
  return DATAMUNGE_OK;
}
