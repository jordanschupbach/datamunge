/** @file survey_glm.c
 *  @brief Survey-weighted IRLS with a linearization sandwich covariance. */
#include <datamunge/stats/survey_glm.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static double maxd(double a, double b) { return a < b ? b : a; }

static double mean_of(datamunge_stats_SurveyGlmFamily family, double eta) {
  switch (family) {
  case DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL:
    return eta >= 0 ? 1 / (1 + exp(-eta)) : exp(eta) / (1 + exp(eta));
  case DATAMUNGE_STATS_SURVEY_GLM_POISSON:
    return exp(eta);
  default:
    return eta;
  }
}

static double variance_of(datamunge_stats_SurveyGlmFamily family, double mu) {
  switch (family) {
  case DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL:
    return mu * (1 - mu);
  case DATAMUNGE_STATS_SURVEY_GLM_POISSON:
    return mu;
  default:
    return 1;
  }
}

static double xlogy(double a, double b) { return a > 0 ? a * log(a / b) : 0.0; }

static double deviance_of(datamunge_stats_SurveyGlmFamily family, double y, double mu) {
  switch (family) {
  case DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL:
    return 2 * (xlogy(y, mu) + xlogy(1 - y, 1 - mu));
  case DATAMUNGE_STATS_SURVEY_GLM_POISSON:
    return 2 * (xlogy(y, mu) - (y - mu));
  default:
    return (y - mu) * (y - mu);
  }
}

datamunge_stats_SurveyGlmOptions datamunge_stats_SurveyGlmOptions_default(void) {
  datamunge_stats_SurveyGlmOptions o = {DATAMUNGE_STATS_SURVEY_GLM_GAUSSIAN, NULL, 0, 50, 1e-10};
  return o;
}

void datamunge_stats_SurveyGlmFit_clear(datamunge_stats_SurveyGlmFit* f) {
  if (!f) return;
  datamunge_free(f->coefficients);
  datamunge_free(f->standard_errors);
  datamunge_free(f->covariance);
  datamunge_free(f->t_values);
  datamunge_free(f->p_values);
  datamunge_free(f->lower);
  datamunge_free(f->upper);
  datamunge_free(f->model_standard_errors);
  datamunge_free(f->design_effects);
  datamunge_free(f->fitted);
  memset(f, 0, sizeof *f);
}

#define NOMEM() datamunge_error(DATAMUNGE_NO_MEMORY, "fit_survey_glm: out of memory")

/* Factors a p x p SPD matrix into L; ok receives the success flag. */
static datamunge_status cholesky(const double* a, size_t p, double* L, int* ok) {
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, p, p), datamunge_mat_f64_of(L, p, p), ok);
}

static datamunge_status chol_solve(const double* L, size_t p, const double* b, double* x) {
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), 1,
                                                          datamunge_cvec_f64_of(b, p), datamunge_vec_f64_of(x, p));
}

datamunge_status datamunge_stats_fit_survey_glm(const datamunge_stats_SurveyDesign* design, datamunge_cmat_f64 x,
                                                const double* y, size_t n,
                                                const datamunge_stats_SurveyGlmOptions* options,
                                                datamunge_stats_SurveyGlmFit* fit) {
  memset(fit, 0, sizeof *fit);
  const datamunge_stats_SurveyGlmOptions defaults = datamunge_stats_SurveyGlmOptions_default();
  const datamunge_stats_SurveyGlmOptions* o = options ? options : &defaults;
  const size_t p = x.cols;
  if (x.rows != n || design->weight_count != n || p == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_survey_glm: need one model-matrix row and one weight per response");
  if (o->domain_size != 0 && o->domain_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_survey_glm: domain must have one entry per unit");
  const datamunge_stats_SurveyGlmFamily family = o->family;
  if (family != DATAMUNGE_STATS_SURVEY_GLM_GAUSSIAN && family != DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL &&
      family != DATAMUNGE_STATS_SURVEY_GLM_POISSON)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_survey_glm: unknown family");
  datamunge_status st = DATAMUNGE_OK;
  double* w = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  double* eta = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  double* mu = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  double* information = (double*)datamunge_calloc(p * p, sizeof(double));
  double* L = (double*)datamunge_calloc(p * p, sizeof(double));
  double* ainv = (double*)datamunge_calloc(p * p, sizeof(double));
  double* rhs = (double*)datamunge_calloc(p, sizeof(double));
  double* beta = (double*)datamunge_calloc(p, sizeof(double));
  double* e = (double*)datamunge_calloc(p, sizeof(double));
  double* col = (double*)datamunge_calloc(p, sizeof(double));
  double* scores = (double*)datamunge_calloc(n * p != 0 ? n * p : 1, sizeof(double));
  double* meat = NULL;
  if (!w || !eta || !mu || !information || !L || !ainv || !rhs || !beta || !e || !col || !scores) {
    st = NOMEM();
    goto done;
  }
  size_t used = 0;
  double weight_sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const int in = o->domain_size == 0 || o->domain[i];
    w[i] = in ? design->weights[i] : 0.0;
    if (!in) continue;
    ++used;
    weight_sum += w[i];
    if (!isfinite(y[i]) || (family == DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL && (y[i] < 0 || y[i] > 1)) ||
        (family == DATAMUNGE_STATS_SURVEY_GLM_POISSON && y[i] < 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "fit_survey_glm: responses must be finite and in the family's support");
      goto done;
    }
    for (size_t a = 0; a < p; ++a)
      if (!isfinite(AT(x, i, a))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_survey_glm: model matrix must be finite");
        goto done;
      }
  }
  if (used <= p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_survey_glm: need more domain units than coefficients");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    if (w[i] == 0) continue;
    switch (family) {
    case DATAMUNGE_STATS_SURVEY_GLM_BINOMIAL:
      mu[i] = (y[i] + 0.5) / 2;
      eta[i] = log(mu[i] / (1 - mu[i]));
      break;
    case DATAMUNGE_STATS_SURVEY_GLM_POISSON:
      mu[i] = y[i] + 0.1;
      eta[i] = log(mu[i]);
      break;
    default:
      mu[i] = y[i];
      eta[i] = y[i];
    }
  }
  {
    double deviance = INFINITY;
    for (;;) {
      for (size_t k = 0; k < p * p; ++k) information[k] = 0;
      for (size_t a = 0; a < p; ++a) rhs[a] = 0.0;
      for (size_t i = 0; i < n; ++i) {
        if (w[i] == 0) continue;
        const double v = maxd(variance_of(family, mu[i]), 1e-300);
        const double z = eta[i] + (y[i] - mu[i]) / v, ww = w[i] * v;
        for (size_t a = 0; a < p; ++a) {
          rhs[a] += ww * AT(x, i, a) * z;
          for (size_t b = 0; b <= a; ++b) information[a * p + b] += ww * AT(x, i, a) * AT(x, i, b);
        }
      }
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < a; ++b) information[b * p + a] = information[a * p + b];
      int ok = 0;
      if ((st = cholesky(information, p, L, &ok)) != DATAMUNGE_OK) goto done;
      if (!ok) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_survey_glm: singular weighted information matrix");
        goto done;
      }
      if ((st = chol_solve(L, p, rhs, beta)) != DATAMUNGE_OK) goto done;
      double next = 0;
      for (size_t i = 0; i < n; ++i) {
        double s = 0;
        for (size_t a = 0; a < p; ++a) s += AT(x, i, a) * beta[a];
        eta[i] = s;
        mu[i] = mean_of(family, s);
        if (w[i] > 0) next += w[i] * deviance_of(family, y[i], mu[i]);
      }
      ++fit->iterations;
      const int finished = fabs(next - deviance) < o->tolerance * (fabs(next) + 0.1);
      deviance = next;
      if (finished || family == DATAMUNGE_STATS_SURVEY_GLM_GAUSSIAN) {
        fit->converged = 1;
        break;
      }
      if (fit->iterations >= o->max_iterations) break;
    }
  }
  for (size_t k = 0; k < p * p; ++k) information[k] = 0;
  double pearson = 0;
  for (size_t i = 0; i < n; ++i) {
    if (w[i] == 0) continue;
    const double v = variance_of(family, mu[i]);
    pearson += w[i] / weight_sum * (double)used * (y[i] - mu[i]) * (y[i] - mu[i]) / maxd(v, 1e-300);
    for (size_t a = 0; a < p; ++a) {
      scores[i * p + a] = w[i] * AT(x, i, a) * (y[i] - mu[i]);
      for (size_t b = 0; b < p; ++b) information[a * p + b] += w[i] * v * AT(x, i, a) * AT(x, i, b);
    }
  }
  {
    int ok = 0;
    if ((st = cholesky(information, p, L, &ok)) != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_survey_glm: singular weighted information matrix");
      goto done;
    }
    for (size_t j = 0; j < p; ++j) {
      for (size_t i = 0; i < p; ++i) e[i] = 0.0;
      e[j] = 1;
      if ((st = chol_solve(L, p, e, col)) != DATAMUNGE_OK) goto done;
      for (size_t i = 0; i < p; ++i) ainv[i * p + j] = col[i];
    }
  }
  if ((st = datamunge_stats_survey_score_covariance(design, datamunge_cmat_f64_of(scores, n, p), &meat)) !=
      DATAMUNGE_OK)
    goto done;
  {
    const size_t iterations = fit->iterations;
    const int converged = fit->converged;
    fit->p = p;
    fit->n = n;
    fit->coefficients = (double*)datamunge_calloc(p, sizeof(double));
    fit->standard_errors = (double*)datamunge_calloc(p, sizeof(double));
    fit->covariance = (double*)datamunge_calloc(p * p, sizeof(double));
    fit->t_values = (double*)datamunge_calloc(p, sizeof(double));
    fit->p_values = (double*)datamunge_calloc(p, sizeof(double));
    fit->lower = (double*)datamunge_calloc(p, sizeof(double));
    fit->upper = (double*)datamunge_calloc(p, sizeof(double));
    fit->model_standard_errors = (double*)datamunge_calloc(p, sizeof(double));
    fit->design_effects = (double*)datamunge_calloc(p, sizeof(double));
    fit->fitted = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
    fit->iterations = iterations;
    fit->converged = converged;
    if (!fit->coefficients || !fit->standard_errors || !fit->covariance || !fit->t_values || !fit->p_values ||
        !fit->lower || !fit->upper || !fit->model_standard_errors || !fit->design_effects || !fit->fitted) {
      st = NOMEM();
      goto done;
    }
  }
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) {
      double s = 0;
      for (size_t c = 0; c < p; ++c)
        for (size_t d = 0; d < p; ++d) s += ainv[a * p + c] * meat[c * p + d] * ainv[d * p + b];
      fit->covariance[a * p + b] = s;
    }
  {
    double df = 0;
    if ((st = datamunge_stats_survey_degrees_of_freedom(design, o->domain_size ? o->domain : NULL, o->domain_size,
                                                        &df)) != DATAMUNGE_OK)
      goto done;
    fit->df_residual = df + 1 - (double)p;
  }
  {
    const double scale = (double)used / weight_sum;
    const double dispersion = family == DATAMUNGE_STATS_SURVEY_GLM_GAUSSIAN ? pearson / (double)(used - p) : 1.0;
    double tq = NAN;
    if (fit->df_residual > 0 &&
        (st = datamunge_random_student_t_quantile(0.5 + design->confidence / 2, fit->df_residual, &tq)) !=
            DATAMUNGE_OK)
      goto done;
    for (size_t a = 0; a < p; ++a) {
      fit->coefficients[a] = beta[a];
      const double se = sqrt(maxd(0.0, fit->covariance[a * p + a]));
      const double model = sqrt(ainv[a * p + a] / scale * dispersion);
      fit->standard_errors[a] = se;
      fit->model_standard_errors[a] = model;
      fit->design_effects[a] = se * se / (model * model);
      const double t = beta[a] / se;
      fit->t_values[a] = t;
      if (fit->df_residual > 0) {
        double cdf = 0;
        if ((st = datamunge_random_student_t_cdf(fabs(t), fit->df_residual, &cdf)) != DATAMUNGE_OK) goto done;
        fit->p_values[a] = 2 * (1 - cdf);
      } else {
        fit->p_values[a] = NAN;
      }
      fit->lower[a] = beta[a] - tq * se;
      fit->upper[a] = beta[a] + tq * se;
    }
    memcpy(fit->fitted, mu, n * sizeof(double));
  }
done:
  datamunge_free(w);
  datamunge_free(eta);
  datamunge_free(mu);
  datamunge_free(information);
  datamunge_free(L);
  datamunge_free(ainv);
  datamunge_free(rhs);
  datamunge_free(beta);
  datamunge_free(e);
  datamunge_free(col);
  datamunge_free(scores);
  datamunge_free(meat);
  if (st != DATAMUNGE_OK) datamunge_stats_SurveyGlmFit_clear(fit);
  return st;
}

datamunge_status datamunge_stats_survey_glm_wald_test(const double* coefficients, size_t p,
                                                      datamunge_cmat_f64 covariance, double df_residual,
                                                      const size_t* indices, size_t k,
                                                      datamunge_stats_SurveyGlmWald* out) {
  memset(out, 0, sizeof *out);
  if (k == 0 || covariance.rows != p || covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "survey_glm_wald_test: need a fitted model and at least one coefficient");
  unsigned char* seen = (unsigned char*)datamunge_calloc(p ? p : 1, 1);
  double* v = (double*)datamunge_calloc(k * k, sizeof(double));
  double* L = (double*)datamunge_calloc(k * k, sizeof(double));
  double* b = (double*)datamunge_calloc(k, sizeof(double));
  double* s = (double*)datamunge_calloc(k, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!seen || !v || !L || !b || !s) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "survey_glm_wald_test: out of memory");
    goto done;
  }
  for (size_t a = 0; a < k; ++a) {
    const size_t j = indices[a];
    if (j >= p || seen[j]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_glm_wald_test: indices must be distinct and in range");
      goto done;
    }
    seen[j] = 1;
  }
  if (!(df_residual > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survey_glm_wald_test: no residual degrees of freedom");
    goto done;
  }
  for (size_t a = 0; a < k; ++a) {
    b[a] = coefficients[indices[a]];
    for (size_t c = 0; c < k; ++c) v[a * k + c] = AT(covariance, indices[a], indices[c]);
  }
  {
    int ok = 0;
    if ((st = cholesky(v, k, L, &ok)) != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "survey_glm_wald_test: singular covariance block");
      goto done;
    }
    if ((st = chol_solve(L, k, b, s)) != DATAMUNGE_OK) goto done;
  }
  for (size_t a = 0; a < k; ++a) out->chi_square += b[a] * s[a];
  out->df1 = (double)k;
  out->df2 = df_residual;
  out->statistic = out->chi_square / out->df1;
  {
    double cdf = 0;
    if ((st = datamunge_random_f_cdf(out->statistic, out->df1, out->df2, &cdf)) != DATAMUNGE_OK) goto done;
    out->p_value = 1 - cdf;
  }
done:
  datamunge_free(seen);
  datamunge_free(v);
  datamunge_free(L);
  datamunge_free(b);
  datamunge_free(s);
  if (st != DATAMUNGE_OK) memset(out, 0, sizeof *out);
  return st;
}
