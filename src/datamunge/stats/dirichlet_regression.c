/** @file dirichlet_regression.c
 *  @brief Dirichlet regression (alternative parametrization) by Fisher scoring. */
#include <datamunge/stats/dirichlet_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "dirichlet_regression: out of memory");
}

static double* dalloc(size_t count) { return (double*)datamunge_calloc(count ? count : 1, sizeof(double)); }

static double max_d(double a, double b) { return a < b ? b : a; }

typedef struct {
  datamunge_cmat_f64 x, z;
  const double* log_y; /* n x d */
  size_t n, d, p, q, base;
  /* Scratch. */
  double *mu, *g, *dpsi, *jac, *m_info, *u;
} Problem;

static size_t block(const Problem* pr, size_t j) { return j < pr->base ? j : j - 1; }
static size_t psize(const Problem* pr) { return pr->p * (pr->d - 1) + pr->q; }

static double row_parameters(const Problem* pr, const double* theta, size_t i, double* mu) {
  const size_t d = pr->d, p = pr->p;
  for (size_t j = 0; j < d; ++j) mu[j] = 0.0;
  double m = 0;
  for (size_t j = 0; j < d; ++j) {
    if (j == pr->base) continue;
    double eta = 0;
    for (size_t c = 0; c < p; ++c) eta += AT(pr->x, i, c) * theta[block(pr, j) * p + c];
    mu[j] = eta;
    m = max_d(m, eta);
  }
  double s = 0;
  for (size_t j = 0; j < d; ++j) s += (mu[j] = exp(mu[j] - m));
  for (size_t j = 0; j < d; ++j) mu[j] /= s;
  double lp = 0;
  for (size_t c = 0; c < pr->q; ++c) lp += AT(pr->z, i, c) * theta[p * (d - 1) + c];
  return exp(lp);
}

static double design(const Problem* pr, size_t i, size_t r, size_t c) {
  return r < pr->d - 1 ? AT(pr->x, i, c) : AT(pr->z, i, c);
}
static size_t offset(const Problem* pr, size_t r) { return r < pr->d - 1 ? r * pr->p : pr->p * (pr->d - 1); }
static size_t width(const Problem* pr, size_t r) { return r < pr->d - 1 ? pr->p : pr->q; }

/* Log likelihood; the score and expected information (k and k x k, when non-NULL) accumulate row by row
 * and keep their partial sums when an infeasible row stops the evaluation at -infinity. */
static double evaluate(Problem* pr, const double* theta, double* score, double* info) {
  const size_t n = pr->n, d = pr->d, k = psize(pr);
  if (score)
    for (size_t r = 0; r < k; ++r) score[r] = 0.0;
  if (info)
    for (size_t r = 0; r < k * k; ++r) info[r] = 0.0;
  double ll = 0;
  double *mu = pr->mu, *g = pr->g, *dpsi = pr->dpsi, *jac = pr->jac, *m_info = pr->m_info, *u = pr->u;
  for (size_t r = 0; r < d * d; ++r) jac[r] = m_info[r] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double phi = row_parameters(pr, theta, i, mu);
    if (!isfinite(phi) || !(phi > 0)) return -INFINITY;
    ll += lgamma(phi);
    const double psi_phi = datamunge_random_digamma(phi);
    for (size_t j = 0; j < d; ++j) {
      const double a = mu[j] * phi;
      if (!(a > 0)) return -INFINITY;
      ll += -lgamma(a) + (a - 1) * pr->log_y[i * d + j];
      g[j] = psi_phi - datamunge_random_digamma(a) + pr->log_y[i * d + j];
      dpsi[j] = datamunge_random_trigamma(a);
    }
    if (!score && !info) continue;
    /* jac(j, r): d alpha_j / d (eta_r for r < D - 1, log phi for r = D - 1). */
    for (size_t j = 0; j < d; ++j) {
      for (size_t kk = 0; kk < d; ++kk) {
        if (kk == pr->base) continue;
        jac[j * d + block(pr, kk)] = phi * mu[j] * ((double)(j == kk) - mu[kk]);
      }
      jac[j * d + d - 1] = mu[j] * phi;
    }
    for (size_t r = 0; r < d; ++r) {
      u[r] = 0.0;
      for (size_t j = 0; j < d; ++j) u[r] += jac[j * d + r] * g[j];
    }
    if (score)
      for (size_t r = 0; r < d; ++r)
        for (size_t c = 0; c < width(pr, r); ++c) score[offset(pr, r) + c] += u[r] * design(pr, i, r, c);
    if (info) {
      /* E[-d2 l / d alpha d alpha'] = diag(trigamma(alpha)) - trigamma(phi) 11'. */
      const double tp = datamunge_random_trigamma(phi);
      for (size_t r = 0; r < d; ++r)
        for (size_t s = r; s < d; ++s) {
          double v = 0, sr = 0, ss = 0;
          for (size_t j = 0; j < d; ++j) {
            v += jac[j * d + r] * dpsi[j] * jac[j * d + s];
            sr += jac[j * d + r], ss += jac[j * d + s];
          }
          m_info[r * d + s] = m_info[s * d + r] = v - tp * sr * ss;
        }
      for (size_t r = 0; r < d; ++r)
        for (size_t s = 0; s < d; ++s)
          for (size_t a = 0; a < width(pr, r); ++a)
            for (size_t b = 0; b < width(pr, s); ++b)
              info[(offset(pr, r) + a) * k + offset(pr, s) + b] +=
                  m_info[r * d + s] * design(pr, i, r, a) * design(pr, i, s, b);
    }
  }
  return ll;
}

/* Cholesky factor of an m x m matrix (L zeroed first). */
static datamunge_status cholesky(const double* a, size_t m, double* L, int* ok) {
  for (size_t i = 0; i < m * m; ++i) L[i] = 0.0;
  *ok = 0;
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, m, m), datamunge_mat_f64_of(L, m, m), ok);
}

static datamunge_status solve(const double* L, size_t m, int ok, const double* b, double* x) {
  for (size_t i = 0; i < m; ++i) x[i] = 0.0;
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, m, m), ok, datamunge_cvec_f64_of(b, m),
                                                          datamunge_vec_f64_of(x, m));
}

/* Least squares by normal equations into out (zeros when not positive definite). */
static datamunge_status least_squares(datamunge_cmat_f64 a, const double* y, double* out) {
  const size_t n = a.rows, p = a.cols;
  double* ata = dalloc(p * p);
  double* aty = dalloc(p);
  double* L = dalloc(p * p);
  datamunge_status st = DATAMUNGE_OK;
  if (!ata || !aty || !L) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t r = 0; r < p; ++r) {
      aty[r] += AT(a, i, r) * y[i];
      for (size_t s = 0; s < p; ++s) ata[r * p + s] += AT(a, i, r) * AT(a, i, s);
    }
  int ok = 0;
  if ((st = cholesky(ata, p, L, &ok)) != DATAMUNGE_OK) goto done;
  if (ok)
    st = solve(L, p, ok, aty, out);
  else
    for (size_t r = 0; r < p; ++r) out[r] = 0.0;
done:
  datamunge_free(ata);
  datamunge_free(aty);
  datamunge_free(L);
  return st;
}

static void predictions(const Problem* pr, const double* theta, size_t n, double* mean, double* precision,
                        double* alpha) {
  const size_t d = pr->d;
  for (size_t i = 0; i < n; ++i) {
    const double phi = row_parameters(pr, theta, i, pr->mu);
    if (precision) precision[i] = phi;
    for (size_t j = 0; j < d; ++j) {
      mean[i * d + j] = pr->mu[j];
      if (alpha) alpha[i * d + j] = pr->mu[j] * phi;
    }
  }
}

static int problem_alloc(Problem* pr) {
  const size_t d = pr->d;
  pr->mu = dalloc(d);
  pr->g = dalloc(d);
  pr->dpsi = dalloc(d);
  pr->jac = dalloc(d * d);
  pr->m_info = dalloc(d * d);
  pr->u = dalloc(d);
  return pr->mu && pr->g && pr->dpsi && pr->jac && pr->m_info && pr->u;
}

static void problem_free(Problem* pr) {
  datamunge_free(pr->mu);
  datamunge_free(pr->g);
  datamunge_free(pr->dpsi);
  datamunge_free(pr->jac);
  datamunge_free(pr->m_info);
  datamunge_free(pr->u);
}

datamunge_status datamunge_stats_dirichlet_predict(datamunge_cmat_f64 mean_coefficients, const double* precision_coefficients,
                                                   size_t q, size_t base, datamunge_cmat_f64 mean_design,
                                                   datamunge_cmat_f64 precision_design, double* mean, double* precision,
                                                   double* alpha) {
  if (mean_design.cols != mean_coefficients.rows || precision_design.cols != q || mean_design.rows != precision_design.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DirichletRegression::predict: design shapes do not match the fit");
  const size_t d = mean_coefficients.cols, p = mean_coefficients.rows, n = mean_design.rows;
  double* theta = dalloc(p * d + q);
  Problem pr;
  memset(&pr, 0, sizeof pr);
  pr.x = mean_design;
  pr.z = precision_design;
  pr.n = n;
  pr.d = d;
  pr.p = p;
  pr.q = q;
  pr.base = base;
  datamunge_status st = DATAMUNGE_OK;
  if (!theta || !problem_alloc(&pr)) {
    st = no_memory();
    goto done;
  }
  size_t at = 0;
  for (size_t j = 0; j < d; ++j)
    if (j != base)
      for (size_t c = 0; c < p; ++c) theta[at++] = AT(mean_coefficients, c, j);
  for (size_t c = 0; c < q; ++c) theta[at++] = precision_coefficients[c];
  predictions(&pr, theta, n, mean, precision, alpha);
done:
  datamunge_free(theta);
  problem_free(&pr);
  return st;
}

void datamunge_stats_DirichletRegression_clear(datamunge_stats_DirichletRegression* fit) {
  if (!fit) return;
  datamunge_free(fit->mean_coefficients);
  datamunge_free(fit->mean_standard_errors);
  datamunge_free(fit->precision_coefficients);
  datamunge_free(fit->precision_standard_errors);
  datamunge_free(fit->covariance);
  datamunge_free(fit->fitted_mean);
  datamunge_free(fit->fitted_precision);
  datamunge_free(fit->fitted_alpha);
  datamunge_free(fit->standardized_residuals);
  memset(fit, 0, sizeof *fit);
}

static datamunge_status invalid(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

datamunge_status datamunge_stats_dirichlet_regression(datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design,
                                                      datamunge_cmat_f64 response,
                                                      const datamunge_stats_DirichletRegressionOptions* options,
                                                      datamunge_stats_DirichletRegression* out) {
  memset(out, 0, sizeof *out);
  const size_t n = response.rows, d = response.cols;
  if (d < 2 || n == 0 || mean_design.rows != n || precision_design.rows != n || mean_design.cols == 0 ||
      precision_design.cols == 0)
    return invalid("dirichlet_regression: designs and response must share rows; D >= 2");
  if (options->base >= d) return invalid("dirichlet_regression: base part out of range");
  const datamunge_cmat_f64 inputs[3] = {mean_design, precision_design, response};
  for (int m = 0; m < 3; ++m)
    for (size_t i = 0; i < inputs[m].rows; ++i)
      for (size_t j = 0; j < inputs[m].cols; ++j)
        if (!isfinite(AT(inputs[m], i, j))) return invalid("dirichlet_regression: input must be finite");
  const size_t p = mean_design.cols, q = precision_design.cols, k = p * (d - 1) + q;
  double* y = dalloc(n * d);
  double* log_y = dalloc(n * d);
  double* theta = dalloc(k);
  double* r = dalloc(n);
  double* b = dalloc(p > q ? p : q);
  double* score = dalloc(k);
  double* info = dalloc(k * k);
  double* L = dalloc(k * k);
  double* step = dalloc(k);
  double* next = dalloc(k);
  double* observed = dalloc(k * k);
  double* ta = dalloc(k);
  double* tb = dalloc(k);
  double* sa = dalloc(k);
  double* sb = dalloc(k);
  Problem pr;
  memset(&pr, 0, sizeof pr);
  datamunge_status st = DATAMUNGE_OK;
  pr.d = d;
  if (!y || !log_y || !theta || !r || !b || !score || !info || !L || !step || !next || !observed || !ta || !tb || !sa ||
      !sb || !problem_alloc(&pr)) {
    st = no_memory();
    goto done;
  }
  /* Close, and compress the boundary if needed. */
  int boundary = 0;
  for (size_t i = 0; i < n; ++i) {
    double s = 0;
    for (size_t j = 0; j < d; ++j) {
      if (AT(response, i, j) < 0) {
        st = invalid("dirichlet_regression: response must be nonnegative");
        goto done;
      }
      s += AT(response, i, j);
    }
    if (!(s > 0)) {
      st = invalid("dirichlet_regression: every response row needs a positive sum");
      goto done;
    }
    for (size_t j = 0; j < d; ++j) {
      y[i * d + j] = AT(response, i, j) / s;
      boundary = boundary || y[i * d + j] <= 0 || y[i * d + j] >= 1;
    }
  }
  out->base = options->base;
  if (boundary) {
    if (!options->compress_boundaries) {
      st = invalid("dirichlet_regression: response has 0 or 1 values and compression is off");
      goto done;
    }
    const double nn = (double)n;
    for (size_t i = 0; i < n * d; ++i) y[i] = (y[i] * (nn - 1) + 1 / (double)d) / nn;
    out->compressed = 1;
  }
  pr.x = mean_design;
  pr.z = precision_design;
  pr.n = n;
  pr.p = p;
  pr.q = q;
  pr.base = options->base;
  for (size_t i = 0; i < n * d; ++i) log_y[i] = log(y[i]);
  pr.log_y = log_y;
  out->parameters = k;
  /* Starting values: least squares of the alr logs, and the method-of-moments precision. */
  for (size_t j = 0; j < d; ++j) {
    if (j == options->base) continue;
    for (size_t i = 0; i < n; ++i) r[i] = log_y[i * d + j] - log_y[i * d + options->base];
    if ((st = least_squares(mean_design, r, b)) != DATAMUNGE_OK) goto done;
    memcpy(theta + block(&pr, j) * p, b, p * sizeof *b);
  }
  {
    double phi_sum = 0;
    for (size_t j = 0; j < d; ++j) {
      double m = 0, v = 0;
      for (size_t i = 0; i < n; ++i) m += y[i * d + j] / (double)n;
      const size_t dof = n - 1 < 1 ? 1 : n - 1;
      for (size_t i = 0; i < n; ++i) v += (y[i * d + j] - m) * (y[i * d + j] - m) / (double)dof;
      phi_sum += v > 0 ? max_d(m * (1 - m) / v - 1, 0.5) : 10.0;
    }
    const double start = log(phi_sum / (double)d);
    for (size_t i = 0; i < n; ++i) r[i] = start;
    if ((st = least_squares(precision_design, r, b)) != DATAMUNGE_OK) goto done;
    memcpy(theta + p * (d - 1), b, q * sizeof *b);
    if (!isfinite(evaluate(&pr, theta, NULL, NULL)))
      for (size_t c = 0; c < k; ++c) theta[c] = 0.0;
  }
  /* Fisher scoring with step halving. */
  double ll = evaluate(&pr, theta, score, info);
  for (out->iterations = 0; out->iterations < options->max_iterations; ++out->iterations) {
    int ok = 0;
    if ((st = cholesky(info, k, L, &ok)) != DATAMUNGE_OK) goto done;
    if (!ok) break;
    if ((st = solve(L, k, ok, score, step)) != DATAMUNGE_OK) goto done;
    double t = 1, next_ll = -INFINITY;
    for (int h = 0; h < 50; ++h, t /= 2) {
      for (size_t c = 0; c < k; ++c) next[c] = theta[c] + t * step[c];
      next_ll = evaluate(&pr, next, NULL, NULL);
      if (next_ll >= ll - 1e-12 * fabs(ll)) break;
    }
    if (!isfinite(next_ll) || next_ll < ll - 1e-12 * fabs(ll)) break;
    double largest = 0;
    for (size_t c = 0; c < k; ++c) largest = max_d(largest, fabs(next[c] - theta[c]));
    memcpy(theta, next, k * sizeof *theta);
    ll = evaluate(&pr, theta, score, info);
    if (largest < options->tolerance) {
      out->converged = 1;
      ++out->iterations;
      break;
    }
  }
  out->log_likelihood = ll;
  out->aic = -2 * ll + 2 * (double)k;
  out->bic = -2 * ll + log((double)n) * (double)k;
  /* Observed information by central differences of the analytic score; each step moves its linear
   * predictor by about 1e-5 whatever the scale of the design column. */
  for (size_t c = 0; c < k; ++c) {
    const datamunge_cmat_f64 des = c < p * (d - 1) ? mean_design : precision_design;
    const size_t col = c < p * (d - 1) ? c % p : c - p * (d - 1);
    double sc = 0;
    for (size_t i = 0; i < n; ++i) sc = max_d(sc, fabs(AT(des, i, col)));
    const double h = 1e-5 * max_d(fabs(theta[c]), 1 / max_d(sc, 1e-300));
    memcpy(ta, theta, k * sizeof *theta);
    memcpy(tb, theta, k * sizeof *theta);
    ta[c] += h, tb[c] -= h;
    evaluate(&pr, ta, sa, NULL);
    evaluate(&pr, tb, sb, NULL);
    for (size_t row = 0; row < k; ++row) observed[row * k + c] = -(sa[row] - sb[row]) / (2 * h);
  }
  for (size_t row = 0; row < k; ++row)
    for (size_t c = row + 1; c < k; ++c)
      observed[row * k + c] = observed[c * k + row] = (observed[row * k + c] + observed[c * k + row]) / 2;
  {
    int ok = 0;
    if ((st = cholesky(observed, k, L, &ok)) != DATAMUNGE_OK) goto done;
    if (ok) {
      out->covariance = dalloc(k * k);
      if (!out->covariance) {
        st = no_memory();
        goto done;
      }
      out->covariance_size = k;
      for (size_t c = 0; c < k; ++c) {
        for (size_t row = 0; row < k; ++row) ta[row] = 0.0;
        ta[c] = 1;
        if ((st = solve(L, k, ok, ta, tb)) != DATAMUNGE_OK) goto done;
        for (size_t row = 0; row < k; ++row) out->covariance[row * k + c] = tb[row];
      }
    }
  }
  out->n = n;
  out->d = d;
  out->p = p;
  out->q = q;
  out->mean_coefficients = dalloc(p * d);
  out->mean_standard_errors = dalloc(p * d);
  out->precision_coefficients = dalloc(q);
  out->precision_standard_errors = dalloc(q);
  out->fitted_mean = dalloc(n * d);
  out->fitted_precision = dalloc(n);
  out->fitted_alpha = dalloc(n * d);
  out->standardized_residuals = dalloc(n * d);
  if (!out->mean_coefficients || !out->mean_standard_errors || !out->precision_coefficients ||
      !out->precision_standard_errors || !out->fitted_mean || !out->fitted_precision || !out->fitted_alpha ||
      !out->standardized_residuals) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < p * d; ++i) out->mean_standard_errors[i] = NAN;
  for (size_t j = 0; j < d; ++j) {
    if (j == options->base) continue;
    for (size_t c = 0; c < p; ++c) {
      const size_t row = block(&pr, j) * p + c;
      out->mean_coefficients[c * d + j] = theta[row];
      if (out->covariance_size == k) out->mean_standard_errors[c * d + j] = sqrt(out->covariance[row * k + row]);
    }
  }
  for (size_t c = 0; c < q; ++c) {
    out->precision_coefficients[c] = theta[p * (d - 1) + c];
    out->precision_standard_errors[c] = NAN;
  }
  if (out->covariance_size == k)
    for (size_t c = 0; c < q; ++c) {
      const size_t row = p * (d - 1) + c;
      out->precision_standard_errors[c] = sqrt(out->covariance[row * k + row]);
    }
  predictions(&pr, theta, n, out->fitted_mean, out->fitted_precision, out->fitted_alpha);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j) {
      const double m = out->fitted_mean[i * d + j];
      out->standardized_residuals[i * d + j] = (y[i * d + j] - m) / sqrt(m * (1 - m) / (1 + out->fitted_precision[i]));
    }
done:
  datamunge_free(y);
  datamunge_free(log_y);
  datamunge_free(theta);
  datamunge_free(r);
  datamunge_free(b);
  datamunge_free(score);
  datamunge_free(info);
  datamunge_free(L);
  datamunge_free(step);
  datamunge_free(next);
  datamunge_free(observed);
  datamunge_free(ta);
  datamunge_free(tb);
  datamunge_free(sa);
  datamunge_free(sb);
  problem_free(&pr);
  if (st != DATAMUNGE_OK) datamunge_stats_DirichletRegression_clear(out);
  return st;
}
