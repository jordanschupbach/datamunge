/* Shared checked Newton producer for LogitBoost fits and round capture. */
#include <datamunge/algorithms/logitboost.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_RegressionStump Stump;
typedef datamunge_algorithms_LogitBoostModel Model;
typedef datamunge_algorithms_LogitBoostTrace Trace;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status invalid(const char* msg) {
  return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", msg), DATAMUNGE_INVALID_ARGUMENT;
}

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/* Midpoint without overflow for operands whose sum overflows (both are then large). */
static double safe_midpoint(double a, double b) { return a / 2 + b / 2; }

datamunge_status datamunge_algorithms_fit_regression_stump(const double* X, size_t n, size_t dim, const double* z,
                                                           const double* w, Stump* out) {
  memset(out, 0, sizeof *out);
  if (n > SIZE_MAX / (2 * sizeof(double))) return no_memory();
  double* vals = (double*)datamunge_alloc(2 * n * sizeof(double) + sizeof(double));
  if (!vals) return no_memory();
  double* thresholds = vals + n;
  Stump best = {0, 0, 0, 0};
  double best_sse = INFINITY;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t f = 0; f < dim && !st; ++f) {
    for (size_t i = 0; i < n; ++i) vals[i] = X[i * dim + f];
    qsort(vals, n, sizeof(double), cmp_double);
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
      if (!m || !(vals[m - 1] == vals[i])) vals[m++] = vals[i];
    size_t nt = 0;
    double below = vals[0] - 1.0;
    if (!(below < vals[0])) below = nextafter(vals[0], -INFINITY);
    thresholds[nt++] = isfinite(below) ? below : vals[m - 1];
    for (size_t k = 0; k + 1 < m; ++k) {
      double mid = .5 * (vals[k] + vals[k + 1]);
      if (!isfinite(mid)) mid = safe_midpoint(vals[k], vals[k + 1]);
      if (mid >= vals[k + 1]) mid = vals[k];
      thresholds[nt++] = mid;
    }
    for (size_t t = 0; t < nt; ++t) {
      const double thr = thresholds[t];
      double wl = 0, wr = 0, wzl = 0, wzr = 0;
      for (size_t i = 0; i < n; ++i) {
        if (X[i * dim + f] <= thr) {
          wl += w[i];
          wzl += w[i] * z[i];
        } else {
          wr += w[i];
          wzr += w[i] * z[i];
        }
      }
      const double ml = wl > 0 ? wzl / wl : 0.0;
      const double mr = wr > 0 ? wzr / wr : 0.0;
      double sse = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const double pred = (X[i * dim + f] <= thr) ? ml : mr;
        sse += w[i] * (z[i] - pred) * (z[i] - pred);
      }
      if (!isfinite(sse) || !isfinite(ml) || !isfinite(mr)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "logitboost: nonfinite weighted fit");
        break;
      }
      if (sse < best_sse) {
        best_sse = sse;
        best.feature = f;
        best.threshold = thr;
        best.left_value = ml;
        best.right_value = mr;
      }
    }
  }
  datamunge_free(vals);
  if (!st) *out = best;
  return st;
}

datamunge_status datamunge_algorithms_regression_stump_predict(const Stump* s, const double* x, size_t dim,
                                                               double* out) {
  if (s->feature >= dim || !isfinite(s->threshold) || !isfinite(s->left_value) || !isfinite(s->right_value))
    return invalid("logitboost: invalid stump or query dimension");
  for (size_t k = 0; k < dim; ++k)
    if (!isfinite(x[k])) return invalid("logitboost: nonfinite query");
  *out = (x[s->feature] <= s->threshold) ? s->left_value : s->right_value;
  return DATAMUNGE_OK;
}

static double* dup_doubles(const double* p, size_t n) {
  double* out = (double*)datamunge_alloc(n ? n * sizeof(double) : 1);
  if (out && n) memcpy(out, p, n * sizeof(double));
  return out;
}

static datamunge_status fit(const double* X, size_t n, size_t dim, const int* labels, size_t label_count,
                            size_t num_rounds, double max_response, Trace* capture, size_t max_entries, Model* model) {
  if (n != label_count) return invalid("logitboost: size mismatch");
  if (!isfinite(max_response) || max_response <= 0) return invalid("logitboost: response cap must be positive finite");
  for (size_t i = 0; i < n; ++i) {
    if (!dim || (labels[i] != 0 && labels[i] != 1)) return invalid("logitboost: invalid matrix or labels");
    for (size_t k = 0; k < dim; ++k)
      if (!isfinite(X[i * dim + k])) return invalid("logitboost: nonfinite feature");
  }
  if (n > (SIZE_MAX - 1) / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "logitboost: capture geometry overflow");
  if (capture && n && max_entries && num_rounds > max_entries / (1 + 3 * n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "logitboost: trace quota");
  if (capture) capture->n = n;
  if (n == 0) return DATAMUNGE_OK;
  if (num_rounds > SIZE_MAX / sizeof(Stump) || n > SIZE_MAX / (4 * sizeof(double))) return no_memory();
  model->stumps = (Stump*)datamunge_alloc(num_rounds ? num_rounds * sizeof(Stump) : 1);
  model->log_likelihood = (double*)datamunge_alloc(num_rounds ? num_rounds * sizeof(double) : 1);
  if (capture) {
    capture->rounds = (datamunge_algorithms_LogitBoostRound*)datamunge_calloc(num_rounds ? num_rounds : 1,
                                                                              sizeof *capture->rounds);
    if (!capture->rounds) return no_memory();
  }
  double* work = (double*)datamunge_alloc(4 * n * sizeof(double));
  if (!model->stumps || !model->log_likelihood || !work) {
    datamunge_free(work);
    return no_memory();
  }
  double *F = work, *p = work + n, *z = work + 2 * n, *w = work + 3 * n;
  for (size_t i = 0; i < n; ++i) F[i] = 0.0, p[i] = 0.5;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t t = 0; t < num_rounds && !st; ++t) {
    for (size_t i = 0; i < n; ++i) {
      double pw = p[i] * (1.0 - p[i]);
      if (pw < 1e-12) pw = 1e-12;
      double zi = ((double)labels[i] - p[i]) / pw;
      const double hi = max_response < zi ? max_response : zi;
      zi = hi < -max_response ? -max_response : hi;
      z[i] = zi;
      w[i] = pw;
    }
    Stump stump;
    if ((st = datamunge_algorithms_fit_regression_stump(X, n, dim, z, w, &stump))) break;
    model->stumps[model->round_count] = stump;
    double loglik = 0.0;
    for (size_t i = 0; i < n && !st; ++i) {
      double v = 0;
      if ((st = datamunge_algorithms_regression_stump_predict(&stump, X + i * dim, dim, &v))) break;
      F[i] += 0.5 * v;
      if (!isfinite(F[i])) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "logitboost: nonfinite score");
        break;
      }
      p[i] = 1.0 / (1.0 + exp(-2.0 * F[i]));
      double pi = p[i] < 1.0 - 1e-12 ? p[i] : 1.0 - 1e-12;
      pi = pi < 1e-12 ? 1e-12 : pi;
      loglik += labels[i] ? log(pi) : log(1.0 - pi);
    }
    if (st) break;
    model->log_likelihood[model->round_count++] = loglik;
    if (capture) {
      datamunge_algorithms_LogitBoostRound* r = &capture->rounds[capture->round_count];
      r->responses = dup_doubles(z, n);
      r->weights = dup_doubles(w, n);
      r->probabilities = dup_doubles(p, n);
      ++capture->round_count;
      if (!r->responses || !r->weights || !r->probabilities) st = no_memory();
      r->stump = stump;
      r->log_likelihood = loglik;
    }
  }
  datamunge_free(work);
  return st;
}

void datamunge_algorithms_LogitBoostModel_free(Model* p) {
  if (!p) return;
  datamunge_free(p->stumps);
  datamunge_free(p->log_likelihood);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LogitBoostTrace_free(Trace* p) {
  if (!p) return;
  datamunge_algorithms_LogitBoostModel_free(&p->model);
  for (size_t k = 0; k < p->round_count; ++k) {
    datamunge_free(p->rounds[k].responses);
    datamunge_free(p->rounds[k].weights);
    datamunge_free(p->rounds[k].probabilities);
  }
  datamunge_free(p->rounds);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_logitboost_train(const double* features, size_t n, size_t dim, const int* labels,
                                                       size_t label_count, size_t num_rounds, double max_response,
                                                       Model* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = fit(features, n, dim, labels, label_count, num_rounds, max_response, NULL, 0, out);
  if (st) datamunge_algorithms_LogitBoostModel_free(out);
  return st;
}

datamunge_status datamunge_algorithms_logitboost_trace(const double* features, size_t n, size_t dim, const int* labels,
                                                       size_t label_count, size_t num_rounds, double max_response,
                                                       size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st =
      fit(features, n, dim, labels, label_count, num_rounds, max_response, out, max_entries, &out->model);
  if (st) datamunge_algorithms_LogitBoostTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_logitboost_probability(const Model* model, const double* x, size_t dim,
                                                             double* out) {
  double F = 0.0;
  for (size_t k = 0; k < model->round_count; ++k) {
    double v = 0;
    DATAMUNGE_TRY(datamunge_algorithms_regression_stump_predict(&model->stumps[k], x, dim, &v));
    F += 0.5 * v;
    if (!isfinite(F)) return datamunge_error(DATAMUNGE_OVERFLOW, "logitboost: nonfinite score");
  }
  *out = 1.0 / (1.0 + exp(-2.0 * F));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_logitboost_predict(const Model* model, const double* x, size_t dim, int* out) {
  double p = 0;
  DATAMUNGE_TRY(datamunge_algorithms_logitboost_probability(model, x, dim, &p));
  *out = p >= 0.5 ? 1 : 0;
  return DATAMUNGE_OK;
}
