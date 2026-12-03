/** @file perceptron.c
 *  @brief Ordered additive perceptron kernel with checked arithmetic and visit capture
 *         (see perceptron.h). */
#include <datamunge/algorithms/perceptron.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Rejects a nonfinite intermediate value. */
static datamunge_status pc_finite(double x, double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "perceptron arithmetic overflow");
  *out = x;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_PerceptronModel_free(datamunge_algorithms_PerceptronModel* model) {
  if (!model) return;
  datamunge_free(model->weights);
  memset(model, 0, sizeof *model);
}

void datamunge_algorithms_PerceptronTrace_free(datamunge_algorithms_PerceptronTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_PerceptronModel_free(&trace->model);
  datamunge_free(trace->visits);
  datamunge_free(trace->visit_weights);
  memset(trace, 0, sizeof *trace);
}

/** @brief Grows the visit arrays of @p t to hold one more visit. */
static datamunge_status pc_reserve(datamunge_algorithms_PerceptronTrace* t, size_t* capacity, size_t d) {
  if (t->visit_count < *capacity) return DATAMUNGE_OK;
  const size_t grow = *capacity ? *capacity * 2 : 16;
  if (grow > SIZE_MAX / sizeof *t->visits || (d && grow > SIZE_MAX / sizeof(double) / d))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "perceptron: out of memory");
  datamunge_algorithms_PerceptronVisit* v =
      (datamunge_algorithms_PerceptronVisit*)datamunge_realloc(t->visits, grow * sizeof *v);
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "perceptron: out of memory");
  t->visits = v;
  if (d) {
    double* w = (double*)datamunge_realloc(t->visit_weights, grow * d * sizeof(double));
    if (!w) return datamunge_error(DATAMUNGE_NO_MEMORY, "perceptron: out of memory");
    t->visit_weights = w;
  }
  *capacity = grow;
  return DATAMUNGE_OK;
}

/** @brief Validated ordered fit; records visits when @p capture. */
static datamunge_status pc_fit(const double* const* x, const size_t* widths, size_t n, const int* y, size_t ny,
                               size_t epochs, double rate, bool capture, size_t cap,
                               datamunge_algorithms_PerceptronTrace* t) {
  if (n != ny || !isfinite(rate) || rate <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "perceptron shapes/rate");
  const size_t d = n ? widths[0] : 0;
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] != d || (y[i] != -1 && y[i] != 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "perceptron shape/label");
    for (size_t j = 0; j < d; ++j)
      if (!isfinite(x[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "perceptron nonfinite feature");
  }
  datamunge_algorithms_PerceptronModel* m = &t->model;
  if (n == 0) return DATAMUNGE_OK;
  if (d) {
    m->weights = (double*)datamunge_calloc(d, sizeof(double));
    if (!m->weights) return datamunge_error(DATAMUNGE_NO_MEMORY, "perceptron: out of memory");
  }
  m->dim = d;
  size_t retained = 0, capacity = 0;
  for (size_t e = 0; e < epochs; ++e) {
    bool mistake = false;
    for (size_t i = 0; i < n; ++i) {
      if (capture) {
        if (d == SIZE_MAX || d + 1 > SIZE_MAX - retained || (cap && (retained > cap || d + 1 > cap - retained)))
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "perceptron history cap");
        retained += d + 1;
      }
      double score = m->bias;
      for (size_t j = 0; j < d; ++j) {
        double prod = 0.0;
        DATAMUNGE_TRY(pc_finite(m->weights[j] * x[i][j], &prod));
        DATAMUNGE_TRY(pc_finite(score + prod, &score));
      }
      const bool update = y[i] * score <= 0;
      if (update) {
        if (m->total_mistakes == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "perceptron update count");
        for (size_t j = 0; j < d; ++j) {
          double step = 0.0;
          DATAMUNGE_TRY(pc_finite(rate * y[i] * x[i][j], &step));
          DATAMUNGE_TRY(pc_finite(m->weights[j] + step, &m->weights[j]));
        }
        DATAMUNGE_TRY(pc_finite(m->bias + rate * y[i], &m->bias));
        ++m->total_mistakes;
        mistake = true;
      }
      if (capture) {
        DATAMUNGE_TRY(pc_reserve(t, &capacity, d));
        const datamunge_algorithms_PerceptronVisit v = {e + 1, i, score, update, m->bias};
        if (d) memcpy(t->visit_weights + t->visit_count * d, m->weights, d * sizeof(double));
        t->visits[t->visit_count++] = v;
      }
    }
    m->epochs_run = e + 1;
    if (!mistake) {
      m->converged = true;
      break;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_perceptron_train(const double* const* rows, const size_t* widths, size_t n,
                                                       const int* labels, size_t label_count, size_t max_epochs,
                                                       double learning_rate,
                                                       datamunge_algorithms_PerceptronModel* out) {
  datamunge_algorithms_PerceptronTrace t;
  memset(&t, 0, sizeof t);
  memset(out, 0, sizeof *out);
  const datamunge_status st =
      pc_fit(rows, widths, n, labels, label_count, max_epochs, learning_rate, false, 0, &t);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PerceptronTrace_free(&t);
    return st;
  }
  *out = t.model;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_perceptron_trace(const double* const* rows, const size_t* widths, size_t n,
                                                       const int* labels, size_t label_count, size_t max_epochs,
                                                       double learning_rate, size_t max_entries,
                                                       datamunge_algorithms_PerceptronTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st =
      pc_fit(rows, widths, n, labels, label_count, max_epochs, learning_rate, true, max_entries, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PerceptronTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_perceptron_predict(const double* weights, size_t dim, double bias,
                                                         const double* x, size_t n, int* out) {
  if (n != dim || !isfinite(bias))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "perceptron prediction shape/bias");
  for (size_t j = 0; j < n; ++j)
    if (!isfinite(x[j]) || !isfinite(weights[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "perceptron prediction finite values");
  double s = bias;
  for (size_t j = 0; j < n; ++j) {
    double prod = 0.0;
    DATAMUNGE_TRY(pc_finite(weights[j] * x[j], &prod));
    DATAMUNGE_TRY(pc_finite(s + prod, &s));
  }
  *out = s > 0 ? 1 : -1;
  return DATAMUNGE_OK;
}
