/** @file structured_svm.c
 *  @brief Loss-augmented shrink/subgradient training and objective diagnostics
 *         (C port of structured_svm.cpp). */
#include <datamunge/algorithms/structured_svm.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <limits.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_StructuredSVMParameters datamunge_algorithms_StructuredSVMParameters_default(void) {
  datamunge_algorithms_StructuredSVMParameters p = {.01, 50, 0};
  return p;
}

datamunge_algorithms_StructuredSVMOptions datamunge_algorithms_StructuredSVMOptions_default(void) {
  datamunge_algorithms_StructuredSVMOptions o = {1000000, 20000000, 200000000, 1000000};
  return o;
}

void datamunge_algorithms_StructuredSVMRun_free(datamunge_algorithms_StructuredSVMRun* run) {
  if (!run) return;
  datamunge_free(run->weights);
  datamunge_free(run->epochs);
  datamunge_free(run->steps);
  datamunge_free(run->step_weights);
  memset(run, 0, sizeof *run);
}

static datamunge_status arith(void) { return datamunge_error(DATAMUNGE_OVERFLOW, "multiclass SVM: arithmetic"); }

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "multiclass SVM: out of memory"); }

#define FIN(dst, expr)                     \
  do {                                     \
    double fin_v_ = (expr);                \
    if (!isfinite(fin_v_)) return arith(); \
    dst = fin_v_;                          \
  } while (0)

static datamunge_status check_model(const datamunge_algorithms_StructuredSVMModelView* m) {
  size_t r, j;
  if (!m->num_classes || m->weights.count != m->num_classes || m->dim == SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: fitted model");
  for (r = 0; r < m->weights.count; ++r) {
    if (m->weights.sizes[r] != m->dim + 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: weight shape");
    for (j = 0; j < m->weights.sizes[r]; ++j)
      if (!isfinite(m->weights.rows[r][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: finite weights");
  }
  return DATAMUNGE_OK;
}

static datamunge_status check_data(datamunge_algorithms_StructuredSVMRows X, const int* y, size_t ny, size_t d, size_t k) {
  size_t i, j;
  if (X.count != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: row/label shape");
  for (i = 0; i < X.count; ++i) {
    if (X.sizes[i] != d || y[i] < 0 || (size_t)y[i] >= k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: feature/label shape");
    for (j = 0; j < X.sizes[i]; ++j)
      if (!isfinite(X.rows[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: finite features");
  }
  return DATAMUNGE_OK;
}

typedef struct Work {
  datamunge_algorithms_StructuredSVMRun* r;
  const datamunge_algorithms_StructuredSVMOptions* o;
  size_t operations, retained;
} Work;

static datamunge_status count(Work* w, size_t* counter) {
  if (*counter == SIZE_MAX || w->operations == SIZE_MAX ||
      (w->o->max_selected_operations && w->operations >= w->o->max_selected_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multiclass SVM: actual work");
  ++*counter;
  ++w->operations;
  return DATAMUNGE_OK;
}

static datamunge_status keep(Work* w, size_t n) {
  if (n > SIZE_MAX - w->retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multiclass SVM: history capacity");
  w->retained += n;
  if (w->o->max_history_values && w->retained > w->o->max_history_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multiclass SVM: history");
  return DATAMUNGE_OK;
}

/* bias + w . x over one class row of dim + 1 coefficients. */
static datamunge_status score(const double* w, size_t dim, const double* x, Work* work, double* out) {
  double value = w[dim];
  size_t j;
  if (work) DATAMUNGE_TRY(count(work, &work->r->score_terms));
  for (j = 0; j < dim; ++j) {
    FIN(value, value + w[j] * x[j]);
    if (work) DATAMUNGE_TRY(count(work, &work->r->score_terms));
  }
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status objective(const double* const* W, size_t k, size_t dim, datamunge_algorithms_StructuredSVMRows X,
                                  const int* y, double lambda, Work* work,
                                  datamunge_algorithms_StructuredSVMObjective* out) {
  datamunge_algorithms_StructuredSVMObjective o;
  double norm = 0, hinge = 0;
  size_t c, j, i;
  memset(&o, 0, sizeof o);
  for (c = 0; c < k; ++c)
    for (j = 0; j <= dim; ++j) {
      FIN(norm, norm + W[c][j] * W[c][j]);
      DATAMUNGE_TRY(count(work, &work->r->objective_norm_terms));
    }
  FIN(o.regularizer, .5 * lambda * norm);
  for (i = 0; i < X.count; ++i) {
    double best = -INFINITY, augmented = best, truth = 0;
    size_t predicted = 0, label = (size_t)y[i];
    for (c = 0; c < k; ++c) {
      double value, aug;
      DATAMUNGE_TRY(score(W[c], dim, X.rows[i], work, &value));
      if (value > best) {
        best = value;
        predicted = c;
      }
      FIN(aug, value + (c == label ? 0. : 1.));
      augmented = augmented < aug ? aug : augmented;
      if (c == label) truth = value;
    }
    {
      double diff;
      FIN(diff, augmented - truth);
      FIN(hinge, hinge + diff);
    }
    if (augmented - truth > 0) ++o.violations;
    if (predicted == label) ++o.correct;
  }
  o.mean_hinge = X.count == 0 ? 0 : hinge / (double)X.count;
  FIN(o.value, o.regularizer + o.mean_hinge);
  *out = o;
  return DATAMUNGE_OK;
}

static datamunge_status train(datamunge_algorithms_StructuredSVMRows X, const int* y, size_t ny, size_t k,
                              const datamunge_algorithms_StructuredSVMParameters* p,
                              const datamunge_algorithms_StructuredSVMOptions* o, int capture,
                              datamunge_algorithms_StructuredSVMRun* r, double** W,
                              datamunge_random_MersenneTwister64* engine) {
  size_t n = X.count, d, values, updates, c, t = 1, epoch, step, step_cap = 0, epoch_cap;
  Work work;
  datamunge_random_Source source;
  d = X.sizes[0];
  DATAMUNGE_TRY(check_data(X, y, ny, d, k));
  if (d == SIZE_MAX || k > SIZE_MAX / (d + 1) || (p->epochs && n > (SIZE_MAX - 1) / p->epochs))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multiclass SVM: complete geometry");
  values = k * (d + 1);
  updates = n * p->epochs;
  if ((o->max_model_values && values > o->max_model_values) || (o->max_updates && updates > o->max_updates))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "multiclass SVM: model/update policies");
  r->num_classes = k;
  r->dim = d;
  r->weights = (double*)datamunge_calloc(values, sizeof(double));
  epoch_cap = p->epochs < 63 ? p->epochs + 1 : 64; /* grown below: epochs may be bounded only by work limits */
  r->epochs = (datamunge_algorithms_StructuredSVMEpoch*)datamunge_alloc(epoch_cap * sizeof *r->epochs);
  if (!r->weights || !r->epochs) return nomem();
  for (c = 0; c < k; ++c) W[c] = r->weights + c * (d + 1);
  work.r = r;
  work.o = o;
  work.operations = work.retained = 0;
  DATAMUNGE_TRY(keep(&work, 1));
  r->epochs[0].epoch = 0;
  r->epochs[0].updates = 0;
  DATAMUNGE_TRY(objective((const double* const*)W, k, d, X, y, p->lambda, &work, &r->epochs[0].objective));
  r->epoch_count = 1;
  datamunge_random_MersenneTwister64_seed(engine, p->seed);
  source = datamunge_random_MersenneTwister64_source(engine);
  for (epoch = 0; epoch < p->epochs; ++epoch) {
    for (step = 0; step < n; ++step, ++t) {
      uint64_t pick = 0;
      size_t i, truth, violator = 0, j;
      const double* x;
      double denominator, rate, best = -INFINITY, true_score = 0, shrink, hinge;
      datamunge_random_uniform_u64(&source, 0, (uint64_t)(n - 1), &pick); /* replaces std::uniform_int_distribution */
      i = (size_t)pick;
      truth = (size_t)y[i];
      x = X.rows[i];
      FIN(denominator, p->lambda * (double)t);
      FIN(rate, 1 / denominator);
      if (rate == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "multiclass SVM: lost learning rate");
      for (c = 0; c < k; ++c) {
        double raw, aug;
        DATAMUNGE_TRY(score(W[c], d, x, &work, &raw));
        FIN(aug, raw + (c == truth ? 0. : 1.));
        if (c == truth) true_score = raw;
        if (aug > best) {
          best = aug;
          violator = c;
        }
      }
      FIN(shrink, 1 - rate * p->lambda);
      FIN(hinge, best - true_score);
      for (c = 0; c < k; ++c)
        for (j = 0; j <= d; ++j) {
          FIN(W[c][j], W[c][j] * shrink);
          DATAMUNGE_TRY(count(&work, &r->shrink_assignments));
        }
      if (violator != truth) {
        for (j = 0; j < d; ++j) {
          FIN(W[truth][j], W[truth][j] + rate * x[j]);
          FIN(W[violator][j], W[violator][j] - rate * x[j]);
          DATAMUNGE_TRY(count(&work, &r->hinge_assignments));
          DATAMUNGE_TRY(count(&work, &r->hinge_assignments));
        }
        FIN(W[truth][d], W[truth][d] + rate);
        FIN(W[violator][d], W[violator][d] - rate);
        DATAMUNGE_TRY(count(&work, &r->hinge_assignments));
        DATAMUNGE_TRY(count(&work, &r->hinge_assignments));
      }
      ++r->updates;
      if (capture) {
        datamunge_algorithms_StructuredSVMStep s;
        DATAMUNGE_TRY(keep(&work, 1));
        DATAMUNGE_TRY(keep(&work, values));
        if (r->step_count == step_cap) {
          size_t cap = step_cap ? 2 * step_cap : 16;
          datamunge_algorithms_StructuredSVMStep* grown;
          double* storage;
          grown = (datamunge_algorithms_StructuredSVMStep*)datamunge_realloc(r->steps, cap * sizeof *grown);
          if (!grown) return nomem();
          r->steps = grown;
          storage = (double*)datamunge_realloc(r->step_weights, cap * values * sizeof(double));
          if (!storage) return nomem();
          r->step_weights = storage;
          step_cap = cap;
        }
        s.iteration = t;
        s.example = i;
        s.truth = truth;
        s.violator = violator;
        s.rate = rate;
        s.shrink = shrink;
        s.hinge_before = hinge;
        s.after = NULL;
        memcpy(r->step_weights + r->step_count * values, r->weights, values * sizeof(double));
        r->steps[r->step_count++] = s;
      }
    }
    DATAMUNGE_TRY(keep(&work, 1));
    if (r->epoch_count == epoch_cap) {
      datamunge_algorithms_StructuredSVMEpoch* grown =
          (datamunge_algorithms_StructuredSVMEpoch*)datamunge_realloc(r->epochs, 2 * epoch_cap * sizeof *grown);
      if (!grown) return nomem();
      r->epochs = grown;
      epoch_cap *= 2;
    }
    r->epochs[r->epoch_count].epoch = epoch + 1;
    r->epochs[r->epoch_count].updates = r->updates;
    DATAMUNGE_TRY(objective((const double* const*)W, k, d, X, y, p->lambda, &work, &r->epochs[r->epoch_count].objective));
    ++r->epoch_count;
  }
  for (step = 0; step < r->step_count; ++step) r->steps[step].after = r->step_weights + step * values;
  return DATAMUNGE_OK;
}

static datamunge_status run(datamunge_algorithms_StructuredSVMRows X, const int* y, size_t ny, size_t k,
                            const datamunge_algorithms_StructuredSVMParameters* params,
                            const datamunge_algorithms_StructuredSVMOptions* options, int capture,
                            datamunge_algorithms_StructuredSVMRun* out) {
  datamunge_algorithms_StructuredSVMParameters p =
      params ? *params : datamunge_algorithms_StructuredSVMParameters_default();
  datamunge_algorithms_StructuredSVMOptions o = options ? *options : datamunge_algorithms_StructuredSVMOptions_default();
  datamunge_algorithms_StructuredSVMRun r;
  datamunge_random_MersenneTwister64* engine;
  datamunge_status st;
  double** W;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (!isfinite(p.lambda) || p.lambda <= 0 || X.count != ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: lambda/data shape");
  if (!X.count) return DATAMUNGE_OK;
  if (!k || k > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: classes");
  W = (double**)datamunge_alloc(k * sizeof(double*));
  engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!W || !engine) {
    datamunge_free(W);
    datamunge_free(engine);
    return nomem();
  }
  st = train(X, y, ny, k, &p, &o, capture, &r, W, engine);
  datamunge_free(W);
  datamunge_free(engine);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_StructuredSVMRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_structured_svm_run(datamunge_algorithms_StructuredSVMRows features,
                                                         const int* labels, size_t label_count, size_t num_classes,
                                                         const datamunge_algorithms_StructuredSVMParameters* params,
                                                         const datamunge_algorithms_StructuredSVMOptions* options,
                                                         datamunge_algorithms_StructuredSVMRun* out) {
  return run(features, labels, label_count, num_classes, params, options, 0, out);
}

datamunge_status datamunge_algorithms_structured_svm_trace(datamunge_algorithms_StructuredSVMRows features,
                                                           const int* labels, size_t label_count, size_t num_classes,
                                                           const datamunge_algorithms_StructuredSVMParameters* params,
                                                           const datamunge_algorithms_StructuredSVMOptions* options,
                                                           datamunge_algorithms_StructuredSVMRun* out) {
  return run(features, labels, label_count, num_classes, params, options, 1, out);
}

static datamunge_status check_x(const double* x, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: finite features");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_StructuredSVMModel_score(const datamunge_algorithms_StructuredSVMModelView* model,
                                                               size_t c, const double* x, size_t x_size, double* out) {
  DATAMUNGE_TRY(check_model(model));
  if (c >= model->num_classes || x_size != model->dim)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: class/features");
  DATAMUNGE_TRY(check_x(x, x_size));
  return score(model->weights.rows[c], model->dim, x, NULL, out);
}

datamunge_status datamunge_algorithms_structured_svm_predict(const datamunge_algorithms_StructuredSVMModelView* model,
                                                             const double* x, size_t x_size, size_t* out) {
  size_t best = 0, c;
  double value = -INFINITY;
  DATAMUNGE_TRY(check_model(model));
  if (x_size != model->dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: feature width");
  DATAMUNGE_TRY(check_x(x, x_size));
  for (c = 0; c < model->num_classes; ++c) {
    double s = 0;
    DATAMUNGE_TRY(score(model->weights.rows[c], model->dim, x, NULL, &s));
    if (s > value) {
      value = s;
      best = c;
    }
  }
  *out = best;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_structured_svm_objective(const datamunge_algorithms_StructuredSVMModelView* model,
                                                               datamunge_algorithms_StructuredSVMRows features,
                                                               const int* labels, size_t label_count, double lambda,
                                                               datamunge_algorithms_StructuredSVMObjective* out) {
  datamunge_algorithms_StructuredSVMRun r;
  datamunge_algorithms_StructuredSVMOptions o = datamunge_algorithms_StructuredSVMOptions_default();
  Work work;
  DATAMUNGE_TRY(check_model(model));
  if (!isfinite(lambda) || lambda <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass SVM: lambda");
  DATAMUNGE_TRY(check_data(features, labels, label_count, model->dim, model->num_classes));
  memset(&r, 0, sizeof r);
  work.r = &r;
  work.o = &o;
  work.operations = work.retained = 0;
  return objective(model->weights.rows, model->num_classes, model->dim, features, labels, lambda, &work, out);
}
