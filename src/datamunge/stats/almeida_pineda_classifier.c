/** @file almeida_pineda_classifier.c
 *  @brief Standardisation, momentum training, settling and confusion of the Almeida-Pineda classifier
 *         (see almeida_pineda_classifier.h). */
#include <datamunge/stats/almeida_pineda_classifier.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

datamunge_stats_AlmeidaPinedaClassifierOptions datamunge_stats_AlmeidaPinedaClassifierOptions_default(void) {
  datamunge_stats_AlmeidaPinedaClassifierOptions o;
  o.hidden = 5;
  o.epochs = 300;
  o.learning_rate = 0.1;
  o.momentum = 0.9;
  o.init_sd = 0.1;
  o.target = 0.8;
  o.seed = 1;
  o.settle.max_iterations = 500;
  o.settle.tolerance = 1e-9;
  o.settle.relax = 0.5;
  return o;
}

datamunge_status datamunge_stats_AlmeidaPinedaClassifierOptions_validate(
    const datamunge_stats_AlmeidaPinedaClassifierOptions* options) {
  if (options->epochs == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlmeidaPinedaClassifier: epochs must be at least 1");
  return DATAMUNGE_OK;
}

void datamunge_stats_almeida_pineda_classifier_scale(const double* raw, size_t n, size_t p, double* mean,
                                                     double* sd) {
  size_t r, j;
  for (j = 0; j < p; ++j) mean[j] = 0.0, sd[j] = 0.0;
  for (r = 0; r < n; ++r)
    for (j = 0; j < p; ++j) mean[j] += raw[r * p + j] / (double)n;
  for (r = 0; r < n; ++r)
    for (j = 0; j < p; ++j) sd[j] += (raw[r * p + j] - mean[j]) * (raw[r * p + j] - mean[j]);
  for (j = 0; j < p; ++j) sd[j] = sd[j] > 0.0 ? sqrt(sd[j] / (double)(n > 1 ? n - 1 : 1)) : 1.0;
}

void datamunge_stats_almeida_pineda_classifier_inputs(const double* raw, size_t n, size_t p, const double* mean,
                                                      const double* sd, double* out) {
  size_t r, j;
  for (r = 0; r < n; ++r) {
    out[r * (p + 1)] = 1.0;
    for (j = 0; j < p; ++j) out[r * (p + 1) + 1 + j] = (raw[r * p + j] - mean[j]) / sd[j];
  }
}

void datamunge_stats_almeida_pineda_classifier_targets(const size_t* labels, size_t n, size_t classes, double target,
                                                       double* out) {
  size_t r, k;
  for (r = 0; r < n; ++r)
    for (k = 0; k < classes; ++k) out[r * classes + k] = labels[r] == k ? target : -target;
}

/** @brief First index of the largest output-unit activation. */
static size_t arg_max(const double* x, const size_t* outputs, size_t classes) {
  size_t best = 0, k;
  for (k = 1; k < classes; ++k)
    if (x[outputs[k]] > x[outputs[best]]) best = k;
  return best;
}

datamunge_status datamunge_stats_almeida_pineda_classifier_train(
    const double* inputs, const size_t* labels, size_t n, size_t p, size_t classes,
    const datamunge_stats_AlmeidaPinedaClassifierOptions* o, datamunge_algorithms_AlmeidaPinedaNetwork* net,
    const datamunge_stats_AlmeidaPinedaClassifierHistory* h) {
  const size_t m = 1 + p;
  size_t units, k, r, i, j, epoch;
  size_t* outputs = NULL;
  double *velocity = NULL, *grad = NULL, *targets = NULL;
  datamunge_algorithms_AlmeidaPinedaNetwork trained;
  datamunge_status st = DATAMUNGE_OK;
  memset(net, 0, sizeof *net);
  memset(&trained, 0, sizeof trained);
  DATAMUNGE_TRY(datamunge_stats_AlmeidaPinedaClassifierOptions_validate(o));
  if (classes < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlmeidaPinedaClassifier: the response needs at least 2 classes");
  for (r = 0; r < n; ++r)
    if (labels[r] >= classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AlmeidaPinedaClassifier: label index out of range");
  if (o->hidden > SIZE_MAX - m - classes) return datamunge_error(DATAMUNGE_NO_MEMORY, "AlmeidaPinedaClassifier: too many units");
  units = m + o->hidden + classes;
  if (units > SIZE_MAX / sizeof(double) / units || n > SIZE_MAX / sizeof(double) / classes)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "AlmeidaPinedaClassifier: too many units");
  outputs = (size_t*)datamunge_alloc(classes * sizeof(size_t));
  velocity = (double*)datamunge_alloc(units * units * sizeof(double));
  grad = (double*)datamunge_alloc(units * units * sizeof(double));
  targets = (double*)datamunge_alloc((n ? n : 1) * classes * sizeof(double));
  if (!outputs || !velocity || !grad || !targets) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "AlmeidaPinedaClassifier: out of memory");
    goto done;
  }
  for (k = 0; k < classes; ++k) outputs[k] = m + o->hidden + k;
  st = datamunge_algorithms_almeida_pineda_network(units, m, outputs, classes, o->init_sd, o->seed, &trained);
  if (st != DATAMUNGE_OK) goto done;
  datamunge_stats_almeida_pineda_classifier_targets(labels, n, classes, o->target, targets);
  for (i = 0; i < units * units; ++i) velocity[i] = 0.0;
  for (epoch = 1; epoch <= o->epochs; ++epoch) {
    double loss = 0.0, iterations = 0.0, worst = 0.0, unconverged = 0.0, wrong = 0.0;
    for (i = 0; i < units * units; ++i) grad[i] = 0.0;
    for (r = 0; r < n; ++r) {
      datamunge_algorithms_AlmeidaPinedaGradient g;
      double it;
      memset(&g, 0, sizeof g);
      st = datamunge_algorithms_almeida_pineda_gradient(&trained, inputs + r * m, m, targets + r * classes, classes,
                                                        &o->settle, &g);
      if (st != DATAMUNGE_OK) {
        datamunge_algorithms_AlmeidaPinedaGradient_free(&g);
        goto done;
      }
      loss += g.error;
      it = (double)g.forward.iterations;
      iterations += it;
      worst = worst < it ? it : worst;
      unconverged += g.converged ? 0.0 : 1.0;
      wrong += arg_max(g.forward.x, outputs, classes) == labels[r] ? 0.0 : 1.0;
      for (i = m; i < units; ++i)
        for (j = 0; j < units; ++j) grad[i * units + j] += g.dW[i * units + j] / (double)n;
      datamunge_algorithms_AlmeidaPinedaGradient_free(&g);
    }
    h->epoch[epoch - 1] = (double)epoch;
    h->loss[epoch - 1] = loss / (double)n;
    h->train_error[epoch - 1] = wrong / (double)n;
    h->mean_iterations[epoch - 1] = iterations / (double)n;
    h->max_iterations[epoch - 1] = worst;
    h->unconverged[epoch - 1] = unconverged;
    for (i = m; i < units; ++i)
      for (j = 0; j < units; ++j) {
        velocity[i * units + j] = o->momentum * velocity[i * units + j] - o->learning_rate * grad[i * units + j];
        trained.W[i * units + j] += velocity[i * units + j];
      }
  }
  *net = trained;
  memset(&trained, 0, sizeof trained);

done:
  datamunge_algorithms_AlmeidaPinedaNetwork_free(&trained);
  datamunge_free(outputs);
  datamunge_free(velocity);
  datamunge_free(grad);
  datamunge_free(targets);
  return st;
}

datamunge_status datamunge_stats_almeida_pineda_classifier_settle(
    const datamunge_algorithms_AlmeidaPinedaNetwork* net, const double* input, size_t input_size,
    const datamunge_algorithms_AlmeidaPinedaSettleOptions* settle, double* outputs, size_t* best,
    size_t* iterations) {
  datamunge_algorithms_AlmeidaPinedaState s;
  size_t k;
  memset(&s, 0, sizeof s);
  DATAMUNGE_TRY(datamunge_algorithms_almeida_pineda_settle(net, input, input_size, settle, &s));
  if (outputs)
    for (k = 0; k < net->output_count; ++k) outputs[k] = s.x[net->output_units[k]];
  *best = net->output_count ? arg_max(s.x, net->output_units, net->output_count) : 0;
  *iterations = s.iterations;
  datamunge_algorithms_AlmeidaPinedaState_free(&s);
  return DATAMUNGE_OK;
}

void datamunge_stats_almeida_pineda_classifier_confusion(const size_t* actual, const size_t* predicted, size_t n,
                                                         size_t classes, double* counts) {
  size_t i;
  for (i = 0; i < classes * classes; ++i) counts[i] = 0.0;
  for (i = 0; i < n; ++i)
    if (actual[i] < classes) counts[actual[i] * classes + predicted[i]] += 1.0;
}

double datamunge_stats_almeida_pineda_classifier_error(const size_t* actual, const size_t* predicted, size_t n) {
  size_t wrong = 0, i;
  if (!n) return 0.0;
  for (i = 0; i < n; ++i) wrong += actual[i] != predicted[i];
  return (double)wrong / (double)n;
}
