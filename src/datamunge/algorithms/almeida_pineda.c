/** @file almeida_pineda.c
 *  @brief Forward and adjoint relaxations, gradients and training for Almeida-Pineda networks
 *         (see almeida_pineda.h).
 */
#include <datamunge/algorithms/almeida_pineda.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "almeida_pineda: out of memory"); }

/* Zeroed array of count doubles (count may be 0: a 1-element block keeps NULL for failure only). */
static double* zeros(size_t count) { return datamunge_calloc(count ? count : 1, sizeof(double)); }

static datamunge_status square_size(size_t n, size_t* out) {
  if (n != 0 && n > SIZE_MAX / sizeof(double) / n) return no_memory();
  *out = n * n;
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AlmeidaPinedaNetwork_free(datamunge_algorithms_AlmeidaPinedaNetwork* net) {
  if (!net) return;
  datamunge_free(net->output_units);
  datamunge_free(net->W);
  memset(net, 0, sizeof *net);
}

void datamunge_algorithms_AlmeidaPinedaState_free(datamunge_algorithms_AlmeidaPinedaState* state) {
  if (!state) return;
  datamunge_free(state->x);
  datamunge_free(state->a);
  datamunge_free(state->residuals);
  memset(state, 0, sizeof *state);
}

void datamunge_algorithms_AlmeidaPinedaGradient_free(datamunge_algorithms_AlmeidaPinedaGradient* g) {
  if (!g) return;
  datamunge_free(g->dW);
  datamunge_algorithms_AlmeidaPinedaState_free(&g->forward);
  datamunge_free(g->y);
  datamunge_free(g->adjoint_residuals);
  memset(g, 0, sizeof *g);
}

void datamunge_algorithms_AlmeidaPinedaResult_free(datamunge_algorithms_AlmeidaPinedaResult* r) {
  if (!r) return;
  datamunge_algorithms_AlmeidaPinedaNetwork_free(&r->net);
  datamunge_free(r->error_history);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_algorithms_almeida_pineda_network(size_t num_units, size_t num_inputs,
                                                             const size_t* output_units, size_t output_count,
                                                             double init_sd, uint64_t seed,
                                                             datamunge_algorithms_AlmeidaPinedaNetwork* out) {
  memset(out, 0, sizeof *out);
  if (num_inputs >= num_units)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_network: need at least one free unit");
  for (size_t k = 0; k < output_count; ++k)
    if (output_units[k] < num_inputs || output_units[k] >= num_units)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_network: output units must be free units");
  size_t nn = 0;
  DATAMUNGE_TRY(square_size(num_units, &nn));
  out->W = zeros(nn);
  out->output_units = datamunge_alloc((output_count ? output_count : 1) * sizeof(size_t));
  datamunge_random_MersenneTwister64* engine = datamunge_alloc(sizeof *engine);
  if (!out->W || !out->output_units || !engine) {
    datamunge_free(engine);
    datamunge_algorithms_AlmeidaPinedaNetwork_free(out);
    return no_memory();
  }
  out->num_units = num_units;
  out->num_inputs = num_inputs;
  out->output_count = output_count;
  if (output_count) memcpy(out->output_units, output_units, output_count * sizeof(size_t));
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  for (size_t i = num_inputs; i < num_units; ++i)
    for (size_t j = 0; j < num_units; ++j)
      if (i != j) {
        double z = 0.0;
        datamunge_random_normal(&source, &z);
        out->W[i * num_units + j] = z * init_sd + 0.0;
      }
  datamunge_free(engine);
  return DATAMUNGE_OK;
}

/* Appends value to a growing array. */
static datamunge_status push(double** data, size_t size, size_t* cap, double value) {
  if (size == *cap) {
    const size_t ncap = *cap ? 2 * *cap : 16;
    double* p = datamunge_realloc(*data, ncap * sizeof *p);
    if (!p) return no_memory();
    *data = p;
    *cap = ncap;
  }
  (*data)[size] = value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_almeida_pineda_settle(const datamunge_algorithms_AlmeidaPinedaNetwork* net,
                                                            const double* input, size_t input_size,
                                                            const datamunge_algorithms_AlmeidaPinedaSettleOptions* options,
                                                            datamunge_algorithms_AlmeidaPinedaState* s) {
  memset(s, 0, sizeof *s);
  const size_t n = net->num_units, m = net->num_inputs;
  if (input_size < m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_settle: input shorter than num_inputs");
  if (m > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_settle: num_inputs exceeds num_units");
  const double* W = net->W;
  s->x = zeros(n);
  s->a = zeros(n);
  double* next = zeros(n);
  size_t cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!s->x || !s->a || !next) {
    st = no_memory();
    goto done;
  }
  s->num_units = n;
  if (m) memcpy(s->x, input, m * sizeof(double));
  for (s->iterations = 0; s->iterations < options->max_iterations;) {
    double change = 0.0;
    for (size_t i = m; i < n; ++i) {
      double sum = 0.0;
      for (size_t j = 0; j < n; ++j) sum += W[i * n + j] * s->x[j];
      next[i] = (1.0 - options->relax) * s->x[i] + options->relax * tanh(sum);
      const double d = fabs(next[i] - s->x[i]);
      change = change < d ? d : change;
    }
    if (n > m) memcpy(s->x + m, next + m, (n - m) * sizeof(double));
    st = push(&s->residuals, s->iterations, &cap, change);
    if (st != DATAMUNGE_OK) goto done;
    ++s->iterations;
    if (change < options->tolerance) {
      s->converged = true;
      break;
    }
  }
  for (size_t i = m; i < n; ++i) {
    double sum = 0.0;
    for (size_t j = 0; j < n; ++j) sum += W[i * n + j] * s->x[j];
    s->a[i] = sum;
  }
done:
  datamunge_free(next);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AlmeidaPinedaState_free(s);
  return st;
}

datamunge_status datamunge_algorithms_almeida_pineda_gradient(const datamunge_algorithms_AlmeidaPinedaNetwork* net,
                                                              const double* input, size_t input_size,
                                                              const double* target, size_t target_size,
                                                              const datamunge_algorithms_AlmeidaPinedaSettleOptions* options,
                                                              datamunge_algorithms_AlmeidaPinedaGradient* g) {
  memset(g, 0, sizeof *g);
  const size_t n = net->num_units, m = net->num_inputs;
  if (target_size != net->output_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "almeida_pineda_gradient: one target per output unit is needed");
  DATAMUNGE_TRY(datamunge_algorithms_almeida_pineda_settle(net, input, input_size, options, &g->forward));
  for (size_t k = 0; k < net->output_count; ++k)
    if (net->output_units[k] >= n) {
      datamunge_algorithms_AlmeidaPinedaGradient_free(g);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_gradient: output unit outside the network");
    }
  const double* W = net->W;
  const double* x = g->forward.x;
  size_t nn = 0, cap = 0;
  datamunge_status st = square_size(n, &nn);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_AlmeidaPinedaGradient_free(g);
    return st;
  }
  double* e = zeros(n);
  double* fp = zeros(n);
  double* next = zeros(n);
  g->y = zeros(n);
  g->dW = zeros(nn);
  if (!e || !fp || !next || !g->y || !g->dW) {
    st = no_memory();
    goto done;
  }
  for (size_t k = 0; k < net->output_count; ++k) {
    const size_t u = net->output_units[k];
    e[u] = x[u] - target[k];
    g->error += 0.5 * e[u] * e[u];
  }
  for (size_t i = m; i < n; ++i) {
    const double t = tanh(g->forward.a[i]);
    fp[i] = 1.0 - t * t;
  }
  bool adjoint_converged = false;
  for (g->adjoint_iterations = 0; g->adjoint_iterations < options->max_iterations;) {
    double change = 0.0;
    for (size_t i = m; i < n; ++i) {
      double sum = 0.0;
      for (size_t j = m; j < n; ++j) sum += W[j * n + i] * g->y[j];
      next[i] = (1.0 - options->relax) * g->y[i] + options->relax * fp[i] * (sum + e[i]);
      const double d = fabs(next[i] - g->y[i]);
      change = change < d ? d : change;
    }
    if (n > m) memcpy(g->y + m, next + m, (n - m) * sizeof(double));
    st = push(&g->adjoint_residuals, g->adjoint_iterations, &cap, change);
    if (st != DATAMUNGE_OK) goto done;
    ++g->adjoint_iterations;
    if (change < options->tolerance) {
      adjoint_converged = true;
      break;
    }
  }
  g->converged = g->forward.converged && adjoint_converged;
  for (size_t i = m; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (i != j) g->dW[i * n + j] = g->y[i] * x[j];
done:
  datamunge_free(e);
  datamunge_free(fp);
  datamunge_free(next);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AlmeidaPinedaGradient_free(g);
  return st;
}

datamunge_status datamunge_algorithms_almeida_pineda_train(
    const double* const* inputs, const size_t* input_sizes, size_t pattern_count, const double* const* targets,
    const size_t* target_sizes, size_t target_count, size_t num_units, size_t num_inputs, const size_t* output_units,
    size_t output_count, size_t epochs, double learning_rate, uint64_t seed, size_t settle_iters, double relax,
    datamunge_algorithms_AlmeidaPinedaResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_almeida_pineda_network(num_units, num_inputs, output_units, output_count, 0.3,
                                                            seed, &out->net));
  datamunge_algorithms_AlmeidaPinedaSettleOptions options;
  options.max_iterations = settle_iters;
  options.tolerance = 0.0;
  options.relax = relax;
  const size_t n = num_units, nn = n * n; /* n * n fits: the network allocated it */
  double* grad = zeros(nn);
  out->error_history = datamunge_alloc((epochs ? epochs : 1) * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!grad || !out->error_history) {
    st = no_memory();
    goto done;
  }
  for (size_t ep = 0; ep < epochs; ++ep) {
    memset(grad, 0, nn * sizeof(double));
    double total = 0.0;
    for (size_t p = 0; p < pattern_count; ++p) {
      if (p >= target_count) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_train: one target row per input row is needed");
        goto done;
      }
      datamunge_algorithms_AlmeidaPinedaGradient g;
      st = datamunge_algorithms_almeida_pineda_gradient(&out->net, inputs[p], input_sizes[p], targets[p],
                                                        target_sizes[p], &options, &g);
      if (st != DATAMUNGE_OK) goto done;
      total += 2.0 * g.error;
      for (size_t i = num_inputs; i < n; ++i)
        for (size_t j = 0; j < n; ++j) grad[i * n + j] += g.dW[i * n + j];
      datamunge_algorithms_AlmeidaPinedaGradient_free(&g);
    }
    for (size_t i = num_inputs; i < n; ++i)
      for (size_t j = 0; j < n; ++j) out->net.W[i * n + j] -= learning_rate * grad[i * n + j];
    out->error_history[ep] = total / (double)(pattern_count * output_count);
    out->epochs = ep + 1;
  }
done:
  datamunge_free(grad);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AlmeidaPinedaResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_almeida_pineda_predict(const datamunge_algorithms_AlmeidaPinedaNetwork* net,
                                                             const double* input, size_t input_size,
                                                             size_t settle_iters, double relax, double* out) {
  datamunge_algorithms_AlmeidaPinedaSettleOptions options;
  options.max_iterations = settle_iters;
  options.tolerance = 0.0;
  options.relax = relax;
  for (size_t k = 0; k < net->output_count; ++k)
    if (net->output_units[k] >= net->num_units)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "almeida_pineda_predict: output unit outside the network");
  datamunge_algorithms_AlmeidaPinedaState s;
  DATAMUNGE_TRY(datamunge_algorithms_almeida_pineda_settle(net, input, input_size, &options, &s));
  for (size_t k = 0; k < net->output_count; ++k) out[k] = s.x[net->output_units[k]];
  datamunge_algorithms_AlmeidaPinedaState_free(&s);
  return DATAMUNGE_OK;
}
