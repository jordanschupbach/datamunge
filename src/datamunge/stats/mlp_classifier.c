/** @file mlp_classifier.c
 *  @brief Native mini-batch MLP training, inference and plots.
 */
#include <datamunge/stats/mlp_classifier.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief Offsets into packed neuron and parameter arrays for one affine layer. */
typedef struct Layer {
  size_t input;   /**< Beginning of layer input activations. */
  size_t output;  /**< Beginning of layer output activations. */
  size_t weights; /**< Row-major weight matrix offset. */
  size_t biases;  /**< Bias vector offset. */
} Layer;

/** @brief Owns layer parameters, normalization and training diagnostics. */
struct datamunge_stats_MLPClassifier {
  Layer* layers;            /**< Affine layers in forward order. */
  size_t* units;            /**< One width per input and output. */
  double* params;           /**< Layer weights followed by their biases. */
  double* mean;             /**< Predictor centers. */
  double* scale;            /**< Predictor scales. */
  double* minimum;          /**< Training predictor minima. */
  double* maximum;          /**< Training predictor maxima. */
  double* loss;             /**< Epoch loss curve. */
  size_t* fitted;           /**< Fitted labels in retained row order. */
  double* confusion;        /**< Confusion matrix, actual by predicted. */
  size_t depth;             /**< Affine layer count. */
  size_t neurons;           /**< Total activation buffer length. */
  size_t parameters;        /**< Trainable parameter count. */
  size_t rows;              /**< Complete training rows. */
  size_t epochs;            /**< Length of loss. */
  size_t correct;           /**< Number of correctly classified training rows. */
  int converged;            /**< Final loss change below tolerance, or a single epoch. */
  datamunge_stats_MLPActivation activation; /**< Shared hidden nonlinearity. */
};

/** @brief Convenience name for the classifier in private kernels. */
typedef datamunge_stats_MLPClassifier Model;

/** @brief Reports a matrix or output shape mismatch. */
static datamunge_status invalid_shape(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: incompatible input or output shape");
}

/** @brief Reports a network or training shape that cannot be allocated. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MLPClassifier: dimensions are too large");
}

/** @brief Reports unavailable allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "MLPClassifier: out of memory");
}

datamunge_stats_MLPClassifierOptions datamunge_stats_MLPClassifierOptions_default(void) {
  /** @brief Width backing the borrowed default architecture. */
  static const size_t hidden[] = {16};
  return (datamunge_stats_MLPClassifierOptions){datamunge_cvec_sz_of(hidden, 1),
      DATAMUNGE_STATS_MLP_RELU, 0.05, 400, 32, 0.0, 42, 1};
}

datamunge_status datamunge_stats_MLPClassifierOptions_check(const datamunge_stats_MLPClassifierOptions* options) {
  if (!options) return invalid_shape();
  if (options->activation != DATAMUNGE_STATS_MLP_RELU && options->activation != DATAMUNGE_STATS_MLP_TANH &&
      options->activation != DATAMUNGE_STATS_MLP_SIGMOID)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: activation must be 'relu', 'tanh', or 'sigmoid'");
  if (!options->max_epochs)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: max_epochs must be at least 1");
  if (options->learning_rate <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: learning_rate must be positive");
  return DATAMUNGE_OK;
}

void datamunge_stats_MLPClassifier_free(datamunge_stats_MLPClassifier* model) {
  if (!model) return;
  datamunge_free(model->layers);
  datamunge_free(model->units);
  datamunge_free(model->params);
  datamunge_free(model->mean);
  datamunge_free(model->scale);
  datamunge_free(model->minimum);
  datamunge_free(model->maximum);
  datamunge_free(model->loss);
  datamunge_free(model->fitted);
  datamunge_free(model->confusion);
  datamunge_free(model);
}

/** @brief Computes packed offsets with checked dimension arithmetic. */
static datamunge_status set_layers(Model* model, size_t p, size_t k, datamunge_cvec_sz hidden) {
  const size_t limit = SIZE_MAX / sizeof(double);
  model->depth = hidden.size + 1;
  model->units = datamunge_alloc((model->depth + 1) * sizeof *model->units);
  model->layers = datamunge_alloc(model->depth * sizeof *model->layers);
  if (!model->units || !model->layers) return no_memory();
  model->units[0] = p;
  for (size_t i = 0; i < hidden.size; ++i) model->units[i + 1] = datamunge_cvec_sz_get(hidden, i);
  model->units[model->depth] = k;
  model->neurons = p;
  for (size_t l = 0; l < model->depth; ++l) {
    const size_t in = model->units[l], out = model->units[l + 1];
    const size_t available = limit - model->parameters;
    if (out > limit - model->neurons || out > available || (out && in > (available - out) / out))
      return too_large();
    const size_t weights = model->parameters, biases = weights + in * out;
    model->layers[l] = (Layer){model->neurons - in, model->neurons, weights, biases};
    model->neurons += out;
    model->parameters = biases + out;
  }
  return DATAMUNGE_OK;
}

/** @brief Allocates arrays and fitted diagnostics with validated extents. */
static datamunge_status allocate_model(Model* model, datamunge_cmat_f64 x, size_t k,
                                       const datamunge_stats_MLPClassifierOptions* opt) {
  const size_t limit = SIZE_MAX / sizeof(double);
  if (x.rows > limit / x.cols || x.rows > SIZE_MAX / sizeof(size_t) || k > limit / k ||
      opt->max_epochs > limit || opt->hidden.size > SIZE_MAX / sizeof(Layer) - 1 ||
      opt->hidden.size > SIZE_MAX / sizeof(size_t) - 2)
    return too_large();
  model->rows = x.rows;
  model->epochs = opt->max_epochs;
  model->activation = opt->activation;
  DATAMUNGE_TRY(set_layers(model, x.cols, k, opt->hidden));
  model->params = datamunge_calloc(model->parameters, sizeof *model->params);
  model->mean = datamunge_calloc(x.cols, sizeof *model->mean);
  model->scale = datamunge_alloc(x.cols * sizeof *model->scale);
  model->minimum = datamunge_alloc(x.cols * sizeof *model->minimum);
  model->maximum = datamunge_alloc(x.cols * sizeof *model->maximum);
  model->loss = datamunge_alloc(opt->max_epochs * sizeof *model->loss);
  model->fitted = datamunge_alloc(x.rows * sizeof *model->fitted);
  model->confusion = datamunge_calloc(k * k, sizeof *model->confusion);
  if (!model->params || !model->mean || !model->scale || !model->minimum || !model->maximum ||
      !model->loss || !model->fitted || !model->confusion)
    return no_memory();
  return DATAMUNGE_OK;
}

/** @brief Records feature ranges, estimates population scales and packs standardized rows. */
static void standardize(Model* model, datamunge_cmat_f64 x, int enabled, double* packed) {
  for (size_t j = 0; j < x.cols; ++j) {
    double lo = datamunge_cmat_f64_get(x, 0, j), hi = lo, sum = 0.0;
    for (size_t i = 0; i < x.rows; ++i) {
      const double value = datamunge_cmat_f64_get(x, i, j);
      if (value < lo) lo = value;
      if (hi < value) hi = value;
      if (enabled) sum += value;
    }
    model->minimum[j] = lo;
    model->maximum[j] = hi;
    model->scale[j] = 1.0;
    if (enabled) {
      model->mean[j] = sum / (double)x.rows;
      double ss = 0.0;
      for (size_t i = 0; i < x.rows; ++i) {
        const double d = datamunge_cmat_f64_get(x, i, j) - model->mean[j];
        ss += d * d;
      }
      const double sd = sqrt(ss / (double)x.rows);
      model->scale[j] = sd < 1e-12 ? 1.0 : sd;
    }
  }
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j)
      packed[i * x.cols + j] = (datamunge_cmat_f64_get(x, i, j) - model->mean[j]) / model->scale[j];
}

/** @brief Evaluates the logistic sigmoid. */
static double sigmoid(double z) { return 1.0 / (1.0 + exp(-z)); }

/** @brief Applies the selected hidden activation in place. */
static void activate(double* z, size_t n, datamunge_stats_MLPActivation act) {
  switch (act) {
    case DATAMUNGE_STATS_MLP_RELU:
      for (size_t i = 0; i < n; ++i) z[i] = z[i] > 0.0 ? z[i] : 0.0;
      break;
    case DATAMUNGE_STATS_MLP_TANH:
      for (size_t i = 0; i < n; ++i) z[i] = tanh(z[i]);
      break;
    case DATAMUNGE_STATS_MLP_SIGMOID:
      for (size_t i = 0; i < n; ++i) z[i] = sigmoid(z[i]);
      break;
  }
}

/** @brief Multiplies each delta by the derivative at its pre-activation. */
static void apply_derivative(double* delta, const double* z, size_t n, datamunge_stats_MLPActivation act) {
  switch (act) {
    case DATAMUNGE_STATS_MLP_RELU:
      for (size_t i = 0; i < n; ++i) delta[i] *= z[i] > 0.0 ? 1.0 : 0.0;
      break;
    case DATAMUNGE_STATS_MLP_TANH:
      for (size_t i = 0; i < n; ++i) {
        const double v = tanh(z[i]);
        delta[i] *= 1.0 - v * v;
      }
      break;
    case DATAMUNGE_STATS_MLP_SIGMOID:
      for (size_t i = 0; i < n; ++i) {
        const double v = sigmoid(z[i]);
        delta[i] *= v * (1.0 - v);
      }
      break;
  }
}

/** @brief Finds the first maximum, including the legacy comparison behavior for NaN. */
static size_t argmax(const double* v, size_t k) {
  size_t best = 0;
  for (size_t j = 1; j < k; ++j)
    if (v[best] < v[j]) best = j;
  return best;
}

/** @brief Normalizes logits in place with max subtraction. */
static void softmax(double* v, size_t k) {
  const double maximum = v[argmax(v, k)];
  double sum = 0.0;
  for (size_t j = 0; j < k; ++j) {
    v[j] = exp(v[j] - maximum);
    sum += v[j];
  }
  for (size_t j = 0; j < k; ++j) v[j] /= sum;
}

/** @brief Evaluates a sample in packed scratch. When z is provided, also saves pre-activations. */
static double* forward(const Model* model, double* a, double* z) {
  for (size_t l = 0; l < model->depth; ++l) {
    const Layer layer = model->layers[l];
    const size_t in = model->units[l], out = model->units[l + 1];
    const double* input = a + layer.input;
    double* output = a + layer.output;
    for (size_t j = 0; j < out; ++j) {
      const double* w = model->params + layer.weights + j * in;
      double sum = model->params[layer.biases + j];
      for (size_t i = 0; i < in; ++i) sum += w[i] * input[i];
      output[j] = sum;
    }
    if (l + 1 == model->depth) break;
    if (z) memcpy(z + layer.output, output, out * sizeof *output);
    activate(output, out, model->activation);
  }
  const size_t k = model->units[model->depth];
  double* output = a + model->neurons - k;
  softmax(output, k);
  return output;
}

/** @brief Accumulates one row's backpropagated gradient using frozen batch parameters. */
static void backward(const Model* model, const double* a, const double* z, size_t target, double* d, double* grad) {
  const size_t k = model->units[model->depth], final = model->neurons - k;
  memcpy(d + final, a + final, k * sizeof *d);
  d[final + target] -= 1.0;
  for (size_t l = model->depth; l-- > 0;) {
    const Layer layer = model->layers[l];
    const size_t in = model->units[l], out = model->units[l + 1];
    const double* delta = d + layer.output;
    for (size_t o = 0; o < out; ++o) {
      grad[layer.biases + o] += delta[o];
      for (size_t i = 0; i < in; ++i) grad[layer.weights + o * in + i] += delta[o] * a[layer.input + i];
    }
    if (l) {
      double* previous = d + layer.input;
      memset(previous, 0, in * sizeof *previous);
      for (size_t o = 0; o < out; ++o) {
        const double* weights = model->params + layer.weights + o * in;
        for (size_t i = 0; i < in; ++i) previous[i] += weights[i] * delta[o];
      }
      apply_derivative(previous, z + layer.input, in, model->activation);
    }
  }
}

/** @brief Applies the same batch-averaged step to each weight and bias. */
static void update(Model* model, const double* grad, double rate, double penalty, double inv) {
  for (size_t l = 0; l < model->depth; ++l) {
    const Layer layer = model->layers[l];
    for (size_t i = layer.weights; i < layer.biases; ++i)
      model->params[i] -= rate * (grad[i] * inv + penalty * model->params[i]);
    for (size_t i = layer.biases; i < layer.biases + model->units[l + 1]; ++i)
      model->params[i] -= rate * grad[i] * inv;
  }
}

/** @brief Initializes weights with an independent normal cache for every layer. */
static datamunge_status initialize(Model* model, datamunge_random_Source* rng,
                                  const datamunge_stats_MLPRandom* compatibility) {
  for (size_t l = 0; l < model->depth; ++l) {
    const size_t in = model->units[l];
    const Layer layer = model->layers[l];
    const double gain = model->activation == DATAMUNGE_STATS_MLP_RELU ? 2.0 : 1.0;
    const double sd = sqrt(gain / (double)in);
    double* weights = model->params + layer.weights;
    const size_t count = layer.biases - layer.weights;
    if (compatibility) {
      DATAMUNGE_TRY(compatibility->initialize(compatibility->user, sd, weights, count));
    } else {
      rng->has_spare = 0;
      for (size_t i = 0; i < count; ++i) {
        double draw = 0.0;
        DATAMUNGE_TRY(datamunge_random_normal(rng, &draw));
        weights[i] = draw * sd;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Shuffles the current row order with the supplied stream or native Fisher-Yates. */
static datamunge_status shuffle_rows(size_t* rows, size_t n, datamunge_random_Source* rng,
                                    const datamunge_stats_MLPRandom* compatibility) {
  if (compatibility) return compatibility->shuffle(compatibility->user, rows, n);
  for (size_t i = n; i > 1; --i) {
    uint64_t j = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, i - 1, &j));
    const size_t last = rows[i - 1];
    rows[i - 1] = rows[j];
    rows[j] = last;
  }
  return DATAMUNGE_OK;
}

/** @brief Evaluates mean cross-entropy in training order, flooring only the logged probability. */
static double training_loss(const Model* model, const double* x, datamunge_cvec_sz y, double* a) {
  double result = 0.0;
  const size_t p = model->units[0];
  for (size_t i = 0; i < y.size; ++i) {
    memcpy(a, x + i * p, p * sizeof *a);
    const double prob = forward(model, a, NULL)[datamunge_cvec_sz_get(y, i)];
    result -= log(prob < 1e-12 ? 1e-12 : prob);
  }
  return result / (double)y.size;
}

/** @brief Runs mini-batches and records the fitted row labels and confusion counts. */
static datamunge_status train(Model* model, const double* x, datamunge_cvec_sz y,
                             const datamunge_stats_MLPClassifierOptions* opt,
                             const datamunge_stats_MLPRandom* compatibility) {
  const size_t n = model->rows, p = model->units[0], k = model->units[model->depth];
  const size_t batch = opt->batch_size && opt->batch_size < n ? opt->batch_size : n;
  if (model->neurons > SIZE_MAX / sizeof(double) / 3) return too_large();
  double* arena = datamunge_alloc(3 * model->neurons * sizeof *arena);
  double* grad = datamunge_alloc(model->parameters * sizeof *grad);
  size_t* order = datamunge_alloc(n * sizeof *order);
  datamunge_status status = DATAMUNGE_OK;
  if (!arena || !grad || !order) {
    status = no_memory();
    goto done;
  }
  double* a = arena;
  double* z = arena + model->neurons;
  double* d = z + model->neurons;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, opt->seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  status = initialize(model, &rng, compatibility);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  for (size_t epoch = 0; epoch < opt->max_epochs; ++epoch) {
    status = shuffle_rows(order, n, &rng, compatibility);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t start = 0; start < n; start += batch) {
      const size_t end = n - start < batch ? n : start + batch;
      const double inv = 1.0 / (double)(end - start);
      memset(grad, 0, model->parameters * sizeof *grad);
      for (size_t b = start; b < end; ++b) {
        const size_t i = order[b];
        if (i >= n) {
          status = invalid_shape();
          goto done;
        }
        memcpy(a, x + i * p, p * sizeof *a);
        forward(model, a, z);
        backward(model, a, z, datamunge_cvec_sz_get(y, i), d, grad);
      }
      update(model, grad, opt->learning_rate, opt->l2, inv);
    }
    model->loss[epoch] = training_loss(model, x, y, a);
  }
  model->converged = model->epochs < 2 || fabs(model->loss[model->epochs - 1] - model->loss[model->epochs - 2]) < 1e-5;
  for (size_t i = 0; i < n; ++i) {
    memcpy(a, x + i * p, p * sizeof *a);
    const size_t predicted = argmax(forward(model, a, NULL), k);
    const size_t actual = datamunge_cvec_sz_get(y, i);
    model->fitted[i] = predicted;
    model->correct += predicted == actual;
    model->confusion[actual * k + predicted] += 1.0;
  }

done:
  datamunge_free(order);
  datamunge_free(grad);
  datamunge_free(arena);
  return status;
}

datamunge_status datamunge_stats_MLPClassifier_fit(
    datamunge_cmat_f64 x, datamunge_cvec_sz y, size_t classes, const datamunge_stats_MLPClassifierOptions* options,
    const datamunge_stats_MLPRandom* random, datamunge_stats_MLPClassifier** out) {
  if (!out) return invalid_shape();
  *out = NULL;
  DATAMUNGE_TRY(datamunge_stats_MLPClassifierOptions_check(options));
  if (!x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: at least one predictor is required");
  if (classes < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "MLPClassifier: response must have at least 2 distinct classes");
  if (!x.rows || !x.data || y.size != x.rows || !y.data || (options->hidden.size && !options->hidden.data) ||
      (random && (!random->initialize || !random->shuffle)))
    return invalid_shape();
  Model* model = datamunge_calloc(1, sizeof *model);
  if (!model) return no_memory();
  datamunge_status status = allocate_model(model, x, classes, options);
  double* packed = NULL;
  if (status == DATAMUNGE_OK) {
    for (size_t i = 0; i < y.size; ++i)
      if (datamunge_cvec_sz_get(y, i) >= classes) {
        status = invalid_shape();
        break;
      }
  }
  if (status == DATAMUNGE_OK) {
    packed = datamunge_alloc(x.rows * x.cols * sizeof *packed);
    if (!packed) status = no_memory();
  }
  if (status == DATAMUNGE_OK) {
    standardize(model, x, options->standardize, packed);
    status = train(model, packed, y, options, random);
  }
  datamunge_free(packed);
  if (status == DATAMUNGE_OK) *out = model;
  else datamunge_stats_MLPClassifier_free(model);
  return status;
}

datamunge_stats_MLPTraining datamunge_stats_MLPClassifier_training(const datamunge_stats_MLPClassifier* model) {
  const size_t k = model->units[model->depth];
  return (datamunge_stats_MLPTraining){datamunge_cvec_sz_of(model->units, model->depth + 1),
      datamunge_cvec_f64_of(model->loss, model->epochs), datamunge_cvec_sz_of(model->fitted, model->rows),
      datamunge_cmat_f64_of(model->confusion, k, k), model->parameters, model->correct, model->converged};
}

double datamunge_stats_MLPClassifier_training_accuracy(const datamunge_stats_MLPClassifier* model) {
  return (double)model->correct / (double)model->rows;
}

/** @brief Evaluates prediction rows once, optionally copying results or counting matches. */
static datamunge_status evaluate(const Model* model, datamunge_cmat_f64 x, datamunge_mat_f64 probabilities,
                                 datamunge_vec_sz labels, datamunge_cvec_sz truth, double* accuracy) {
  if (!model || x.cols != model->units[0] || (x.rows && !x.data)) return invalid_shape();
  const size_t k = model->units[model->depth];
  if ((probabilities.data || probabilities.rows || probabilities.cols) &&
      (probabilities.rows != x.rows || probabilities.cols != k || (x.rows && !probabilities.data)))
    return invalid_shape();
  if ((labels.data || labels.size) && (labels.size != x.rows || (x.rows && !labels.data))) return invalid_shape();
  if (accuracy && (truth.size != x.rows || (x.rows && !truth.data))) return invalid_shape();
  double* a = x.rows ? datamunge_alloc(model->neurons * sizeof *a) : NULL;
  if (x.rows && !a) return no_memory();
  size_t correct = 0;
  for (size_t i = 0; i < x.rows; ++i) {
    for (size_t j = 0; j < x.cols; ++j)
      a[j] = (datamunge_cmat_f64_get(x, i, j) - model->mean[j]) / model->scale[j];
    const double* p = forward(model, a, NULL);
    const size_t best = argmax(p, k);
    if (probabilities.data)
      for (size_t j = 0; j < k; ++j) *datamunge_mat_f64_at(probabilities, i, j) = p[j];
    if (labels.data) *datamunge_vec_sz_at(labels, i) = best;
    if (accuracy) correct += best == datamunge_cvec_sz_get(truth, i);
  }
  if (accuracy) *accuracy = x.rows ? (double)correct / (double)x.rows : 0.0;
  datamunge_free(a);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_MLPClassifier_predict(
    const datamunge_stats_MLPClassifier* model, datamunge_cmat_f64 x, datamunge_mat_f64 probabilities,
    datamunge_vec_sz labels) {
  return evaluate(model, x, probabilities, labels, (datamunge_cvec_sz){0}, NULL);
}

datamunge_status datamunge_stats_MLPClassifier_accuracy(
    const datamunge_stats_MLPClassifier* model, datamunge_cmat_f64 x, datamunge_cvec_sz y, double* out) {
  if (!out) return invalid_shape();
  return evaluate(model, x, (datamunge_mat_f64){0}, (datamunge_vec_sz){0}, y, out);
}

/** @brief Tests the builder operations used by these figures. */
static int valid_plot(const datamunge_plot_PlotBuilder* plot) {
  return plot && plot->vt && plot->vt->set_text && plot->vt->add_series;
}

/** @brief Sets a figure heading and its axis labels. */
static datamunge_status plot_labels(datamunge_plot_PlotBuilder* plot, const char* title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_MLPClassifier_plot_loss(
    const datamunge_stats_MLPClassifier* model, datamunge_plot_PlotBuilder* plot) {
  if (!model || !valid_plot(plot)) return invalid_shape();
  double* epochs = datamunge_alloc(model->epochs * sizeof *epochs);
  if (!epochs) return no_memory();
  for (size_t i = 0; i < model->epochs; ++i) epochs[i] = (double)(i + 1);
  const datamunge_status status = datamunge_plot_line(plot, epochs, model->epochs, model->loss, model->epochs,
      datamunge_text_of("training cross-entropy"), (datamunge_plot_RGB){37, 99, 235, 1.0}, 2.0);
  datamunge_free(epochs);
  DATAMUNGE_TRY(status);
  return plot_labels(plot, "Training Loss Curve", datamunge_text_of("epoch"), datamunge_text_of("mean cross-entropy"));
}

/** @brief Computes a training range with ten percent padding and a minimum pad. */
static void limits(const Model* model, size_t j, double* lo, double* hi) {
  const double range = (model->maximum[j] - model->minimum[j]) * 0.1;
  const double pad = 1e-6 < range ? range : 1e-6;
  *lo = model->minimum[j] - pad;
  *hi = model->maximum[j] + pad;
}

/** @brief Draws one class's background points with its suffixed legend label. */
static datamunge_status region_layer(datamunge_plot_PlotBuilder* plot, size_t c, datamunge_text label,
                                     const double* x, const double* y, size_t n) {
  const char suffix[] = " region";
  if (label.size > SIZE_MAX - sizeof suffix) return too_large();
  if (label.size && !label.data) return invalid_shape();
  char* text = datamunge_alloc(label.size + sizeof suffix);
  if (!text) return no_memory();
  if (label.size) memcpy(text, label.data, label.size);
  memcpy(text + label.size, suffix, sizeof suffix);
  datamunge_plot_RGB color = datamunge_plot_class_color(c);
  color.r += (255 - color.r) * 3 / 4;
  color.g += (255 - color.g) * 3 / 4;
  color.b += (255 - color.b) * 3 / 4;
  const datamunge_status status = datamunge_plot_points(plot, x, n, y, n,
      (datamunge_text){text, label.size + sizeof suffix - 1}, color, 3.0);
  datamunge_free(text);
  return status;
}

datamunge_status datamunge_stats_MLPClassifier_plot_regions(
    const datamunge_stats_MLPClassifier* model, size_t x_feature, size_t y_feature, size_t resolution,
    datamunge_text x_name, datamunge_text y_name, const datamunge_text* labels, datamunge_plot_PlotBuilder* plot) {
  if (!model || model->units[0] != 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "MLPClassifier::plot_decision_regions: model must have exactly 2 predictors");
  if (!valid_plot(plot) || !labels || x_feature >= 2 || y_feature >= 2) return invalid_shape();
  if (resolution && (resolution > SIZE_MAX / (2 * sizeof(double)) / resolution ||
                     resolution > SIZE_MAX / sizeof(size_t) / resolution))
    return too_large();
  const size_t cells = resolution * resolution, k = model->units[model->depth];
  if (k > SIZE_MAX / sizeof(size_t) - 1) return too_large();
  double* a = datamunge_alloc(model->neurons * sizeof *a);
  size_t* classes = cells ? datamunge_alloc(cells * sizeof *classes) : NULL;
  double* xy = cells ? datamunge_alloc(2 * cells * sizeof *xy) : NULL;
  size_t* end = datamunge_calloc(k + 1, sizeof *end);
  datamunge_status status = DATAMUNGE_OK;
  if (!a || !end || (cells && (!classes || !xy))) {
    status = no_memory();
    goto done;
  }
  double lo_x, hi_x, lo_y, hi_y;
  limits(model, x_feature, &lo_x, &hi_x);
  limits(model, y_feature, &lo_y, &hi_y);
  for (size_t i = 0; i < cells; ++i) {
    const double x = lo_x + (hi_x - lo_x) * (double)(i / resolution) / (double)(resolution - 1);
    const double y = lo_y + (hi_y - lo_y) * (double)(i % resolution) / (double)(resolution - 1);
    a[0] = a[1] = 0.0;
    a[x_feature] = (x - model->mean[x_feature]) / model->scale[x_feature];
    a[y_feature] = (y - model->mean[y_feature]) / model->scale[y_feature];
    classes[i] = argmax(forward(model, a, NULL), k);
    ++end[classes[i] + 1];
  }
  for (size_t j = 1; j <= k; ++j) end[j] += end[j - 1];
  for (size_t i = 0; i < cells; ++i) {
    const size_t dest = end[classes[i]]++;
    xy[dest] = lo_x + (hi_x - lo_x) * (double)(i / resolution) / (double)(resolution - 1);
    xy[cells + dest] = lo_y + (hi_y - lo_y) * (double)(i % resolution) / (double)(resolution - 1);
  }
  for (size_t j = 0; j < k && status == DATAMUNGE_OK; ++j) {
    const size_t first = j ? end[j - 1] : 0;
    status = region_layer(plot, j, labels[j], xy ? xy + first : NULL, xy ? xy + cells + first : NULL, end[j] - first);
  }
  if (status == DATAMUNGE_OK) status = plot_labels(plot, "MLP Decision Regions", x_name, y_name);
done:
  datamunge_free(end);
  datamunge_free(xy);
  datamunge_free(classes);
  datamunge_free(a);
  return status;
}
