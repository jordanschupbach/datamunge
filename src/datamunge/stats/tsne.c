/** @file tsne.c
 *  @brief Dense affinity calibration and momentum descent for t-SNE.
 */
#include <datamunge/stats/tsne.h>
#include <datamunge/base/alloc.h>

#include "../random/polar_normal.h"
#include "detail/embedding_scatter.h"

#include <math.h>
#include <string.h>

/** @brief Reports a failed allocation.
 *  @return DATAMUNGE_NO_MEMORY with a fitting diagnostic.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "TSNE: out of memory");
}

void datamunge_stats_TSNEFit_clear(datamunge_stats_TSNEFit* fit) {
  if (!fit) return;
  for (size_t i = 0; i < fit->snapshot_count; ++i) datamunge_free(fit->snapshots[i]);
  datamunge_free(fit->snapshots);
  datamunge_free(fit->snapshot_iterations);
  datamunge_free(fit->loss);
  datamunge_free(fit->trace_iterations);
  datamunge_free(fit->embedding);
  datamunge_free(fit->joint_probabilities);
  datamunge_free(fit->conditional_probabilities);
  datamunge_free(fit->achieved_perplexity);
  datamunge_free(fit->kept_rows);
  *fit = (datamunge_stats_TSNEFit){0};
}

datamunge_status datamunge_stats_tsne_check(size_t features, size_t nrows, const datamunge_stats_TSNEOptions* options) {
  if (!options) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: missing options");
  if (options->n_components > 64 || nrows > 2000 || features > 1000 || options->max_iterations > 100000 ||
      options->snapshot_count > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "embedding: resource limit");
  if (!isfinite(options->learning_rate) || options->learning_rate <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: learning rate");
  if (!isfinite(options->perplexity) || !isfinite(options->early_exaggeration) || options->early_exaggeration <= 0 ||
      !isfinite(options->initial_momentum) || !isfinite(options->final_momentum) || options->initial_momentum < 0 ||
      options->initial_momentum >= 1 || options->final_momentum < 0 || options->final_momentum >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: finite options");
  if (!features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: feature_columns must not be empty");
  if (!options->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: n_components must be at least 1");
  if (options->perplexity <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: perplexity must be positive");
  if (options->snapshot_count && !options->snapshot_iterations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: missing snapshot iterations");
  return DATAMUNGE_OK;
}

/** @brief Adds squared pairwise distances for complete feature rows.
 *  @param values Per-feature arrays indexed by original row.
 *  @param features Number of input variables.
 *  @param fit Retained rows and their count.
 *  @param metric Euclidean or Manhattan distance before squaring.
 *  @param squared Output n-by-n workspace. The diagonal is unused.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for nonfinite retained input,
 *          DATAMUNGE_OVERFLOW for nonfinite distances, or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status input_distances(const double* const* values, size_t features, const datamunge_stats_TSNEFit* fit,
    datamunge_stats_DistanceMetric metric, double* squared) {
  const size_t n = fit->observations;
  double* x = datamunge_alloc(n * features * sizeof(double));
  if (!x) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < features; ++j) {
      const double v = values[j][fit->kept_rows[i]];
      if (!isfinite(v)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: nonfinite feature");
        goto done;
      }
      x[i * features + j] = v;
    }
  }

  for (size_t i = 0; i < n; ++i) {
    const double* a = x + i * features;
    for (size_t j = i + 1; j < n; ++j) {
      const double* b = x + j * features;
      double distance = 0.0;
      if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
        for (size_t k = 0; k < features; ++k) {
          const double delta = a[k] - b[k];
          distance += delta * delta;
        }
        distance = sqrt(distance);
      } else {
        for (size_t k = 0; k < features; ++k) distance += fabs(a[k] - b[k]);
      }
      const double d2 = distance * distance;
      if (!isfinite(d2)) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "TSNE: distance overflow");
        goto done;
      }
      squared[i * n + j] = squared[j * n + i] = d2;
    }
  }
done:
  datamunge_free(x);
  return status;
}

/** @brief Searches for the conditional bandwidth of a single origin.
 *  @param distances Row of squared input distances.
 *  @param n Number of observations.
 *  @param i Origin index, excluded from affinities.
 *  @param target_entropy Base-2 logarithm of target perplexity.
 *  @param probabilities Destination row, also used for temporary unnormalized weights.
 *  @return Perplexity from the last search evaluation.
 */
static double calibrate_row(const double* distances, size_t n, size_t i, double target_entropy, double* probabilities) {
  double beta_min = -INFINITY, beta_max = INFINITY, beta = 1.0;
  double sum = 0.0, entropy = 0.0;
  probabilities[i] = 0.0;
  for (int step = 0; step < 50; ++step) {
    sum = 0.0;
    for (size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      probabilities[j] = exp(-beta * distances[j]);
      sum += probabilities[j];
    }
    entropy = 0.0;
    if (sum > 0.0 && isfinite(sum)) {
      for (size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double probability = probabilities[j] / sum;
        if (probability > 1e-12) entropy -= probability * log2(probability);
      }
    }
    const double diff = entropy - target_entropy;
    if (fabs(diff) < 1e-5) break;
    if (diff > 0.0) {
      beta_min = beta;
      beta = isinf(beta_max) ? beta * 2.0 : (beta + beta_max) / 2.0;
    } else {
      beta_max = beta;
      beta = isinf(beta_min) ? beta / 2.0 : (beta + beta_min) / 2.0;
    }
  }
  if (sum > 0.0 && isfinite(sum)) {
    for (size_t j = 0; j < n; ++j)
      if (j != i) probabilities[j] /= sum;
  } else {
    memset(probabilities, 0, n * sizeof(double));
  }
  return pow(2.0, entropy);
}

/** @brief Stores directed and symmetrized affinities in retained-row order.
 *  @param squared Symmetric squared input distances.
 *  @param perplexity Target perplexity.
 *  @param fit Destination with allocated matrices and a perplexity vector.
 */
static void calibrate(const double* squared, double perplexity, datamunge_stats_TSNEFit* fit) {
  const size_t n = fit->observations;
  const double target_entropy = log2(perplexity);
  double* conditional = fit->conditional_probabilities;
  double* joint = fit->joint_probabilities;
  for (size_t i = 0; i < n; ++i)
    fit->achieved_perplexity[i] = calibrate_row(squared + i * n, n, i, target_entropy, conditional + i * n);
  const double two_n = 2.0 * (double)n;
  for (size_t i = 0; i < n; ++i) {
    joint[i * n + i] = 0.0;
    for (size_t j = i + 1; j < n; ++j) {
      const double probability = (conditional[i * n + j] + conditional[j * n + i]) / two_n;
      joint[i * n + j] = joint[j * n + i] = probability;
    }
  }
}

/** @brief Computes squared Euclidean distance between embedded rows.
 *  @param a First contiguous coordinate row.
 *  @param b Second contiguous coordinate row.
 *  @param d Number of coordinates.
 *  @return Sum of squared coordinate differences.
 */
static double squared_distance(const double* a, const double* b, size_t d) {
  double sum = 0.0;
  for (size_t c = 0; c < d; ++c) {
    const double delta = a[c] - b[c];
    sum += delta * delta;
  }
  return sum;
}

/** @brief Calculates unexaggerated KL(P||Q) for the current coordinates.
 *  @param fit Current embedding and joint input affinities.
 *  @return Divergence from original affinities to the embedding affinities.
 */
static double current_loss(const datamunge_stats_TSNEFit* fit) {
  const size_t n = fit->observations, d = fit->n_components;
  const double* y = fit->embedding;
  double total = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j)
      total += 2.0 / (1.0 + squared_distance(y + i * d, y + j * d, d));

  double loss = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double p = fit->joint_probabilities[i * n + j];
      if (i == j || p <= 0.0) continue;
      const double d2 = squared_distance(y + i * d, y + j * d, d);
      loss += p * log(p / ((1.0 / (1.0 + d2)) / total));
    }
  return loss;
}

/** @brief Allocates the trace arrays and deduplicates snapshot requests.
 *  @param fit Receives the empty trace arrays.
 *  @param options Settings controlling sampling and iteration bounds.
 *  @param requested Output flag array indexed by step, or NULL if no snapshots requested.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. The caller releases requested and fit storage.
 */
static datamunge_status prepare_trace(datamunge_stats_TSNEFit* fit, const datamunge_stats_TSNEOptions* options,
    uint8_t** requested) {
  const size_t steps = options->max_iterations;
  fit->phase_change = options->early_exaggeration_iterations;
  const size_t interval = options->trace_every;
  if (interval) {
    const size_t slots = 1 + steps / interval + (steps % interval != 0);
    fit->trace_iterations = datamunge_alloc(slots * sizeof(size_t));
    fit->loss = datamunge_alloc(slots * sizeof(double));
    if (!fit->trace_iterations || !fit->loss) return no_memory();
  }
  if (options->snapshot_count) {
    *requested = datamunge_calloc(steps + 1, sizeof(uint8_t));
    if (!*requested) return no_memory();
    size_t count = 0;
    for (size_t i = 0; i < options->snapshot_count; ++i) {
      const size_t step = options->snapshot_iterations[i];
      if (step > steps || (*requested)[step]) continue;
      (*requested)[step] = 1;
      ++count;
    }
    if (count) {
      fit->snapshot_iterations = datamunge_alloc(count * sizeof(size_t));
      fit->snapshots = datamunge_alloc(count * sizeof(double*));
      if (!fit->snapshot_iterations || !fit->snapshots) return no_memory();
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Records loss and coordinates at an enabled step.
 *  @param fit Current coordinates and prepared trace storage.
 *  @param options Trace interval and final step.
 *  @param requested Snapshot flags or NULL.
 *  @param steps Count of completed updates.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY when a snapshot allocation fails.
 */
static datamunge_status record(datamunge_stats_TSNEFit* fit, const datamunge_stats_TSNEOptions* options,
    const uint8_t* requested, size_t steps) {
  if (options->trace_every && (steps % options->trace_every == 0 || steps == options->max_iterations)) {
    fit->trace_iterations[fit->trace_count] = steps;
    fit->loss[fit->trace_count++] = current_loss(fit);
  }
  if (requested && requested[steps]) {
    const size_t bytes = fit->observations * fit->n_components * sizeof(double);
    double* snapshot = datamunge_alloc(bytes);
    if (!snapshot) return no_memory();
    memcpy(snapshot, fit->embedding, bytes);
    fit->snapshot_iterations[fit->snapshot_count] = steps;
    fit->snapshots[fit->snapshot_count++] = snapshot;
  }
  return DATAMUNGE_OK;
}

/** @brief Computes a simultaneous gradient update with momentum and centers the result.
 *  @param fit Current coordinates and unexaggerated joint probabilities.
 *  @param options Momentum, learning rate and early exaggeration controls.
 *  @param iteration Zero-based current update index.
 *  @param weights Scratch n-by-n matrix for Student-t affinity numerators.
 *  @param velocity Mutable momentum buffer of n by d coordinates.
 *  @param gradient Scratch buffer of n by d coordinates.
 */
static void descend(datamunge_stats_TSNEFit* fit, const datamunge_stats_TSNEOptions* options, size_t iteration,
    double* restrict weights, double* restrict velocity, double* restrict gradient) {
  const size_t n = fit->observations, d = fit->n_components;
  double* restrict y = fit->embedding;
  double total = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double value = 1.0 / (1.0 + squared_distance(y + i * d, y + j * d, d));
      weights[i * n + j] = weights[j * n + i] = value;
      total += 2.0 * value;
    }

  memset(gradient, 0, n * d * sizeof(double));
  if (total > 0.0) {
    const double exaggeration = iteration < options->early_exaggeration_iterations ? options->early_exaggeration : 1.0;
    for (size_t i = 0; i < n; ++i) {
      const double* yi = y + i * d;
      double* gi = gradient + i * d;
      const double* joint = fit->joint_probabilities + i * n;
      const double* row_weights = weights + i * n;
      for (size_t j = 0; j < n; ++j) {
        if (i == j) continue;
        const double weight = row_weights[j];
        const double q = weight / total;
        const double p = exaggeration * joint[j];
        const double coeff = 4.0 * (p - q) * weight;
        const double* yj = y + j * d;
        for (size_t c = 0; c < d; ++c) gi[c] += coeff * (yi[c] - yj[c]);
      }
    }
  }

  const double momentum = iteration < options->momentum_switch_iteration ?
      options->initial_momentum : options->final_momentum;
  for (size_t i = 0; i < n * d; ++i) {
    velocity[i] = momentum * velocity[i] - options->learning_rate * gradient[i];
    y[i] += velocity[i];
  }
  for (size_t c = 0; c < d; ++c) {
    double mean = 0.0;
    for (size_t i = 0; i < n; ++i) mean += y[i * d + c];
    mean /= (double)n;
    for (size_t i = 0; i < n; ++i) y[i * d + c] -= mean;
  }
}

/** @brief Runs seeded optimization, including requested traces and snapshots.
 *  @param fit Calibrated affinities and allocated coordinate storage.
 *  @param options Fitting settings.
 *  @param weights Scratch matrix reused from the input distances.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY, or DATAMUNGE_OVERFLOW for nonfinite final coordinates.
 */
static datamunge_status optimize(datamunge_stats_TSNEFit* fit, const datamunge_stats_TSNEOptions* options,
    double* weights) {
  const size_t length = fit->observations * fit->n_components;
  datamunge_random_PolarNormal rng = {0};
  datamunge_random_MersenneTwister64_seed(&rng.engine, options->seed);
  for (size_t i = 0; i < length; ++i) fit->embedding[i] = datamunge_random_polar_normal(&rng) * 0.01 + 0.0;

  uint8_t* requested = NULL;
  double* velocity = NULL;
  double* gradient = NULL;
  datamunge_status status = prepare_trace(fit, options, &requested);
  if (status == DATAMUNGE_OK && options->max_iterations) {
    velocity = datamunge_calloc(length, sizeof(double));
    gradient = datamunge_alloc(length * sizeof(double));
    if (!velocity || !gradient) status = no_memory();
  }
  if (status == DATAMUNGE_OK) status = record(fit, options, requested, 0);
  for (size_t i = 0; status == DATAMUNGE_OK && i < options->max_iterations; ++i) {
    descend(fit, options, i, weights, velocity, gradient);
    status = record(fit, options, requested, i + 1);
  }
  datamunge_free(gradient);
  datamunge_free(velocity);
  datamunge_free(requested);
  if (status != DATAMUNGE_OK) return status;
  for (size_t i = 0; i < length; ++i)
    if (!isfinite(fit->embedding[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "TSNE: nonfinite embedding");
  return DATAMUNGE_OK;
}

/** @brief Retains complete rows and validates the achievable model size.
 *  @param valid Optional validity arrays with NULL for fully valid columns.
 *  @param features Number of selected columns.
 *  @param nrows Original row count.
 *  @param perplexity Target below the number of complete rows.
 *  @param fit Receives original indices and retained row count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status keep_complete(const uint8_t* const* valid, size_t features, size_t nrows, double perplexity,
    datamunge_stats_TSNEFit* fit) {
  if (nrows) {
    fit->kept_rows = datamunge_alloc(nrows * sizeof(size_t));
    if (!fit->kept_rows) return no_memory();
    for (size_t i = 0; i < nrows; ++i) {
      size_t j = 0;
      while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
      if (j == features) fit->kept_rows[fit->observations++] = i;
    }
  }
  if (fit->observations < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: fewer than 2 complete observations");
  if (perplexity >= (double)fit->observations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: perplexity must be less than the number of complete observations");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_tsne(const double* const* values, const uint8_t* const* valid, size_t features,
    size_t nrows, const datamunge_stats_TSNEOptions* options, datamunge_stats_TSNEFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: missing output");
  *out = (datamunge_stats_TSNEFit){0};
  DATAMUNGE_TRY(datamunge_stats_tsne_check(features, nrows, options));
  if (nrows)
    for (size_t j = 0; j < features; ++j)
      if (!values || !values[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TSNE: missing feature values");

  datamunge_stats_TSNEFit fit = {0};
  fit.n_components = options->n_components;
  datamunge_status status = keep_complete(valid, features, nrows, options->perplexity, &fit);
  if (status == DATAMUNGE_OK) {
    const size_t n = fit.observations;
    double* work = datamunge_alloc(n * n * sizeof(double));
    fit.achieved_perplexity = datamunge_alloc(n * sizeof(double));
    fit.conditional_probabilities = datamunge_alloc(n * n * sizeof(double));
    fit.joint_probabilities = datamunge_alloc(n * n * sizeof(double));
    fit.embedding = datamunge_alloc(n * fit.n_components * sizeof(double));
    if (!work || !fit.achieved_perplexity || !fit.conditional_probabilities || !fit.joint_probabilities || !fit.embedding) {
      status = no_memory();
    } else {
      status = input_distances(values, features, &fit, options->metric, work);
      if (status == DATAMUNGE_OK) {
        calibrate(work, options->perplexity, &fit);
        status = optimize(&fit, options, work);
      }
    }
    datamunge_free(work);
  }
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_TSNEFit_clear(&fit);
  return status;
}

datamunge_status datamunge_stats_tsne_plot_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t dimension_x, size_t dimension_y, const datamunge_text* labels, size_t label_count) {
  return datamunge_stats_detail_embedding_scatter(plot, embedding, dimension_x, dimension_y, labels, label_count, false,
      "t-SNE Embedding", "TSNE::plot_embedding");
}
