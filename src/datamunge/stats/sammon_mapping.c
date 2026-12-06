/** @file sammon_mapping.c
 *  @brief Weighted distance stress and simultaneous pseudo-Newton updates.
 */
#include <datamunge/stats/sammon_mapping.h>

#include <datamunge/base/alloc.h>

#include "../random/polar_normal.h"
#include "detail/embedding_scatter.h"

#include <math.h>

/** @brief Lower bound on input and embedded distances used as divisors. */
static const double distance_floor = 1e-10;

/** @brief Magnitude below which a coordinate's curvature is too small for an update. */
static const double hessian_floor = 1e-12;

/** @brief Reports an allocation failure for fit buffers.
 *  @return DATAMUNGE_NO_MEMORY with a fitting diagnostic.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "SammonMapping: out of memory");
}

/** @brief Checks that a double matrix fits in addressable storage.
 *  @param rows Matrix height.
 *  @param columns Matrix width.
 *  @return Whether the byte count exceeds PTRDIFF_MAX.
 */
static bool oversized(size_t rows, size_t columns) {
  return rows && columns > ((size_t)PTRDIFF_MAX / sizeof(double)) / rows;
}

/** @brief Computes a floored distance for use in stress denominators.
 *  @param a First contiguous row.
 *  @param b Second contiguous row.
 *  @param dimensions Row length.
 *  @param metric Euclidean or Manhattan distance.
 *  @return Distance floored at 1e-10. NaNs propagate.
 */
static double row_distance(const double* a, const double* b, size_t dimensions,
    datamunge_stats_DistanceMetric metric) {
  double sum = 0.0;
  if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
    for (size_t k = 0; k < dimensions; ++k) {
      const double delta = a[k] - b[k];
      sum += delta * delta;
    }
    sum = sqrt(sum);
  } else {
    for (size_t k = 0; k < dimensions; ++k) sum += fabs(a[k] - b[k]);
  }
  return sum < distance_floor ? distance_floor : sum;
}

/** @brief Accumulates weighted stress across distinct pairs in row order.
 *  @param distances Symmetric n by n matrix of floored input distances, with unused diagonal.
 *  @param embedding Current n by d coordinates.
 *  @param n Number of complete observations.
 *  @param d Number of embedding coordinates per row.
 *  @param total Sum over distinct input pairs.
 *  @return Weighted squared distance error normalized by total.
 */
static double sammon_stress(const double* distances, const double* embedding, size_t n, size_t d, double total) {
  double stress = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      const double target = distances[i * n + j];
      const double actual = row_distance(embedding + i * d, embedding + j * d, d,
          DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN);
      const double diff = target - actual;
      stress += (diff * diff) / target;
    }
  }
  return stress / total;
}

/** @brief Computes one sweep from a fixed embedding, sharing row distances across coordinates.
 *  @param distances Symmetric n by n matrix of floored input distances, with unused diagonal.
 *  @param current Source embedding with n rows and d coordinates per row.
 *  @param n Number of complete observations.
 *  @param d Number of embedding coordinates per row.
 *  @param total Sum over distinct input pairs.
 *  @param learning_rate Multiplier of each pseudo-Newton step.
 *  @param row_distances Scratch space for n distances, reused for each row.
 *  @param next Receives all n by d updated coordinates and must be disjoint from current.
 */
static void sweep(const double* distances, const double* current, size_t n, size_t d, double total,
    double learning_rate, double* row_distances, double* next) {
  for (size_t i = 0; i < n; ++i) {
    const double* row = current + i * d;
    const double* targets = distances + i * n;
    for (size_t j = 0; j < n; ++j)
      if (j != i) row_distances[j] = row_distance(row, current + j * d, d, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN);
    for (size_t k = 0; k < d; ++k) {
      double grad = 0.0;
      double hess = 0.0;
      for (size_t j = 0; j < n; ++j) {
        if (j == i) continue;
        const double actual = row_distances[j];
        const double target = targets[j];
        const double diff = target - actual;
        const double delta = row[k] - current[j * d + k];
        grad += (diff / (target * actual)) * delta;
        hess += (1.0 / (target * actual)) * (diff - ((delta * delta) / actual) * (1.0 + diff / actual));
      }
      grad *= -2.0 / total;
      hess *= -2.0 / total;
      const double curvature = fabs(hess);
      next[i * d + k] = curvature < hessian_floor ? row[k] : row[k] - learning_rate * grad / curvature;
    }
  }
}

void datamunge_stats_SammonMappingFit_clear(datamunge_stats_SammonMappingFit* fit) {
  if (!fit) return;
  datamunge_free(fit->kept_rows);
  datamunge_free(fit->embedding);
  *fit = (datamunge_stats_SammonMappingFit){0};
}

datamunge_status datamunge_stats_sammon_mapping_check(size_t features, const datamunge_stats_SammonMappingOptions* options) {
  if (!features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: feature_columns must not be empty");
  if (!options)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: missing options");
  if (!options->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: n_components must be at least 1");
  if (options->learning_rate <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: learning_rate must be positive");
  return DATAMUNGE_OK;
}

/** @brief Validates pointers and addressable sizes before traversing feature buffers.
 *  @param values Borrowed feature arrays.
 *  @param features Number of arrays.
 *  @param nrows Length of each array.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_INVALID_ARGUMENT.
 */
static datamunge_status check_features(const double* const* values, size_t features, size_t nrows) {
  if (features > (size_t)PTRDIFF_MAX / sizeof(*values) ||
      nrows > (size_t)PTRDIFF_MAX / sizeof(size_t) || oversized(nrows, 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SammonMapping: features exceed storage capacity");
  if (nrows) {
    for (size_t j = 0; j < features; ++j)
      if (!values || !values[j])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: missing feature values");
  }
  return DATAMUNGE_OK;
}

/** @brief Collects complete row indices in input order.
 *  @param valid Per-column validity bytes or NULL for all valid. NULL entries indicate complete columns.
 *  @param features Number of columns.
 *  @param nrows Original observation count.
 *  @param kept Storage for up to nrows original row indices.
 *  @return Number of complete observations retained.
 */
static size_t complete_rows(const uint8_t* const* valid, size_t features, size_t nrows, size_t* kept) {
  size_t count = 0;
  for (size_t i = 0; i < nrows; ++i) {
    size_t j = 0;
    while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
    if (j == features) kept[count++] = i;
  }
  return count;
}

/** @brief Builds the symmetric input distances.
 *  @param x Row-major n by features matrix containing complete observations.
 *  @param n Number of complete observations.
 *  @param features Number of features per row.
 *  @param metric Euclidean or Manhattan distance.
 *  @param distances Receives the off-diagonal entries of an n by n matrix.
 *  @return Sum of distances over distinct pairs.
 */
static double input_distances(const double* x, size_t n, size_t features, datamunge_stats_DistanceMetric metric,
    double* distances) {
  double total = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double distance = row_distance(x + i * features, x + j * features, features, metric);
      distances[i * n + j] = distances[j * n + i] = distance;
      total += distance;
    }
  return total;
}

/** @brief Seeds row-major jitter and runs simultaneous sweeps with two coordinate buffers.
 *  @param fit Receives the coordinates, stress and iteration count. Embedding storage is owned by the fit.
 *  @param options Seed and sweep controls.
 *  @param distances Symmetric matrix of input distances with unused diagonal.
 *  @param total Sum of input distances over distinct pairs.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status optimize(datamunge_stats_SammonMappingFit* fit, const datamunge_stats_SammonMappingOptions* options,
    const double* distances, double total) {
  const size_t n = fit->observations, d = fit->n_components;
  datamunge_random_PolarNormal rng = {0};
  datamunge_random_MersenneTwister64_seed(&rng.engine, options->seed);
  for (size_t i = 0; i < n * d; ++i) fit->embedding[i] = datamunge_random_polar_normal(&rng) * 0.01 + 0.0;
  fit->stress = sammon_stress(distances, fit->embedding, n, d, total);
  if (!options->max_iterations) return DATAMUNGE_OK;

  double* next = datamunge_alloc(n * d * sizeof(double));
  double* row_distances = datamunge_alloc(n * sizeof(double));
  if (!next || !row_distances) {
    datamunge_free(row_distances);
    datamunge_free(next);
    return no_memory();
  }
  while (fit->iterations_run < options->max_iterations) {
    sweep(distances, fit->embedding, n, d, total, options->learning_rate, row_distances, next);
    double* previous = fit->embedding;
    fit->embedding = next;
    next = previous;
    ++fit->iterations_run;

    const double stress = sammon_stress(distances, fit->embedding, n, d, total);
    const bool decreasing = stress < fit->stress;
    const double improvement = fit->stress > 0.0 ? (fit->stress - stress) / fit->stress : 0.0;
    fit->stress = stress;
    if (decreasing && improvement < options->tolerance) break;
  }
  datamunge_free(row_distances);
  datamunge_free(next);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_sammon_mapping(const double* const* values, const uint8_t* const* valid,
    size_t features, size_t nrows, const datamunge_stats_SammonMappingOptions* options, datamunge_stats_SammonMappingFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SammonMapping: missing output");
  *out = (datamunge_stats_SammonMappingFit){0};
  DATAMUNGE_TRY(datamunge_stats_sammon_mapping_check(features, options));
  DATAMUNGE_TRY(check_features(values, features, nrows));

  datamunge_stats_SammonMappingFit fit = {0};
  fit.kept_rows = nrows ? datamunge_alloc(nrows * sizeof(size_t)) : NULL;
  if (nrows && !fit.kept_rows) return no_memory();
  fit.observations = complete_rows(valid, features, nrows, fit.kept_rows);
  fit.n_components = options->n_components;
  const size_t n = fit.observations, d = fit.n_components;
  datamunge_status status = DATAMUNGE_OK;
  if (d >= n)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "SammonMapping: n_components must be less than the number of complete observations");
  else if (oversized(n, n) || oversized(n, features) || oversized(n, d))
    status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "SammonMapping: workspace exceeds storage capacity");

  if (status == DATAMUNGE_OK) {
    double* x = datamunge_alloc(n * features * sizeof(double));
    double* distances = datamunge_alloc(n * n * sizeof(double));
    fit.embedding = datamunge_alloc(n * d * sizeof(double));
    if (!x || !distances || !fit.embedding) {
      status = no_memory();
    } else {
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < features; ++j) x[i * features + j] = values[j][fit.kept_rows[i]];
      const double total = input_distances(x, n, features, options->metric, distances);
      status = optimize(&fit, options, distances, total);
    }
    datamunge_free(distances);
    datamunge_free(x);
  }
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_SammonMappingFit_clear(&fit);
  return status;
}

datamunge_status datamunge_stats_sammon_mapping_plot_embedding(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 embedding, size_t dimension_x, size_t dimension_y, const datamunge_text* labels,
    size_t label_count) {
  return datamunge_stats_detail_embedding_scatter(plot, embedding, dimension_x, dimension_y, labels, label_count, true,
      "Sammon Mapping", "SammonMapping::plot_embedding");
}
