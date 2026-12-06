/** @file umap.c
 *  @brief Smooth k-NN calibration, fuzzy union and seeded UMAP optimization.
 */
#include <datamunge/stats/umap.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/int128.h"
#include "../random/random_impl.h"
#include "detail/embedding_scatter.h"

#include <math.h>

/** @brief Membership threshold for graph edges processed each epoch. */
static const double edge_floor = 1e-4;

/** @brief Reports a failed fitting allocation.
 *  @return DATAMUNGE_NO_MEMORY with a fitting diagnostic.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "UMAP: out of memory");
}

void datamunge_stats_UMAPFit_clear(datamunge_stats_UMAPFit* fit) {
  if (!fit) return;
  datamunge_free(fit->embedding);
  datamunge_free(fit->fuzzy_memberships);
  datamunge_free(fit->directed_memberships);
  datamunge_free(fit->sigmas);
  datamunge_free(fit->rhos);
  datamunge_free(fit->kept_rows);
  *fit = (datamunge_stats_UMAPFit){0};
}

datamunge_status datamunge_stats_umap_check(size_t features, size_t nrows, const datamunge_stats_UMAPOptions* options) {
  if (!options) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: missing options");
  if (options->n_components > 64 || nrows > 2000 || features > 1000 || options->max_iterations > 100000)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "embedding: resource limit");
  if (!isfinite(options->learning_rate) || options->learning_rate <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: learning rate");
  if (!isfinite(options->min_dist) || !isfinite(options->negative_sample_rate) ||
      options->negative_sample_rate < 0 || options->negative_sample_rate > 1000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: finite options");
  if (!features)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: feature_columns must not be empty");
  if (!options->n_components)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: n_components must be at least 1");
  if (options->n_neighbors < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: n_neighbors must be at least 2");
  if (options->min_dist <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: min_dist must be positive");
  if (!options->max_iterations)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: max_iterations must be at least 1");
  return DATAMUNGE_OK;
}

/** @brief Collects complete rows in their original order.
 *  @param valid Optional per-column validity arrays with NULL entries for complete columns.
 *  @param features Number of selected variables.
 *  @param nrows Number of input rows.
 *  @param neighbors Number of other observations required for each row.
 *  @param fit Receives retained indices and their count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status keep_complete(const uint8_t* const* valid, size_t features, size_t nrows, size_t neighbors,
    datamunge_stats_UMAPFit* fit) {
  if (nrows) {
    fit->kept_rows = datamunge_alloc(nrows * sizeof(size_t));
    if (!fit->kept_rows) return no_memory();
    for (size_t i = 0; i < nrows; ++i) {
      size_t j = 0;
      while (j < features && (!valid || !valid[j] || valid[j][i])) ++j;
      if (j == features) fit->kept_rows[fit->observations++] = i;
    }
  }
  if (fit->observations <= neighbors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: not enough complete observations for the requested n_neighbors");
  return DATAMUNGE_OK;
}

/** @brief Computes squared Euclidean distance between contiguous rows.
 *  @param a First row.
 *  @param b Second row.
 *  @param dimensions Number of columns.
 *  @return Sum of squared coordinate differences.
 */
static double squared_distance(const double* a, const double* b, size_t dimensions) {
  double result = 0.0;
  for (size_t k = 0; k < dimensions; ++k) {
    const double diff = a[k] - b[k];
    result += diff * diff;
  }
  return result;
}

/** @brief Materializes finite complete rows and computes pairwise input distances.
 *  @param values Borrowed numerical feature arrays.
 *  @param features Number of selected features.
 *  @param fit Original indices of the retained rows.
 *  @param metric Euclidean or Manhattan distance.
 *  @param distances Receives the symmetric n-by-n distances. Its diagonal is unused.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status input_distances(const double* const* values, size_t features, const datamunge_stats_UMAPFit* fit,
    datamunge_stats_DistanceMetric metric, double* distances) {
  const size_t n = fit->observations;
  double* x = datamunge_alloc(n * features * sizeof(double));
  if (!x) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < features; ++j) {
      const double value = values[j][fit->kept_rows[i]];
      if (!isfinite(value)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding: nonfinite feature");
        goto done;
      }
      x[i * features + j] = value;
    }
  for (size_t i = 0; i < n; ++i) {
    const double* a = x + i * features;
    for (size_t j = i + 1; j < n; ++j) {
      const double* b = x + j * features;
      double distance = 0.0;
      if (metric == DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN) {
        distance = sqrt(squared_distance(a, b, features));
      } else {
        for (size_t k = 0; k < features; ++k) distance += fabs(a[k] - b[k]);
      }
      if (!isfinite(distance)) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "UMAP: distance overflow");
        goto done;
      }
      distances[i * n + j] = distances[j * n + i] = distance;
    }
  }
done:
  datamunge_free(x);
  return status;
}

/** @brief Candidate in a row's distance-ordered neighborhood. */
typedef struct Neighbor {
  double distance; /**< Distance to the candidate. */
  size_t row; /**< Candidate's fitted row index. */
} Neighbor;

/** @brief Compares candidates by distance, then retained-row index.
 *  @param a First candidate.
 *  @param b Second candidate.
 *  @return Whether a ranks before b.
 */
static bool earlier(Neighbor a, Neighbor b) {
  return a.distance < b.distance || (a.distance == b.distance && a.row < b.row);
}

/** @brief Places a candidate into a max heap at the appropriate depth.
 *  @param heap Heap with initialized descendants below root.
 *  @param length Number of active heap entries.
 *  @param root Index of the entry to replace.
 *  @param candidate Replacement entry.
 */
static void sift(Neighbor* heap, size_t length, size_t root, Neighbor candidate) {
  for (size_t left = 2 * root + 1; left < length; left = 2 * root + 1) {
    size_t child = left;
    if (left + 1 < length && earlier(heap[left], heap[left + 1])) ++child;
    if (!earlier(candidate, heap[child])) break;
    heap[root] = heap[child];
    root = child;
  }
  heap[root] = candidate;
}

/** @brief Finds the k nearest other rows, ordered by distance and then row index.
 *  @param distances Distances from the current row.
 *  @param n Number of observations.
 *  @param self Row excluded from search.
 *  @param k Number of neighbors, less than n.
 *  @param neighbors Mutable heap of k entries, returned sorted.
 */
static void nearest(const double* distances, size_t n, size_t self, size_t k, Neighbor* neighbors) {
  size_t row = 0;
  for (size_t i = 0; i < k; ++i, ++row) {
    if (row == self) ++row;
    neighbors[i] = (Neighbor){distances[row], row};
  }
  for (size_t i = k / 2; i > 0; --i) sift(neighbors, k, i - 1, neighbors[i - 1]);
  for (; row < n; ++row) {
    if (row == self) continue;
    const Neighbor candidate = {distances[row], row};
    if (earlier(candidate, neighbors[0])) sift(neighbors, k, 0, candidate);
  }
  for (size_t i = k - 1; i > 0; --i) {
    const Neighbor last = neighbors[i];
    neighbors[i] = neighbors[0];
    sift(neighbors, i, 0, last);
  }
}

/** @brief Searches for a bandwidth whose membership sum approaches the target.
 *  @param neighbors Sorted nearest-neighbor distances.
 *  @param k Number of neighbors.
 *  @param rho Distance of the first neighbor.
 *  @param target Desired sum of memberships, log2(k).
 *  @return Last attempted bandwidth, floored at 1e-6.
 */
static double bandwidth(const Neighbor* neighbors, size_t k, double rho, double target) {
  double lo = 0.0, hi = INFINITY, sigma = 1.0;
  for (int iteration = 0; iteration < 64; ++iteration) {
    double sum = 0.0;
    for (size_t j = 0; j < k; ++j) sum += exp(-(neighbors[j].distance - rho) / sigma);
    if (fabs(sum - target) < 1e-5) break;
    if (sum > target) {
      hi = sigma;
      sigma = 0.5 * (lo + hi);
    } else {
      lo = sigma;
      sigma = isinf(hi) ? 2.0 * sigma : 0.5 * (lo + hi);
    }
  }
  return sigma < 1e-6 ? 1e-6 : sigma;
}

/** @brief Fills directed smooth k-NN weights and their symmetric fuzzy union.
 *  @param distances Symmetric input distances, with unused diagonal.
 *  @param k Number of selected neighbors per row.
 *  @param neighbors Scratch array of k candidates, reused each row.
 *  @param fit Allocated rho and sigma arrays, zeroed directed matrix, and output joint matrix.
 *  @return Number of distinct joint edges above edge_floor.
 */
static size_t calibrate(const double* distances, size_t k, Neighbor* neighbors, datamunge_stats_UMAPFit* fit) {
  const size_t n = fit->observations;
  const double target = log2((double)k);
  double* directed = fit->directed_memberships;
  double* joint = fit->fuzzy_memberships;
  for (size_t i = 0; i < n; ++i) {
    nearest(distances + i * n, n, i, k, neighbors);
    const double rho = neighbors[0].distance;
    const double sigma = bandwidth(neighbors, k, rho, target);
    fit->rhos[i] = rho;
    fit->sigmas[i] = sigma;
    for (size_t j = 0; j < k; ++j)
      directed[i * n + neighbors[j].row] = exp(-(neighbors[j].distance - rho) / sigma);
  }
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    joint[i * n + i] = 0.0;
    for (size_t j = i + 1; j < n; ++j) {
      const double a = directed[i * n + j], b = directed[j * n + i];
      const double weight = a + b - a * b;
      joint[i * n + j] = joint[j * n + i] = weight;
      if (weight > edge_floor) ++count;
    }
  }
  return count;
}

/** @brief One retained attractive edge, processed at every epoch. */
typedef struct Edge {
  size_t i; /**< First fitted row. */
  size_t j; /**< Second fitted row, after i. */
  double weight; /**< Symmetric membership strength. */
} Edge;

/** @brief Limits a coordinate step while preserving NaNs for final validation.
 *  @param move Unclamped step.
 *  @return Step clamped to [-4, 4], or the original NaN.
 */
static double clip(double move) {
  if (move < -4.0) return -4.0;
  return move > 4.0 ? 4.0 : move;
}

/** @brief Computes an embedding distance with a positive floor.
 *  @param a First coordinate row.
 *  @param b Second coordinate row.
 *  @param dimensions Embedding width.
 *  @return Squared distance floored at 1e-12.
 */
static double floored_distance(const double* a, const double* b, size_t dimensions) {
  const double distance = squared_distance(a, b, dimensions);
  return distance < 1e-12 ? 1e-12 : distance;
}

/** @brief Draws an unbiased fitted-row index from the local MT19937-64 engine.
 *  @param rng Mutable generator state.
 *  @param n Positive bound of the half-open output interval.
 *  @param reject_below Precomputed unsigned remainder of -n divided by n.
 *  @return The high half of an accepted word times n, in [0, n).
 */
static size_t negative_index(datamunge_random_MersenneTwister64* rng, uint64_t n, uint64_t reject_below) {
  // The uniform_u64 multiply-and-reject algorithm with an inline engine and fixed bound.
  uint64_t low;
  uint64_t high;
  do {
    const uint64_t word = datamunge_random_mt64_next_inline(rng->state, &rng->index);
    high = datamunge_mul64(word, n, &low);
  } while (low < reject_below);
  return (size_t)high;
}

/** @brief Runs ordered attraction and negative-sampled repulsion.
 *  @param fit Receives final embedding coordinates.
 *  @param options Model settings and seed.
 *  @param edges The attractive edges in increasing pair order.
 *  @param edge_count Number of attractive edges.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW for nonfinite coordinates.
 */
static datamunge_status optimize(datamunge_stats_UMAPFit* fit, const datamunge_stats_UMAPOptions* options,
    const Edge* edges, size_t edge_count) {
  const size_t n = fit->observations, d = fit->n_components;
  const size_t negatives = (size_t)llround(options->negative_sample_rate);
  const uint64_t reject_below = (UINT64_C(0) - (uint64_t)n) % (uint64_t)n;
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, options->seed);
  double* coordinates = fit->embedding;
  for (size_t i = 0; i < n * d; ++i) {
    const uint64_t word = datamunge_random_mt64_next_inline(rng.state, &rng.index);
    coordinates[i] = datamunge_random_uniform_full_word(word) * 20.0 - 10.0;
  }

  for (size_t epoch = 0; epoch < options->max_iterations; ++epoch) {
    const double alpha = options->learning_rate * (1.0 - (double)epoch / (double)options->max_iterations);
    for (size_t e = 0; e < edge_count; ++e) {
      const size_t i = edges[e].i;
      double* a = coordinates + i * d;
      double* b = coordinates + edges[e].j * d;
      const double d2 = floored_distance(a, b, d);
      const double attract = (-2.0 * d2) / (d2 + 1.0);
      for (size_t c = 0; c < d; ++c) {
        const double diff = a[c] - b[c];
        const double move = clip(edges[e].weight * alpha * attract * diff / d2);
        a[c] += move;
        b[c] -= move;
      }
      for (size_t s = 0; s < negatives; ++s) {
        size_t m = negative_index(&rng, n, reject_below);
        if (m == i) m = m + 1 == n ? 0 : m + 1;
        const double* other = coordinates + m * d;
        const double dist = floored_distance(a, other, d);
        const double repel = 2.0 / ((0.001 + dist) * (1.0 + dist));
        for (size_t c = 0; c < d; ++c) {
          const double diff = a[c] - other[c];
          a[c] += clip(alpha * repel * diff);
        }
      }
    }
  }
  for (size_t i = 0; i < n * d; ++i)
    if (!isfinite(coordinates[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "UMAP: nonfinite embedding");
  return DATAMUNGE_OK;
}

/** @brief Packs active fuzzy edges in pair order and runs the optimizer.
 *  @param fit Calibrated memberships and allocated embedding.
 *  @param options Model settings and seed.
 *  @param count Number of edges above edge_floor.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or an optimization error.
 */
static datamunge_status embed(datamunge_stats_UMAPFit* fit, const datamunge_stats_UMAPOptions* options, size_t count) {
  Edge* edges = count ? datamunge_alloc(count * sizeof(Edge)) : NULL;
  if (count && !edges) return no_memory();
  const size_t n = fit->observations;
  size_t next = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double weight = fit->fuzzy_memberships[i * n + j];
      if (weight > edge_floor) edges[next++] = (Edge){i, j, weight};
    }
  const datamunge_status status = optimize(fit, options, edges, count);
  datamunge_free(edges);
  return status;
}

datamunge_status datamunge_stats_fit_umap(const double* const* values, const uint8_t* const* valid, size_t features,
    size_t nrows, const datamunge_stats_UMAPOptions* options, datamunge_stats_UMAPFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: missing output");
  *out = (datamunge_stats_UMAPFit){0};
  DATAMUNGE_TRY(datamunge_stats_umap_check(features, nrows, options));
  if (nrows)
    for (size_t j = 0; j < features; ++j)
      if (!values || !values[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UMAP: missing feature values");

  datamunge_stats_UMAPFit fit = {0};
  fit.n_components = options->n_components;
  const size_t k = options->n_neighbors;
  datamunge_status status = keep_complete(valid, features, nrows, k, &fit);
  if (status == DATAMUNGE_OK) {
    const size_t n = fit.observations;
    double* distances = datamunge_alloc(n * n * sizeof(double));
    Neighbor* neighbors = datamunge_alloc(k * sizeof(Neighbor));
    fit.rhos = datamunge_alloc(n * sizeof(double));
    fit.sigmas = datamunge_alloc(n * sizeof(double));
    fit.directed_memberships = datamunge_calloc(n * n, sizeof(double));
    fit.fuzzy_memberships = datamunge_alloc(n * n * sizeof(double));
    fit.embedding = datamunge_alloc(n * fit.n_components * sizeof(double));
    size_t count = 0;
    if (!distances || !neighbors || !fit.rhos || !fit.sigmas || !fit.directed_memberships ||
        !fit.fuzzy_memberships || !fit.embedding) {
      status = no_memory();
    } else {
      status = input_distances(values, features, &fit, options->metric, distances);
      if (status == DATAMUNGE_OK) count = calibrate(distances, k, neighbors, &fit);
    }
    datamunge_free(neighbors);
    datamunge_free(distances);
    if (status == DATAMUNGE_OK) status = embed(&fit, options, count);
  }
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_UMAPFit_clear(&fit);
  return status;
}

datamunge_status datamunge_stats_umap_plot_embedding(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 embedding,
    size_t dimension_x, size_t dimension_y, const datamunge_text* labels, size_t label_count) {
  return datamunge_stats_detail_embedding_scatter(plot, embedding, dimension_x, dimension_y, labels, label_count, false,
      "UMAP", "UMAP::plot_embedding");
}
