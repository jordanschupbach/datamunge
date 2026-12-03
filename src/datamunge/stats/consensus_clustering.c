/** @file consensus_clustering.c
 *  @brief Subsample selection and conditional co-assignment frequencies (see
 *         consensus_clustering.h). */
#include <datamunge/stats/consensus_clustering.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include "clustering_kmeans_detail.h"
#include "subsample_detail.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

datamunge_stats_ConsensusClusteringOptions datamunge_stats_ConsensusClusteringOptions_default(void) {
  datamunge_stats_ConsensusClusteringOptions o;
  o.clusters = 2;
  o.subsamples = 100;
  o.sample_fraction = .8;
  o.seed = 1;
  return o;
}

void datamunge_stats_ConsensusClusteringResult_free(datamunge_stats_ConsensusClusteringResult* result) {
  if (!result) return;
  datamunge_free(result->co_sampled);
  datamunge_free(result->co_assigned);
  datamunge_free(result->probability);
  memset(result, 0, sizeof *result);
}

/** @brief Ascending size_t order for qsort (distinct counts do not depend on the algorithm). */
static int compare_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/** @brief Calculates the supported subsample size and validates pairwise storage. */
static datamunge_status sample_size(const double* data, size_t n, size_t d,
                                    const datamunge_stats_ConsensusClusteringOptions* options, size_t* out) {
  int finite = 1;
  for (size_t t = 0; t < n * d; ++t)
    if (!isfinite(data[t])) {
      finite = 0;
      break;
    }
  if (n == 0 || d == 0 || options->clusters == 0 || options->subsamples == 0 ||
      !(options->sample_fraction > 0 && options->sample_fraction <= 1) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus clustering: invalid observations or controls");
  {
    /* std::vector<std::uint64_t>/<double>::max_size(): PTRDIFF_MAX / 8. */
    const size_t cap = (size_t)PTRDIFF_MAX / sizeof(uint64_t);
    if (n > cap / n)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR,
                             "consensus clustering: dense pairwise matrices exceed storage capacity");
  }
  {
    const size_t retained = options->sample_fraction == 1 ? n : (size_t)((double)n * options->sample_fraction);
    if (retained < options->clusters)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "consensus clustering: fewer sampled rows than requested clusters");
    *out = retained;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_consensus_clustering(const double* observations, size_t rows, size_t cols,
                                                      datamunge_stats_ConsensusPartitioner partition, void* user,
                                                      const datamunge_stats_ConsensusClusteringOptions* options,
                                                      datamunge_stats_ConsensusClusteringResult* out) {
  datamunge_stats_ConsensusClusteringResult fit;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  double* subset = NULL;
  size_t *sampled = NULL, *labels = NULL, *groups = NULL;
  size_t n = rows, size = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(&fit, 0, sizeof fit);
  memset(out, 0, sizeof *out);
  if (!partition)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus clustering: partitioner must be callable");
  DATAMUNGE_TRY(sample_size(observations, rows, cols, options, &size));
  fit.n = n;
  fit.sample_size = size;
  fit.co_sampled = (uint64_t*)datamunge_calloc(n * n, sizeof(uint64_t));
  fit.co_assigned = (uint64_t*)datamunge_calloc(n * n, sizeof(uint64_t));
  fit.probability = (double*)datamunge_calloc(n * n, sizeof(double));
  subset = (double*)datamunge_alloc(size * cols * sizeof(double));
  sampled = (size_t*)datamunge_alloc(n * sizeof(size_t));
  labels = (size_t*)datamunge_alloc(size * sizeof(size_t));
  groups = (size_t*)datamunge_alloc(size * sizeof(size_t));
  if (!fit.co_sampled || !fit.co_assigned || !fit.probability || !subset || !sampled || !labels || !groups) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "consensus clustering: out of memory");
    goto done;
  }
  datamunge_random_MersenneTwister64_seed(&engine, options->seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t run = 0; run < options->subsamples; ++run) {
    size_t count = 0, distinct = 0;
    st = datamunge_stats_subsample_draw_rows(sampled, n, size, &source);
    if (st != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < size; ++i)
      for (size_t j = 0; j < cols; ++j) subset[i * cols + j] = observations[sampled[i] * cols + j];
    st = partition(user, subset, size, cols, options->clusters, labels, &count);
    if (st != DATAMUNGE_OK) goto done;
    if (count != size) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus clustering: partition size must match the subsample");
      goto done;
    }
    memcpy(groups, labels, size * sizeof(size_t));
    qsort(groups, size, sizeof(size_t), compare_size);
    for (size_t i = 0; i < size; ++i)
      if (i == 0 || groups[i] != groups[i - 1]) ++distinct;
    if (distinct != options->clusters) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                           "consensus clustering: partition has the wrong number of nonempty clusters");
      goto done;
    }
    for (size_t i = 0; i < size; ++i)
      for (size_t j = i; j < size; ++j) {
        ++fit.co_sampled[sampled[i] * n + sampled[j]];
        fit.co_assigned[sampled[i] * n + sampled[j]] += labels[i] == labels[j];
      }
  }

  for (size_t i = 0; i < n; ++i)
    for (size_t j = i; j < n; ++j) {
      const uint64_t available = fit.co_sampled[i * n + j];
      fit.co_sampled[j * n + i] = available;
      fit.co_assigned[j * n + i] = fit.co_assigned[i * n + j];
      fit.probability[i * n + j] = fit.probability[j * n + i] =
          available > 0 ? (double)((long double)fit.co_assigned[i * n + j] / available) : (double)NAN;
    }
done:
  datamunge_free(subset);
  datamunge_free(sampled);
  datamunge_free(labels);
  datamunge_free(groups);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_ConsensusClusteringResult_free(&fit);
    return st;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

/** @brief K-means partitioner state: the controls to run on each subsample. */
typedef struct KMeansPartition {
  datamunge_stats_KMeansOptions controls; /**< K-means settings. */
} KMeansPartition;

/** @brief Scales a subsample to its first row and runs matrix k-means. */
static datamunge_status kmeans_partition(void* user, const double* observations, size_t rows, size_t cols,
                                         size_t clusters, size_t* labels, size_t* count) {
  const KMeansPartition* p = (const KMeansPartition*)user;
  const size_t cells = rows * cols;
  long double* values = (long double*)datamunge_alloc((cells ? cells : 1) * sizeof(long double));
  long double scale = 0;
  size_t* result = NULL;
  size_t produced = 0;
  datamunge_status st;
  if (!values) return datamunge_error(DATAMUNGE_NO_MEMORY, "consensus clustering: out of memory");
  datamunge_stats_detail_scale_clustering_data(observations, rows, cols, values, &scale);
  st = datamunge_stats_detail_matrix_kmeans(values, rows, cols, scale, clusters, p->controls, &result, &produced);
  datamunge_free(values);
  if (st == DATAMUNGE_OK) {
    const size_t copy = produced < rows ? produced : rows;
    if (copy) memcpy(labels, result, copy * sizeof(size_t));
    *count = produced;
  }
  datamunge_free(result);
  return st;
}

datamunge_status datamunge_stats_consensus_clustering_kmeans(const double* observations, size_t rows, size_t cols,
                                                             const datamunge_stats_ConsensusClusteringOptions* options,
                                                             const datamunge_stats_KMeansOptions* clustering,
                                                             datamunge_stats_ConsensusClusteringResult* out) {
  KMeansPartition p;
  if (clustering->n_init == 0 || clustering->max_iterations == 0 || !(clustering->tolerance > 0) ||
      !isfinite(clustering->tolerance)) {
    memset(out, 0, sizeof *out);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "consensus clustering: invalid k-means controls");
  }
  p.controls = *clustering;
  return datamunge_stats_consensus_clustering(observations, rows, cols, kmeans_partition, &p, options, out);
}
