/** @file consensus_clustering_test.c
 *  @brief C tests for datamunge/stats/consensus_clustering.h. */
#include "../check.h"

#include <datamunge/stats/consensus_clustering.h>

#include <math.h>
#include <stdint.h>

/** @brief Labels rows by the sign of their first feature (two clusters). */
static datamunge_status split_sign(void* user, const double* x, size_t rows, size_t cols, size_t clusters,
                                   size_t* labels, size_t* count) {
  (void)user;
  (void)clusters;
  for (size_t i = 0; i < rows; ++i) labels[i] = x[i * cols] < 2.5 ? 3 : 8;
  *count = rows;
  return DATAMUNGE_OK;
}

/** @brief Reports one label too many. */
static datamunge_status too_long(void* user, const double* x, size_t rows, size_t cols, size_t clusters,
                                 size_t* labels, size_t* count) {
  (void)user;
  (void)x;
  (void)cols;
  (void)clusters;
  for (size_t i = 0; i < rows; ++i) labels[i] = i % 2;
  *count = rows + 1;
  return DATAMUNGE_OK;
}

/** @brief Puts every row in one cluster. */
static datamunge_status single(void* user, const double* x, size_t rows, size_t cols, size_t clusters, size_t* labels,
                               size_t* count) {
  (void)user;
  (void)x;
  (void)cols;
  (void)clusters;
  for (size_t i = 0; i < rows; ++i) labels[i] = 0;
  *count = rows;
  return DATAMUNGE_OK;
}

/** @brief Fails with a status of its own. */
static datamunge_status failing(void* user, const double* x, size_t rows, size_t cols, size_t clusters,
                                size_t* labels, size_t* count) {
  (void)user;
  (void)x;
  (void)rows;
  (void)cols;
  (void)clusters;
  (void)labels;
  (void)count;
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "custom failure");
}

int main(void) {
  const double x[] = {0, .1, 5, 5.1};
  datamunge_stats_ConsensusClusteringOptions o = datamunge_stats_ConsensusClusteringOptions_default();
  datamunge_stats_ConsensusClusteringResult r;
  datamunge_stats_KMeansOptions k = datamunge_stats_kmeans_defaults();
  CHECK(o.clusters == 2 && o.subsamples == 100 && o.sample_fraction == .8 && o.seed == 1);

  /* Full samples with a fixed split: every pair is co-sampled each draw. */
  o.subsamples = 3;
  o.sample_fraction = 1;
  CHECK_OK(datamunge_stats_consensus_clustering(x, 4, 1, split_sign, NULL, &o, &r));
  CHECK(r.n == 4 && r.sample_size == 4);
  CHECK(r.co_sampled[0 * 4 + 3] == 3 && r.co_sampled[3 * 4 + 0] == 3);
  CHECK(r.co_assigned[0 * 4 + 1] == 3 && r.co_assigned[0 * 4 + 2] == 0);
  CHECK(r.probability[0 * 4 + 1] == 1 && r.probability[1 * 4 + 2] == 0 && r.probability[3 * 4 + 3] == 1);
  datamunge_stats_ConsensusClusteringResult_free(&r);
  CHECK(r.co_sampled == NULL && r.n == 0);
  datamunge_stats_ConsensusClusteringResult_free(NULL);

  /* K-means separates the two groups. */
  CHECK_OK(datamunge_stats_consensus_clustering_kmeans(x, 4, 1, &o, &k, &r));
  CHECK(r.probability[0 * 4 + 1] == 1 && r.probability[0 * 4 + 2] == 0);
  datamunge_stats_ConsensusClusteringResult_free(&r);

  /* Subsamples: symmetric counts, diagonal = times drawn, NaN or [0, 1] probabilities. */
  {
    double y[12];
    for (int i = 0; i < 12; ++i) y[i] = i < 6 ? i * .1 : 10 + i * .1;
    o.subsamples = 20;
    o.sample_fraction = .5;
    o.seed = 9;
    CHECK_OK(datamunge_stats_consensus_clustering_kmeans(y, 12, 1, &o, &k, &r));
    CHECK(r.sample_size == 6);
    {
      uint64_t diagonal = 0;
      int ok = 1;
      for (size_t i = 0; i < 12; ++i) {
        diagonal += r.co_sampled[i * 12 + i];
        for (size_t j = 0; j < 12; ++j) {
          const double p = r.probability[i * 12 + j];
          ok &= r.co_sampled[i * 12 + j] == r.co_sampled[j * 12 + i];
          ok &= r.co_assigned[i * 12 + j] <= r.co_sampled[i * 12 + j];
          ok &= r.co_sampled[i * 12 + j] == 0 ? isnan(p) : (p >= 0 && p <= 1);
        }
      }
      CHECK(ok);
      CHECK(diagonal == 20 * 6);
    }
    datamunge_stats_ConsensusClusteringResult_free(&r);
  }

  /* Errors. */
  o = datamunge_stats_ConsensusClusteringOptions_default();
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus clustering: partitioner must be callable");
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 0, 1, split_sign, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus clustering: invalid observations or controls");
  o.sample_fraction = 0;
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, split_sign, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.sample_fraction = .3;
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, split_sign, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus clustering: fewer sampled rows than requested clusters");
  o.sample_fraction = 1;
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, too_long, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus clustering: partition size must match the subsample");
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, single, NULL, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "consensus clustering: partition has the wrong number of nonempty clusters");
  CHECK_STATUS(datamunge_stats_consensus_clustering(x, 4, 1, failing, NULL, &o, &r), DATAMUNGE_OUT_OF_RANGE);
  CHECK(r.co_sampled == NULL);
  {
    const double bad[] = {0, NAN, 1, 2};
    CHECK_STATUS(datamunge_stats_consensus_clustering(bad, 4, 1, split_sign, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  }
  k.n_init = 0;
  CHECK_STATUS(datamunge_stats_consensus_clustering_kmeans(x, 4, 1, &o, &k, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "consensus clustering: invalid k-means controls");
  k = datamunge_stats_kmeans_defaults();
  k.tolerance = INFINITY;
  CHECK_STATUS(datamunge_stats_consensus_clustering_kmeans(x, 4, 1, &o, &k, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
