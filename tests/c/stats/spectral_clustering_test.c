#include "../check.h"

#include <datamunge/stats/spectral_clustering.h>

static void connected(void) {
  const double weights[] = {
    0, 1, .9, 0, 0, 0,
    1, 0, .8, 0, 0, 0,
    .9, .8, 0, .08, 0, 0,
    0, 0, .08, 0, 1.1, .9,
    0, 0, 0, 1.1, 0, .7,
    0, 0, 0, .9, .7, 0,
  };
  const size_t expected[] = {0, 0, 0, 1, 1, 1};
  datamunge_stats_KMeansOptions options = datamunge_stats_kmeans_defaults();
  options.n_clusters = 2;
  options.seed = 121;
  datamunge_stats_SpectralClusteringFit fit = {0};
  const datamunge_cmat_f64 affinity = {weights, 6, 6, 1, 6};
  CHECK_OK(datamunge_stats_fit_spectral_clustering(affinity, &options, &fit));
  if (fit.labels) {
    CHECK(fit.vertices == 6 && fit.clusters == 2 && fit.connected_components == 1);
    CHECK(memcmp(fit.labels, expected, sizeof(expected)) == 0);
    CHECK(fit.eigenvalues[0] == 0);
    CHECK_NEAR(fit.eigenvalues[1], .0281393473981193, 1e-13);
    CHECK_NEAR(fit.embedding[0] * fit.embedding[6] + fit.embedding[1] * fit.embedding[7],
               .00594943092783036, 1e-13);
    for (size_t i = 0; i < 6; ++i)
      CHECK_NEAR(hypot(fit.embedding[2 * i], fit.embedding[2 * i + 1]), 1, 2e-16);
  }
  datamunge_stats_SpectralClusteringFit_clear(&fit);
  CHECK(!fit.labels && !fit.embedding && !fit.eigenvalues && fit.vertices == 0);
}

static void components(void) {
  const double weights[] = {0, 1, 0, 1, 0, 0, 0, 0, 0};
  datamunge_stats_KMeansOptions options = datamunge_stats_kmeans_defaults();
  options.n_clusters = 2;
  datamunge_stats_SpectralClusteringFit fit = {0};
  const datamunge_cmat_f64 affinity = datamunge_cmat_f64_of(weights, 3, 3);
  CHECK_OK(datamunge_stats_fit_spectral_clustering(affinity, &options, &fit));
  if (fit.labels) {
    const size_t labels[] = {0, 0, 1};
    const double embedding[] = {1, 0, 1, 0, 0, 1};
    CHECK(fit.connected_components == 2);
    CHECK(memcmp(fit.labels, labels, sizeof(labels)) == 0);
    CHECK(memcmp(fit.embedding, embedding, sizeof(embedding)) == 0);
    CHECK(fit.eigenvalues[0] == 0 && fit.eigenvalues[1] == 0);
  }
  datamunge_stats_SpectralClusteringFit_clear(&fit);
  options.n_clusters = 1;
  CHECK_STATUS(datamunge_stats_fit_spectral_clustering(affinity, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral clustering: more connected components than clusters");
  CHECK(fit.connected_components == 0 && !fit.labels);
}

static void knn_and_errors(void) {
  const double coords[] = {11, 10, 1, 0};
  datamunge_stats_KMeansOptions options = datamunge_stats_kmeans_defaults();
  options.n_clusters = 2;
  datamunge_stats_SpectralClusteringFit fit = {0};
  const datamunge_cmat_f64 points = {coords + 3, 4, 1, -1, 1};
  CHECK_OK(datamunge_stats_fit_spectral_clustering_knn(points, 1, &options, &fit));
  if (fit.labels) {
    const size_t labels[] = {0, 0, 1, 1};
    CHECK(fit.connected_components == 2);
    CHECK(memcmp(fit.labels, labels, sizeof(labels)) == 0);
  }
  datamunge_stats_SpectralClusteringFit_clear(&fit);
  CHECK_STATUS(datamunge_stats_fit_spectral_clustering_knn(points, 0, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral clustering: invalid observations or neighbor count");
  const double infinite[] = {0, INFINITY};
  CHECK_STATUS(datamunge_stats_fit_spectral_clustering_knn(datamunge_cmat_f64_of(infinite, 2, 1), 1, &options, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral clustering: observations must be finite");
  const double asymmetric[] = {0, 1, 2, 0};
  const datamunge_cmat_f64 affinity = datamunge_cmat_f64_of(asymmetric, 2, 2);
  CHECK_STATUS(datamunge_stats_fit_spectral_clustering(affinity, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral clustering: affinities must be finite, nonnegative and symmetric");
  options.n_init = 0;
  CHECK_STATUS(datamunge_stats_fit_spectral_clustering(affinity, &options, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spectral clustering: invalid clustering controls");
  CHECK(!fit.labels && !fit.eigenvalues && !fit.embedding);
}

int main(void) {
  connected();
  components();
  knn_and_errors();
  return check_finish();
}
