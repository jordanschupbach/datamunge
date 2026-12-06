/** @file spectral_clustering.h
 *  @brief Row-normalized spectral partitioning of symmetric affinity graphs.
 *  C++: datamunge/stats/spectral_clustering.hpp.
 */
#ifndef DATAMUNGE_STATS_SPECTRAL_CLUSTERING_H
#define DATAMUNGE_STATS_SPECTRAL_CLUSTERING_H

#include <datamunge/stats/kmeans.h>

DATAMUNGE_C_BEGIN

/** @brief Selected eigenvalues, embedding and cluster assignments owned by the fit.
 *  Release the arrays with datamunge_stats_SpectralClusteringFit_clear().
 *  @par Example
 *  @code
 *  datamunge_stats_SpectralClusteringFit fit = {0};
 *  datamunge_stats_SpectralClusteringFit_clear(&fit);
 *  @endcode
 */
typedef struct datamunge_stats_SpectralClusteringFit {
  double* eigenvalues;         /**< One eigenvalue per cluster, in increasing order. */
  double* embedding;           /**< Vertices by clusters, contiguous row-major. */
  size_t* labels;              /**< Zero-based labels numbered by first occurrence. */
  size_t vertices;             /**< Number of rows in the embedding and labels. */
  size_t clusters;             /**< Number of embedding columns and eigenvalues. */
  size_t connected_components; /**< Counts isolated vertices as separate components. */
} datamunge_stats_SpectralClusteringFit;

/** @brief Releases the owned arrays and resets the fit to empty.
 *  @param fit A library-created or zero-initialized fit, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_SpectralClusteringFit fit = {0};
 *  datamunge_stats_SpectralClusteringFit_clear(&fit);
 *  @endcode
 */
DATAMUNGE_C_API void datamunge_stats_SpectralClusteringFit_clear(datamunge_stats_SpectralClusteringFit* fit);

/** @brief Clusters a weighted graph with the symmetric normalized Laplacian.
 *  Row-normalizes the k lowest eigenvectors and applies k-means. When the
 *  graph already has k components, returns their exact partition and one-hot
 *  embedding. An isolated vertex contributes a zero mode.
 *  @param affinity Nonempty square view of finite symmetric nonnegative weights with zero diagonal.
 *  @param options Required clustering controls, including the requested cluster count k.
 *  @param out Receives the owned fit on success or an empty fit on failure.
 *             Clear any previously owned fit before reusing this output.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid inputs or too many
 *          components, DATAMUNGE_LENGTH_ERROR for excessive workspace,
 *          DATAMUNGE_NO_MEMORY, or DATAMUNGE_RUNTIME_ERROR if the fit fails.
 *  @par Example
 *  @code
 *  const double weights[] = {0, 1, 1, 0};
 *  datamunge_stats_KMeansOptions options = datamunge_stats_kmeans_defaults();
 *  options.n_clusters = 1;
 *  datamunge_stats_SpectralClusteringFit fit = {0};
 *  if (datamunge_stats_fit_spectral_clustering(datamunge_cmat_f64_of(weights, 2, 2), &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu\n", fit.labels[1]); // 0
 *  datamunge_stats_SpectralClusteringFit_clear(&fit);
 *  @endcode
 *  @par References
 *  Ng, Jordan and Weiss (2001), https://papers.nips.cc/paper/2092-on-spectral-clustering-analysis-and-an-algorithm
 *  @see datamunge_stats_fit_spectral_clustering_knn()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_spectral_clustering(datamunge_cmat_f64 affinity,
    const datamunge_stats_KMeansOptions* options, datamunge_stats_SpectralClusteringFit* out);

/** @brief Clusters a symmetric unweighted nearest-neighbor graph of the rows.
 *  Connects rows when either is among the other's nearest neighbors. Squared
 *  Euclidean distances are computed after rescaling by the global maximum
 *  absolute feature value. Ties are resolved by row order.
 *  @param observations View with at least one column of finite numeric features.
 *  @param neighbors Number of nearest neighbors per row, from one to rows minus one.
 *  @param options Required clustering controls, including the requested cluster count.
 *  @param out Receives the owned fit on success or an empty fit on failure.
 *             Clear any previously owned fit before reusing this output.
 *  @return DATAMUNGE_OK or the statuses of datamunge_stats_fit_spectral_clustering().
 *  @par Example
 *  @code
 *  const double points[] = {0, 1, 10, 11};
 *  datamunge_stats_KMeansOptions options = datamunge_stats_kmeans_defaults();
 *  options.n_clusters = 2;
 *  datamunge_stats_SpectralClusteringFit fit = {0};
 *  if (datamunge_stats_fit_spectral_clustering_knn(datamunge_cmat_f64_of(points, 4, 1), 1, &options, &fit) == DATAMUNGE_OK)
 *    printf("%zu %zu\n", fit.labels[0], fit.labels[3]); // 0 1
 *  datamunge_stats_SpectralClusteringFit_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_fit_spectral_clustering(), datamunge_stats_KnnGraph_build()
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_spectral_clustering_knn(datamunge_cmat_f64 observations,
    size_t neighbors, const datamunge_stats_KMeansOptions* options, datamunge_stats_SpectralClusteringFit* out);

DATAMUNGE_C_END
#endif
