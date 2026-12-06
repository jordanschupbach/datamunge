/// @file spectral_clustering.cpp
/// @brief C++ value adapters for native spectral clustering.

#include <datamunge/stats/spectral_clustering.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/spectral_clustering.h>

#include <algorithm>

namespace datamunge::stats {

/// @brief Conversions between the C++ values and the native spectral clustering API.
namespace {

/// @brief Converts the clustering controls field by field.
datamunge_stats_KMeansOptions native_options(const KMeansOptions& options) {
    return {options.n_clusters, options.max_iterations, options.n_init, options.tolerance, options.seed};
}

/// @brief Borrows a row-major view of the caller's matrix for the duration of the fit.
datamunge_cmat_f64 native_view(const linalg::DenseMatrix<double>& matrix) {
    return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

/// @brief Copies library-owned buffers into the public C++ value type.
SpectralClusteringFit copy_fit(const datamunge_stats_SpectralClusteringFit& fit) {
    SpectralClusteringFit result;
    result.eigenvalues.assign(fit.eigenvalues, fit.eigenvalues + fit.clusters);
    result.embedding = linalg::DenseMatrix<double>(fit.vertices, fit.clusters);
    std::copy_n(fit.embedding, fit.vertices * fit.clusters, result.embedding.data().begin());
    result.labels.assign(fit.labels, fit.labels + fit.vertices);
    result.connected_components = fit.connected_components;
    return result;
}

} // namespace

SpectralClusteringFit fit_spectral_clustering(const linalg::DenseMatrix<double>& affinity,
    const KMeansOptions& options) {
    datamunge_stats_SpectralClusteringFit fit{};
    base::Handle<datamunge_stats_SpectralClusteringFit, datamunge_stats_SpectralClusteringFit_clear> owned(&fit);
    const auto controls = native_options(options);
    base::check(datamunge_stats_fit_spectral_clustering(native_view(affinity), &controls, &fit));
    return copy_fit(fit);
}

SpectralClusteringFit fit_spectral_clustering_knn(const linalg::DenseMatrix<double>& observations,
    std::size_t neighbors, const KMeansOptions& options) {
    datamunge_stats_SpectralClusteringFit fit{};
    base::Handle<datamunge_stats_SpectralClusteringFit, datamunge_stats_SpectralClusteringFit_clear> owned(&fit);
    const auto controls = native_options(options);
    base::check(datamunge_stats_fit_spectral_clustering_knn(native_view(observations), neighbors, &controls, &fit));
    return copy_fit(fit);
}

} // namespace datamunge::stats
