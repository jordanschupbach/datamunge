#pragma once

/// @file clustering_kmeans_detail.hpp
/// @brief Translation and common-scale normalization for matrix k-means callers.

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/kmeans.hpp>

#include "clustering_kmeans_detail.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

/// @brief Shared numerical helpers for k-means on observation matrices.
namespace datamunge::stats::clustering_detail {

/// @brief Uniform scale and normalized coordinates translated by the first row.
struct ScaledData {
    linalg::DenseMatrix<long double> values;       ///< Scaled points relative to the first observed point.
    long double scale{}; ///< Multiplier to restore original distances.
};

/// @brief Centers coordinates at the first point and bounds the largest coordinate difference.
inline ScaledData scale_clustering_data(const linalg::DenseMatrix<double>& data) {
    const auto n = data.rows(), d = data.cols();
    ScaledData result{linalg::DenseMatrix<long double>(n,d),0};
    datamunge_stats_detail_scale_clustering_data(data.data().data(), n, d, result.values.data().data(),
                                                 &result.scale);
    return result;
}

/// @brief Partitions normalized observations using the existing DataFrame k-means solver.
inline std::vector<std::size_t> matrix_kmeans(const ScaledData& scaled, std::size_t k,
    KMeansOptions controls) {
    const datamunge_stats_KMeansOptions c{controls.n_clusters, controls.max_iterations, controls.n_init,
                                          controls.tolerance, controls.seed};
    std::size_t* labels = nullptr;
    std::size_t count = 0;
    const auto st = datamunge_stats_detail_matrix_kmeans(scaled.values.data().data(), scaled.values.rows(),
                                                         scaled.values.cols(), scaled.scale, k, c, &labels, &count);
    base::CBuffer<std::size_t> owned(labels);
    base::check(st);
    return std::vector<std::size_t>(labels, labels + count);
}

} // namespace datamunge::stats::clustering_detail
