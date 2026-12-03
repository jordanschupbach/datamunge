#pragma once

/// @file knn_common.hpp
/// @brief Neighbour search shared by stats::KNNClassifier and stats::KNNRegressor: per-feature
///        scaling, exact leave-one-out rescaling, and the sorted distance list (inline wrappers
///        over the C API in knn_common.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/stats/detail/knn_common.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief Distance used to rank neighbours, computed on the (standardised) predictors.
enum class DistanceMetric {
    Euclidean,  ///< \f$\lVert a-b\rVert_2=\sqrt{\sum_j(a_j-b_j)^2}\f$.
    Manhattan   ///< \f$\lVert a-b\rVert_1=\sum_j|a_j-b_j|\f$.
};

/// @brief The neighbours of a set of query points, as returned by the kneighbors() methods.
struct KNNNeighbors {
    /// @brief For each query, the training-row positions of its neighbours, nearest first.
    std::vector<std::vector<std::size_t>> index;
    /// @brief The matching distances, measured on the standardised predictors.
    std::vector<std::vector<double>> distance;
};

/// @brief Implementation helpers shared by the k-NN classes.
namespace detail {

/// @brief Read-only C view of a row-major DenseMatrix.
/// @param X The matrix.
/// @return The view (no copy).
inline datamunge_cmat_f64 knn_view(const linalg::DenseMatrix<double>& X) noexcept {
    return datamunge_cmat_f64_of(X.data().data(), X.rows(), X.cols());
}

/// @brief Column means and population standard deviations of the training predictors.
struct KnnScaling {
    std::vector<double> mean;   ///< Column means (0 when not standardising).
    std::vector<double> scale;  ///< Column standard deviations, divisor \f$n\f$ (1 when not standardising or constant).
    std::vector<double> ss;     ///< Centred column sums of squares, for the leave-one-out downdate.
};

/// @brief Computes the scaling of @p X.
/// @param X            Raw training predictors, one row per observation.
/// @param standardize  When false, every mean is 0 and every scale 1.
/// @return The scaling.
inline KnnScaling knn_scaling(const linalg::DenseMatrix<double>& X, bool standardize) {
    const std::size_t p = X.cols();
    KnnScaling s{std::vector<double>(p, 0.0), std::vector<double>(p, 1.0), std::vector<double>(p, 0.0)};
    datamunge_stats_detail_knn_scaling(knn_view(X), standardize ? 1 : 0, s.mean.data(), s.scale.data(), s.ss.data());
    return s;
}

/// @brief Per-predictor multipliers \f$1/s_j\f$ that turn raw differences into standardised ones.
/// @param s  Scaling of the training rows.
/// @return One multiplier per predictor.
inline std::vector<double> knn_multipliers(const KnnScaling& s) {
    std::vector<double> m(s.scale.size());
    datamunge_stats_detail_knn_multipliers(s.scale.data(), m.size(), m.data());
    return m;
}

/// @brief Multipliers \f$1/s_{-i,j}\f$ for the standardisation a fit without row @p i would use.
///
/// Removing \f$x_i\f$ downdates the centred sum of squares to
/// \f$SS_j-\tfrac{n}{n-1}(x_{ij}-\bar x_j)^2\f$, which gives \f$s_{-i,j}\f$ (divisor \f$n-1\f$, the
/// remaining count). The means cancel in differences, so only the scales matter.
/// @param s            Scaling of all rows.
/// @param X            Raw training predictors.
/// @param i            Row left out.
/// @param standardize  When false, every multiplier is 1.
/// @return One multiplier per predictor.
inline std::vector<double> knn_loo_multipliers(const KnnScaling& s, const linalg::DenseMatrix<double>& X,
                                               std::size_t i, bool standardize) {
    std::vector<double> m(X.cols(), 1.0);
    datamunge_stats_detail_knn_loo_multipliers(s.mean.data(), s.scale.data(), s.ss.data(), knn_view(X), i,
                                               standardize ? 1 : 0, m.data());
    return m;
}

/// @brief The @p kk nearest training rows to @p query, sorted by distance and then row index.
///
/// Each difference is taken on the raw values and then multiplied, so equal raw differences
/// give exactly equal distances and ties are broken by row order, not by rounding.
/// @param X        Raw training predictors.
/// @param query    Raw query point.
/// @param metric   Distance.
/// @param kk       How many neighbours to return (at most the candidates available).
/// @param mult     Per-predictor multipliers (\f$1/s_j\f$), one per predictor.
/// @param exclude  A row to skip (leave-one-out), or `SIZE_MAX` for none.
/// @return Pairs (distance, row), nearest first.
inline std::vector<std::pair<double, std::size_t>> knn_nearest(const linalg::DenseMatrix<double>& X,
                                                               const std::vector<double>& query, DistanceMetric metric,
                                                               std::size_t kk, const std::vector<double>& mult,
                                                               std::size_t exclude = SIZE_MAX) {
    const std::size_t n = X.rows();
    std::vector<double> distance(n);
    std::vector<std::size_t> index(n);
    std::size_t count = 0;
    base::check(datamunge_stats_detail_knn_nearest(knn_view(X), query.data(),
                                                   static_cast<datamunge_stats_DistanceMetric>(metric), kk,
                                                   mult.data(), exclude, distance.data(), index.data(), &count));
    std::vector<std::pair<double, std::size_t>> d;
    d.reserve(count);
    for (std::size_t r = 0; r < count; ++r) d.emplace_back(distance[r], index[r]);
    return d;
}

/// @brief Vote weight of a neighbour at distance @p d.
/// @param d         Distance.
/// @param weighted  Inverse-distance weighting (true) or uniform (false).
/// @return \f$1/(d+10^{-12})\f$ or 1; an exact match therefore outvotes every other neighbour.
inline double knn_weight(double d, bool weighted) {
    return datamunge_stats_detail_knn_weight(d, weighted ? 1 : 0);
}

} // namespace detail

} // namespace datamunge::stats
