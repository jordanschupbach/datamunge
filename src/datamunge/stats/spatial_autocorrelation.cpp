/// @file spatial_autocorrelation.cpp
/// @brief Spatial weights and Moran/Geary/Getis-Ord statistics (wrappers over the C API in
/// spatial_autocorrelation.h).
#include <datamunge/stats/spatial_autocorrelation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/spatial_autocorrelation.h>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ records.
namespace {
/// @brief Dense row-major matrix of doubles.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a matrix.
datamunge_cmat_f64 view(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Frees a library-allocated array on scope exit.
template <typename T>
struct Owned {
    T* p = nullptr; ///< The array (or null).
    ~Owned() { datamunge_free(p); }
};

/// @brief Takes a library-allocated rows x cols matrix.
Matrix take_matrix(const Owned<double>& a, std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, std::vector<double>(a.p, a.p + rows * cols));
}

/// @brief C options of the global tests.
datamunge_stats_SpatialAutocorrelationOptions to_c(const SpatialAutocorrelationOptions& o) {
    return {o.randomisation, static_cast<datamunge_stats_SpatialAlternative>(o.alternative), o.permutations, o.seed};
}

/// @brief C options of the local statistics.
datamunge_stats_LocalStatisticOptions to_c(const LocalStatisticOptions& o) {
    return {o.conditional, static_cast<datamunge_stats_SpatialAlternative>(o.alternative), o.permutations, o.seed};
}

/// @brief C++ global test from the C record.
SpatialAutocorrelationTest from_c(const datamunge_stats_SpatialAutocorrelationTest& t) {
    return {t.statistic, t.expectation, t.variance, t.z, t.p_value,
            t.permutation_p_value, t.permutation_mean, t.permutation_sd};
}

/// @brief C++ local statistics from the C array.
std::vector<LocalStatistic> take_local(const Owned<datamunge_stats_LocalStatistic>& a, std::size_t n) {
    std::vector<LocalStatistic> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& s = a.p[i];
        out[i] = {s.statistic, s.expectation, s.variance, s.z, s.p_value, s.permutation_p_value,
                  s.permutation_mean, s.permutation_sd, static_cast<LisaQuadrant>(s.quadrant)};
    }
    return out;
}
} // namespace

linalg::DenseMatrix<double> knn_weights(const linalg::DenseMatrix<double>& coordinates, std::size_t k) {
    Owned<double> w;
    base::check(datamunge_stats_knn_weights(view(coordinates), k, &w.p));
    return take_matrix(w, coordinates.rows(), coordinates.rows());
}

linalg::DenseMatrix<double> distance_band_weights(const linalg::DenseMatrix<double>& coordinates, double lower, double upper) {
    Owned<double> w;
    base::check(datamunge_stats_distance_band_weights(view(coordinates), lower, upper, &w.p));
    return take_matrix(w, coordinates.rows(), coordinates.rows());
}

linalg::DenseMatrix<double> row_standardize(const linalg::DenseMatrix<double>& weights) {
    Owned<double> w;
    base::check(datamunge_stats_row_standardize(view(weights), &w.p));
    return take_matrix(w, weights.rows(), weights.cols());
}

SpatialAutocorrelationTest morans_i(const std::vector<double>& values,
                                    const linalg::DenseMatrix<double>& weights,
                                    const SpatialAutocorrelationOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_SpatialAutocorrelationTest t{};
    base::check(datamunge_stats_morans_i(values.data(), values.size(), view(weights), &o, &t));
    return from_c(t);
}

SpatialAutocorrelationTest gearys_c(const std::vector<double>& values,
                                    const linalg::DenseMatrix<double>& weights,
                                    const SpatialAutocorrelationOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_SpatialAutocorrelationTest t{};
    base::check(datamunge_stats_gearys_c(values.data(), values.size(), view(weights), &o, &t));
    return from_c(t);
}

std::vector<LocalStatistic> local_morans_i(const std::vector<double>& values,
                                           const linalg::DenseMatrix<double>& weights,
                                           const LocalStatisticOptions& options) {
    const auto o = to_c(options);
    Owned<datamunge_stats_LocalStatistic> out;
    base::check(datamunge_stats_local_morans_i(values.data(), values.size(), view(weights), &o, &out.p));
    return take_local(out, values.size());
}

std::vector<LocalStatistic> local_getis_ord(const std::vector<double>& values,
                                            const linalg::DenseMatrix<double>& weights, bool star,
                                            const LocalStatisticOptions& options) {
    const auto o = to_c(options);
    Owned<datamunge_stats_LocalStatistic> out;
    base::check(datamunge_stats_local_getis_ord(values.data(), values.size(), view(weights), star, &o, &out.p));
    return take_local(out, values.size());
}

} // namespace datamunge::stats
