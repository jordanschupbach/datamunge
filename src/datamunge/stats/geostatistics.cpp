/// @file geostatistics.cpp
/// @brief Variograms, variogram fits and kriging (wrapper over the C API in geostatistics.h).
#include <datamunge/stats/geostatistics.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/geostatistics.h>

#include <stdexcept>

namespace datamunge::stats {

namespace {

/// @brief Read-only row-major view of a dense matrix.
/// @param m The matrix.
/// @return The view.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts a C++ model to C.
/// @param m The model.
/// @return The C model.
datamunge_stats_VariogramModel to_c(const VariogramModel& m) {
    return {static_cast<int>(m.kind), m.nugget, m.partial_sill, m.range, m.kappa};
}

/// @brief Converts a C model to C++.
/// @param m The C model.
/// @return The model.
VariogramModel from_c(const datamunge_stats_VariogramModel& m) {
    return {static_cast<VariogramModelKind>(m.kind), m.nugget, m.partial_sill, m.range, m.kappa};
}

/// @brief Converts kriging options to C.
/// @param o The options.
/// @return The C options.
datamunge_stats_KrigingOptions to_c(const KrigingOptions& o) { return {o.max_neighbours, o.max_distance}; }

/// @brief Moves a C kriging result into C++ vectors and releases it.
/// @param c The C result (cleared on return).
/// @return The result.
KrigingResult take(datamunge_stats_KrigingResult& c) {
    struct Release {
        datamunge_stats_KrigingResult* p;
        ~Release() { datamunge_stats_KrigingResult_clear(p); }
    } release{&c};
    KrigingResult out;
    out.prediction.assign(c.prediction, c.prediction + c.count);
    out.variance.assign(c.variance, c.variance + c.count);
    if (c.trend_count > 0)
        out.trend_coefficients.assign(c.trend_coefficients, c.trend_coefficients + c.trend_count);
    return out;
}

} // namespace

std::vector<VariogramBin> empirical_variogram(const linalg::DenseMatrix<double>& coordinates,
                                              const std::vector<double>& values, const VariogramOptions& options) {
    const datamunge_stats_VariogramOptions o{options.cutoff,
                                             options.width,
                                             options.boundaries.data(),
                                             options.boundaries.size(),
                                             options.directions.data(),
                                             options.directions.size(),
                                             options.angular_tolerance,
                                             options.cressie ? 1 : 0};
    datamunge_stats_VariogramBin* bins = nullptr;
    std::size_t count = 0;
    base::check(datamunge_stats_empirical_variogram(cview(coordinates), values.data(), values.size(), &o, &bins,
                                                    &count));
    const base::CBuffer<datamunge_stats_VariogramBin> owned(bins);
    std::vector<VariogramBin> out;
    out.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const auto& b = bins[k];
        out.push_back({b.distance, b.gamma, b.pairs, b.direction, b.lower, b.upper});
    }
    return out;
}

double variogram_model_value(const VariogramModel& model, double h) {
    const auto m = to_c(model);
    double out = 0;
    base::check(datamunge_stats_variogram_model_value(&m, h, &out));
    return out;
}

double variogram_model_covariance(const VariogramModel& model, double h) {
    const auto m = to_c(model);
    double out = 0;
    base::check(datamunge_stats_variogram_model_covariance(&m, h, &out));
    return out;
}

VariogramFit fit_variogram(const std::vector<VariogramBin>& bins, const VariogramModel& initial,
                           const VariogramFitOptions& options) {
    std::vector<datamunge_stats_VariogramBin> c;
    c.reserve(bins.size());
    for (const auto& b : bins)
        c.push_back({b.distance, b.gamma, b.pairs, b.direction, b.lower, b.upper});
    const auto m = to_c(initial);
    const datamunge_stats_VariogramFitOptions o{static_cast<int>(options.weighting), options.fit_nugget ? 1 : 0,
                                                options.fit_range ? 1 : 0, options.max_iterations};
    datamunge_stats_VariogramFit f{};
    base::check(datamunge_stats_fit_variogram(c.data(), c.size(), &m, &o, &f));
    VariogramFit out;
    out.model = from_c(f.model);
    out.weighted_sse = f.weighted_sse;
    out.iterations = f.iterations;
    out.converged = f.converged != 0;
    return out;
}

KrigingResult simple_kriging(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                             const linalg::DenseMatrix<double>& targets, const VariogramModel& model, double mean,
                             const KrigingOptions& options) {
    const auto m = to_c(model);
    const auto o = to_c(options);
    datamunge_stats_KrigingResult r{};
    base::check(datamunge_stats_simple_kriging(cview(coordinates), values.data(), values.size(), cview(targets), &m,
                                               mean, &o, &r));
    return take(r);
}

KrigingResult ordinary_kriging(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                               const linalg::DenseMatrix<double>& targets, const VariogramModel& model,
                               const KrigingOptions& options) {
    const auto m = to_c(model);
    const auto o = to_c(options);
    datamunge_stats_KrigingResult r{};
    base::check(datamunge_stats_ordinary_kriging(cview(coordinates), values.data(), values.size(), cview(targets),
                                                 &m, &o, &r));
    return take(r);
}

KrigingResult universal_kriging(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                                const linalg::DenseMatrix<double>& trend, const linalg::DenseMatrix<double>& targets,
                                const linalg::DenseMatrix<double>& target_trend, const VariogramModel& model,
                                const KrigingOptions& options) {
    const auto m = to_c(model);
    const auto o = to_c(options);
    datamunge_stats_KrigingResult r{};
    base::check(datamunge_stats_universal_kriging(cview(coordinates), values.data(), values.size(), cview(trend),
                                                  cview(targets), cview(target_trend), &m, &o, &r));
    return take(r);
}

KrigingCrossValidation kriging_cross_validation(const linalg::DenseMatrix<double>& coordinates,
                                                const std::vector<double>& values, const VariogramModel& model,
                                                const linalg::DenseMatrix<double>& trend,
                                                const KrigingOptions& options) {
    const auto m = to_c(model);
    const auto o = to_c(options);
    datamunge_stats_KrigingCrossValidation c{};
    base::check(datamunge_stats_kriging_cross_validation(cview(coordinates), values.data(), values.size(), &m,
                                                         cview(trend), &o, &c));
    struct Release {
        datamunge_stats_KrigingCrossValidation* p;
        ~Release() { datamunge_stats_KrigingCrossValidation_clear(p); }
    } release{&c};
    KrigingCrossValidation cv;
    cv.prediction.assign(c.prediction, c.prediction + c.count);
    cv.variance.assign(c.variance, c.variance + c.count);
    cv.residual.assign(c.residual, c.residual + c.count);
    cv.zscore.assign(c.zscore, c.zscore + c.count);
    cv.mean_error = c.mean_error;
    cv.rmse = c.rmse;
    cv.mean_squared_zscore = c.mean_squared_zscore;
    return cv;
}

linalg::DenseMatrix<double> grid_coordinates(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.empty() || y.empty()) throw std::invalid_argument("grid_coordinates: empty grid");
    linalg::DenseMatrix<double> g(x.size() * y.size(), 2);
    base::check(datamunge_stats_grid_coordinates(x.data(), x.size(), y.data(), y.size(),
                                                 datamunge_mat_f64_of(g.data().data(), g.rows(), g.cols())));
    return g;
}

} // namespace datamunge::stats
