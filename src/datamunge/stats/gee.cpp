/// @file gee.cpp
/// @brief Generalized estimating equations (wrapper over the C API in gee.h).

#include <datamunge/stats/gee.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gee.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Copies a library-allocated square block (empty when size is 0).
linalg::DenseMatrix<double> square(const double* data, std::size_t size) {
    if (size == 0)
        return {};
    return linalg::DenseMatrix<double>(size, size, std::vector<double>(data, data + size * size));
}

} // namespace

std::vector<double> GEEFit::predict(const linalg::DenseMatrix<double>& design, const std::vector<double>& offset) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_gee_predict(static_cast<int>(family), coefficients.data(), coefficients.size(),
                                           cview(design), offset.data(), offset.size(), result.data()));
    return result;
}

GEEFit fit_gee(const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
    const std::vector<std::size_t>& cluster, const GEEOptions& options) {
    datamunge_stats_GEEOptions o{};
    o.family = static_cast<int>(options.family);
    o.correlation = static_cast<int>(options.correlation);
    o.has_fixed_correlation = options.fixed_correlation ? 1 : 0;
    o.fixed_correlation = options.fixed_correlation.value_or(0.0);
    o.visit = options.visit.data();
    o.visit_count = options.visit.size();
    o.trials = options.trials.data();
    o.trials_count = options.trials.size();
    o.offset = options.offset.data();
    o.offset_count = options.offset.size();
    o.max_iterations = options.max_iterations;
    o.tolerance = options.tolerance;
    datamunge_stats_GEEFit c{};
    base::check(datamunge_stats_fit_gee(cview(design), response.data(), response.size(), cluster.data(),
                                       cluster.size(), &o, &c));
    struct Release {
        datamunge_stats_GEEFit* p;
        ~Release() { datamunge_stats_GEEFit_clear(p); }
    } release{&c};
    return {static_cast<GEEFamily>(c.family),
            std::vector<double>(c.coefficients, c.coefficients + c.p),
            std::vector<double>(c.fitted, c.fitted + c.n),
            c.correlation_parameter,
            c.dispersion,
            square(c.model_covariance, c.covariance_size),
            square(c.sandwich_covariance, c.covariance_size),
            static_cast<GEEStatus>(c.status),
            c.iterations};
}

} // namespace datamunge::stats
