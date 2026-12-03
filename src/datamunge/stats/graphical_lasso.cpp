/// @file graphical_lasso.cpp
/// @brief C++ wrappers over the C graphical lasso (datamunge/stats/graphical_lasso.h).

#include <datamunge/stats/graphical_lasso.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/graphical_lasso.h>

#include <algorithm>

namespace datamunge::stats {
namespace {

/// @brief C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Owns a C result.
struct Owned {
    datamunge_stats_GraphicalLassoResult r{}; ///< The C result.
    ~Owned() { datamunge_stats_GraphicalLassoResult_free(&r); }
};

/// @brief Copies a C result.
GraphicalLassoResult convert(const datamunge_stats_GraphicalLassoResult& c) {
    const std::size_t p = c.p;
    GraphicalLassoResult result{linalg::DenseMatrix<double>(p, p), linalg::DenseMatrix<double>(p, p), {},
                                c.iterations, c.objective, c.max_kkt_violation, c.converged != 0};
    std::copy(c.precision, c.precision + p * p, result.precision.data().begin());
    std::copy(c.covariance, c.covariance + p * p, result.covariance.data().begin());
    for (std::size_t i = 0; i < c.edge_count; ++i)
        result.edges.push_back({c.edges[i].first, c.edges[i].second, c.edges[i].partial_correlation});
    return result;
}

} // namespace

GraphicalLassoResult graphical_lasso(const linalg::DenseMatrix<double>& empirical_covariance, double penalty,
    const GraphicalLassoOptions& options) {
    const datamunge_stats_GraphicalLassoOptions o{options.max_iterations, options.tolerance};
    Owned out;
    base::check(datamunge_stats_graphical_lasso(cview(empirical_covariance), penalty, &o, &out.r));
    return convert(out.r);
}

GraphicalLassoResult fit_graphical_lasso(const linalg::DenseMatrix<double>& observations, double penalty,
    const GraphicalLassoOptions& options) {
    const datamunge_stats_GraphicalLassoOptions o{options.max_iterations, options.tolerance};
    Owned out;
    base::check(datamunge_stats_fit_graphical_lasso(cview(observations), penalty, &o, &out.r));
    return convert(out.r);
}

} // namespace datamunge::stats
