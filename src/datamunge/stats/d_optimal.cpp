/// @file d_optimal.cpp
/// @brief C++ wrappers over the C D-optimal design search (datamunge/stats/d_optimal.h).

#include <datamunge/stats/d_optimal.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/d_optimal.h>

namespace datamunge::stats {
namespace {

/// @brief C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief C++ criteria from the C struct.
DesignCriteria from_c(const datamunge_stats_DesignCriteria& c) {
    DesignCriteria r;
    r.runs = c.runs;
    r.parameters = c.parameters;
    r.rank = c.rank;
    r.estimable = c.estimable != 0;
    r.log_det = c.log_det;
    r.d_criterion = c.d_criterion;
    r.a_criterion = c.a_criterion;
    r.g_efficiency = c.g_efficiency;
    return r;
}

} // namespace

DesignCriteria design_criteria(const linalg::DenseMatrix<double>& design,
                               const linalg::DenseMatrix<double>& candidates) {
    datamunge_stats_DesignCriteria c{};
    base::check(datamunge_stats_design_criteria(cview(design), cview(candidates), &c));
    return from_c(c);
}

DOptimalDesign d_optimal_design(const linalg::DenseMatrix<double>& candidates, std::size_t runs,
                                const DOptimalOptions& options) {
    const datamunge_stats_DOptimalOptions o{options.starts, options.seed, options.max_exchanges,
                                            options.allow_repeats ? 1 : 0};
    std::size_t* rows = nullptr;
    datamunge_stats_DesignCriteria c{};
    DOptimalDesign best;
    base::check(datamunge_stats_d_optimal_design(cview(candidates), runs, &o, &rows, &c, &best.exchanges));
    const base::CBuffer<std::size_t> owned(rows);
    best.rows.assign(rows, rows + runs);
    best.criteria = from_c(c);
    return best;
}

} // namespace datamunge::stats
