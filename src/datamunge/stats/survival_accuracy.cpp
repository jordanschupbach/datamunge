/// @file survival_accuracy.cpp
/// @brief C++ wrappers over the C API in survival_accuracy.h.

#include <datamunge/stats/survival_accuracy.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survival_accuracy.h>

namespace datamunge::stats {

static_assert(sizeof(SurvivalObservation) == sizeof(datamunge_stats_SurvivalObservation));

/// @brief Views of C++ data as C data.
namespace {

/// @brief C view of follow-up records (layout-identical).
const datamunge_stats_SurvivalObservation* c_view(const std::vector<SurvivalObservation>& v) noexcept {
    return reinterpret_cast<const datamunge_stats_SurvivalObservation*>(v.data());
}

/// @brief Read-only row-major view of a dense matrix.
datamunge_cmat_f64 c_view(const linalg::DenseMatrix<double>& m) noexcept {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

TimeDependentAuc time_dependent_auc(const std::vector<SurvivalObservation>& observations,
                                    const linalg::DenseMatrix<double>& risk, const std::vector<double>& times) {
    const std::size_t m = times.size();
    TimeDependentAuc out{times, std::vector<double>(m), std::vector<std::size_t>(m), std::vector<std::size_t>(m)};
    base::check(datamunge_stats_time_dependent_auc(c_view(observations), observations.size(), c_view(risk), times.data(),
                                                   m, out.auc.data(), out.cases.data(), out.controls.data()));
    return out;
}

BrierScore brier_score(const std::vector<SurvivalObservation>& observations, const linalg::DenseMatrix<double>& survival,
                       const std::vector<double>& times) {
    const std::size_t m = times.size();
    BrierScore out{times, std::vector<double>(m), std::vector<double>(m), 0, 0, 0};
    datamunge_stats_BrierSummary s{};
    base::check(datamunge_stats_brier_score(c_view(observations), observations.size(), c_view(survival), times.data(),
                                            m, out.brier.data(), out.null_brier.data(), &s));
    out.integrated = s.integrated;
    out.null_integrated = s.null_integrated;
    out.explained = s.explained;
    return out;
}

} // namespace datamunge::stats
