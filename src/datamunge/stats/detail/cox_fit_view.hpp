#pragma once

/// @file cox_fit_view.hpp
/// @brief Borrowed native views of fitted Cox models.

#include <datamunge/stats/cox_counting.h>
#include <datamunge/stats/survival.h>

#include <vector>

namespace datamunge::stats {
struct CoxCountingFit;
struct CoxPHFit;
}

/// @brief Private conversions from fitted C++ models to borrowed C views.
namespace datamunge::stats::detail {

/// @brief Read-only C view of a C++ fit (the C side never writes through it).
struct CoxCountingFitView {
    std::vector<datamunge_stats_CoxBaseline> baselines; ///< Baseline views.
    datamunge_stats_CoxCountingFit fit{};               ///< The view.

    /// @brief Views @p f.
    /// @param f Fit to view.
    explicit CoxCountingFitView(const CoxCountingFit& f);
};

/// @brief Returns a read-only native fit borrowing storage from @p fit.
datamunge_stats_CoxPHFit cox_ph_fit_view(const CoxPHFit& fit) noexcept;

} // namespace datamunge::stats::detail
