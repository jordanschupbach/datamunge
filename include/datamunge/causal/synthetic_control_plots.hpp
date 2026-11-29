#pragma once
/// @file synthetic_control_plots.hpp
/// @brief Synthetic-control figures: treated and synthetic paths, the gap, donor weights and
/// in-space placebo gaps.

#include <datamunge/causal/synthetic_control.hpp>
#include <datamunge/plot/plot.hpp>

#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Synthetic-control plots: the treated and synthetic outcome paths (top left), their gap
/// (top right), the donor weights (bottom left) and the placebo gaps with the permutation p-value
/// (bottom right).
///
/// The gap panel reports the pre- and post-treatment RMSPE. The weight panel shows donors with
/// weight of at least 0.001, largest first. The placebo panel draws each included placebo's gap in
/// grey behind the treated unit's gap in red, so an effect shows as a red line that leaves the
/// grey band after treatment; the subtitle gives the RMSPE ratio rank behind the p-value. A
/// vertical line marks the treatment period in every time panel.
/// @param data The data passed to synthetic_control_placebos().
/// @param result Output of synthetic_control_placebos().
/// @param donor_names Donor labels for the weight panel (empty: "donor 1", "donor 2", ...).
/// @param periods Time value of each row (empty: 1, 2, ..., T).
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument If names or periods have the wrong length, or the result does
///         not match the data.
/// @par Example
/// @code
/// dm::causal::SyntheticControlData d;
/// d.treated_predictors = {2.0, 3.0};
/// d.donor_predictors = dm::linalg::DenseMatrix<double>(2, 3, {1, 3, 5, 2, 4, 9});
/// d.treated_outcome = {2, 3, 9};
/// d.donor_outcomes = dm::linalg::DenseMatrix<double>(3, 3, {1, 3, 6, 2, 4, 8, 3, 3, 9});
/// d.fit_periods = {0, 1};
/// d.treatment_period = 2;
/// const auto r = dm::causal::synthetic_control_placebos(d, {.predictor_weights = {1, 1}});
/// std::println("{}", dm::causal::plot_synthetic_control(d, r).panel_count()); // 4
/// @endcode
/// @par References
/// - A. Abadie, A. Diamond and J. Hainmueller (2010). "Synthetic control methods for comparative
///   case studies: estimating the effect of California's tobacco control program". *Journal of
///   the American Statistical Association* 105(490), 493-505. doi:10.1198/jasa.2009.ap08746
/// - A. Abadie (2021). "Using synthetic controls: feasibility, data requirements, and
///   methodological aspects". *Journal of Economic Literature* 59(2), 391-425.
///   doi:10.1257/jel.20191450
/// @see synthetic_control(), synthetic_control_placebos()
[[nodiscard]] graphics::RLayout plot_synthetic_control(const SyntheticControlData& data,
                                                       const SyntheticControlPlacebos& result,
                                                       const std::vector<std::string>& donor_names = {},
                                                       const std::vector<double>& periods = {});

} // namespace datamunge::causal
