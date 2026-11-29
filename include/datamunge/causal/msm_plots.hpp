#pragma once
/// @file msm_plots.hpp
/// @brief Marginal structural model figures: stabilized weights over time and the fitted
/// dose-response with its confidence band.

#include <datamunge/causal/msm.hpp>
#include <datamunge/plot/plot.hpp>

#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Marginal structural model plot: the distribution of the cumulative weights in each
/// interval (left) and the fitted dose-response with a pointwise confidence band (right).
///
/// The left panel draws, on a log10 scale, a box from the 25th to the 75th percentile, whiskers to
/// the 1st and 99th percentiles, the median as a bar and the mean as a point for the weights at
/// each distinct time. Stabilized weights from correctly specified models have mean 1 in every
/// interval; growing spread shows the variance cost of the accumulating factors. The right panel
/// draws the structural model \f$g^{-1}(\beta_0+\beta_1 d)\f$ over the dose grid (identity link for
/// a linear MSM, logistic for a pooled-logistic one) with a band from the cluster-robust
/// covariance, computed on the linear-predictor scale and transformed.
/// @param weights Weight of each row (for example, product of treatment and censoring weights).
/// @param time Time or interval of each row.
/// @param fit Output of fit_marginal_structural_model() with a single dose column.
/// @param family Family used in the fit.
/// @param dose_grid Dose values at which to draw the curve (at least two).
/// @param dose_label Axis label of the dose.
/// @param confidence Level of the pointwise band, in (0, 1).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument If weights and time differ in length, a weight is not positive and
///         finite, the fit does not have exactly two coefficients and a 2 × 2 covariance, the grid
///         has fewer than two points, or the level is outside (0, 1).
/// @par Example
/// @code
/// dm::causal::MsmFit fit;
/// fit.coefficients = {2.0, -1.0};
/// fit.covariance = {0.01, 0.0, 0.0, 0.0025};
/// const auto p = dm::causal::plot_msm({1.0, 0.8, 1.3, 0.9}, {0, 0, 1, 1}, fit,
///                                     dm::causal::MsmFamily::linear, {0, 1, 2, 3, 4, 5});
/// std::println("{}", p.panel_count()); // 2
/// @endcode
/// @par References
/// - J. M. Robins, M. A. Hernán and B. Brumback (2000). "Marginal structural models and causal
///   inference in epidemiology". *Epidemiology* 11(5), 550-560.
///   doi:10.1097/00001648-200009000-00011
/// - S. R. Cole and M. A. Hernán (2008). "Constructing inverse probability weights for marginal
///   structural models". *American Journal of Epidemiology* 168(6), 656-664.
///   doi:10.1093/aje/kwn164
/// @see longitudinal_weights(), fit_marginal_structural_model()
[[nodiscard]] graphics::RLayout plot_msm(const std::vector<double>& weights, const std::vector<double>& time,
                                         const MsmFit& fit, MsmFamily family, const std::vector<double>& dose_grid,
                                         const std::string& dose_label = "Cumulative treatment",
                                         double confidence = 0.95);

} // namespace datamunge::causal
