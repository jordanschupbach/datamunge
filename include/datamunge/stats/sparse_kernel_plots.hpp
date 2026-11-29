#pragma once
/// @file sparse_kernel_plots.hpp
/// @brief Model-agnostic plots for sparse kernel regressors (relevance and support vector machines).

#include <datamunge/plot/plot.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_relevance_fit().
struct RelevanceFitOptions {
    std::vector<double> truth{};      ///< Optional true function on the grid, drawn in green.
    std::vector<double> weights{};    ///< Optional weight per training point; adds a stem panel of the retained ones.
    double z{1.96};                   ///< Band half-width in predictive SDs.
    std::string point_name{"relevance vectors"}; ///< Legend name of the retained points.
    std::string x_label{"x"};         ///< X-axis label.
    std::string y_label{"y"};         ///< Y-axis label.
};

/// @brief A one-predictor sparse kernel fit: data, predictive mean and band, and the retained basis points.
///
/// The top panel shows the training points, the predictive mean on @p grid with a ±z·sd band,
/// the optional truth, and rings around the points flagged in @p retained. When weights are
/// given, a lower panel draws each retained point's weight as a stem at its x. The subtitle
/// counts the retained points and the training points outside the band.
/// @param x Training inputs.
/// @param y Training targets.
/// @param grid Increasing prediction inputs.
/// @param mean Predictive mean on the grid.
/// @param sd Predictive standard deviation on the grid (non-negative).
/// @param retained Non-zero for the training points kept by the model.
/// @param options Truth, weights, band width and labels.
/// @return A 1 × 1 layout, or 2 × 1 with weights.
/// @throws std::invalid_argument For length mismatches, a non-increasing grid or a negative sd.
/// @par Example
/// @code
/// const auto l = dm::stats::plot_relevance_fit({0, 1, 2}, {0, 1, 0}, {0, 1, 2}, {0, 0.9, 0}, {0.1, 0.1, 0.1}, {0, 1, 0});
/// std::println("{}", l.panel(0).subtitle_text()); // 1 of 3 points retained; 0 outside the ±1.96 sd band
/// @endcode
/// @par References
/// Tipping, M. E. (2001). Sparse Bayesian learning and the relevance vector machine. Journal of Machine Learning Research, 1, 211–244.
/// @see algorithms::rvm_predictive()
[[nodiscard]] graphics::RLayout plot_relevance_fit(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& grid,
                                                   const std::vector<double>& mean, const std::vector<double>& sd,
                                                   const std::vector<char>& retained, const RelevanceFitOptions& options = {});

} // namespace datamunge::stats
