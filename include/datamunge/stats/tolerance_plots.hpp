#pragma once
/// @file tolerance_plots.hpp
/// @brief Confidence, prediction and tolerance intervals drawn against the sample.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/tolerance_limits.hpp>

#include <limits>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_statistical_intervals().
struct IntervalPlotOptions {
    double coverage{0.9};    ///< Population fraction covered by the tolerance intervals.
    double confidence{0.95}; ///< Confidence level of all four intervals (prediction: its probability).
    double true_mean{std::numeric_limits<double>::quiet_NaN()}; ///< Population mean, drawn when finite.
    /// Population limits containing the central `coverage` fraction, drawn when both are finite.
    double true_lower{std::numeric_limits<double>::quiet_NaN()};
    double true_upper{std::numeric_limits<double>::quiet_NaN()}; ///< See `true_lower`.
    std::string x_label{"x"}; ///< Axis label.
};

/// @brief The sample with four two-sided intervals that answer different questions: a confidence
/// interval for the mean \f$\bar x\pm t\,s/\sqrt n\f$, a prediction interval for one further
/// observation \f$\bar x\pm t\,s\sqrt{1+1/n}\f$, the exact normal tolerance interval and the
/// distribution-free (order-statistic) tolerance interval.
///
/// Each interval is a labelled row below a strip of the observations, with its limits printed
/// at the ends; the optional population mean and central-coverage limits are dashed vertical
/// lines. An infeasible distribution-free interval (too few observations) is drawn as an empty
/// row marked "needs more data".
/// @param x Sample (at least 3 finite values).
/// @param options Coverage, confidence, optional truth and axis label.
/// @return The plot.
/// @throws std::invalid_argument As normal_tolerance_interval(), or for fewer than 3 values.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_statistical_intervals({4.1, 5.2, 4.8, 5.9, 5.0, 4.4, 5.5, 4.9});
/// std::println("{}", p.title_text()); // Confidence, prediction and tolerance intervals
/// @endcode
/// @par References
/// - W. Q. Meeker, G. J. Hahn and L. A. Escobar (2017). *Statistical Intervals: A Guide for
///   Practitioners and Researchers*, 2nd ed. Wiley. doi:10.1002/9781118594841
/// @see normal_tolerance_interval(), nonparametric_tolerance_interval()
[[nodiscard]] graphics::RPlot plot_statistical_intervals(const std::vector<double>& x, const IntervalPlotOptions& options = {});

} // namespace datamunge::stats
