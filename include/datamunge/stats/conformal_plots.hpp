#pragma once
/// @file conformal_plots.hpp
/// @brief Conformal prediction diagnostics: interval bands with conditional coverage, and
/// prediction-set sizes with class-conditional coverage.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/conformal.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Options for plot_conformal_intervals().
struct ConformalIntervalPlotOptions {
    double alpha{0.1};             ///< Miscoverage level; the target coverage is 1 − alpha.
    std::size_t bins{5};           ///< Equal-width bins of x for the conditional coverage.
    std::size_t max_points{600};   ///< Test points drawn in the band panel (the first ones; all are used for coverage).
    std::string x_label{"x"};      ///< Covariate label.
    std::string y_label{"y"};      ///< Response label.
    std::string title{"Conformal prediction intervals"}; ///< Title of the band panel.
};

/// @brief Prediction intervals on test data: the band against one covariate with covered points
/// in grey and misses in red (left), and the coverage in equal-width bins of the covariate with
/// ±2 binomial standard errors and the 1 − α target (right).
///
/// Works for any interval method, conformal or not: the intervals are inputs. Split conformal
/// prediction guarantees the marginal coverage only, so the right panel shows where an interval
/// over- or under-covers.
/// @param x Covariate of each test point.
/// @param truth Observed response.
/// @param lower Lower interval limits.
/// @param upper Upper interval limits.
/// @param options Level, bins and labels.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For mismatched or empty inputs, nonfinite values, lower > upper,
///         alpha outside (0, 1) or zero bins.
/// @par Example
/// @code
/// const std::vector<double> x{1, 2, 3, 4, 5, 6}, y{1.1, 2.3, 2.8, 4.5, 4.9, 6.8};
/// std::vector<double> lo, hi;
/// for (double v : x) lo.push_back(v - 0.5), hi.push_back(v + 0.5);
/// const auto l = dm::stats::plot_conformal_intervals(x, y, lo, hi, {.bins = 2});
/// std::println("{}", l.panel(0).subtitle_text()); // coverage 83.3% (target 90%); mean width 1
/// @endcode
/// @par References
/// - J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman (2018). "Distribution-free
///   predictive inference for regression". *Journal of the American Statistical Association*
///   113(523), 1094-1111. doi:10.1080/01621459.2017.1307116
/// - A. N. Angelopoulos and S. Bates (2023). "Conformal prediction: a gentle introduction".
///   *Foundations and Trends in Machine Learning* 16(4), 494-591. doi:10.1561/2200000101
/// @see SplitConformalRegressor, plot_conformal_sets()
[[nodiscard]] graphics::RLayout plot_conformal_intervals(const std::vector<double>& x, const std::vector<double>& truth,
                                                         const std::vector<double>& lower, const std::vector<double>& upper,
                                                         const ConformalIntervalPlotOptions& options = {});

/// @brief Prediction-set diagnostics for one or more conformal classifiers evaluated on the same
/// test set: the distribution of set sizes 0…K (left) and the coverage within each true class
/// (right) against the 1 − α target, one bar colour per method.
///
/// The legend gives each method's marginal coverage and mean set size.
/// @param evaluations SplitConformalClassifier::evaluate() results, one per method.
/// @param methods Method names, one per evaluation.
/// @param classes Class names (K of them).
/// @param alpha Miscoverage level.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For an empty or mismatched input, or alpha outside (0, 1).
/// @par Example
/// @code
/// dm::stats::SplitConformalClassifier::Evaluation e;
/// e.coverage = 0.9, e.average_set_size = 1.1, e.size_counts = {0, 9, 1}, e.class_coverage = {0.8, 1.0};
/// const auto l = dm::stats::plot_conformal_sets({e}, {"LAC"}, {"a", "b"}, 0.1);
/// std::println("{}", l.panel(1).subtitle_text()); // class coverage from 80.0% to 100.0%; target 90%
/// @endcode
/// @par References
/// - M. Sadinle, J. Lei and L. Wasserman (2019). "Least ambiguous set-valued classifiers with
///   bounded error levels". *Journal of the American Statistical Association* 114(525), 223-234.
///   doi:10.1080/01621459.2017.1395341
/// - Y. Romano, M. Sesia and E. J. Candès (2020). "Classification with valid and adaptive
///   coverage". *Advances in Neural Information Processing Systems* 33, 3581-3591.
/// @see SplitConformalClassifier, plot_conformal_intervals()
[[nodiscard]] graphics::RLayout plot_conformal_sets(const std::vector<SplitConformalClassifier::Evaluation>& evaluations,
                                                    const std::vector<std::string>& methods,
                                                    const std::vector<std::string>& classes, double alpha);

} // namespace datamunge::stats
