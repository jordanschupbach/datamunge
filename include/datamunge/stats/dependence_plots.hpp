#pragma once
/// @file dependence_plots.hpp
/// @brief Dependence figures for several variables: a correlation heatmap with confidence
/// intervals, a partial-correlation network, and a distance-correlation matrix.

#include <datamunge/plot/plot.hpp>

#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Correlation heatmap: the lower triangle shows each Pearson correlation with its
/// Fisher-z confidence interval, coloured blue for positive and red for negative, in full colour
/// only when the interval excludes zero.
/// @param columns Variables (equal lengths, at least 4 observations).
/// @param names Variable names (empty: "X1", …).
/// @param confidence Interval coverage (pointwise; not adjusted for multiplicity).
/// @return The plot.
/// @throws std::invalid_argument For fewer than 2 variables, unequal lengths, fewer than 4
///         observations, a constant variable, or a name count that does not match.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_correlation_matrix({{1, 2, 3, 4, 5}, {2, 1, 4, 3, 5}}, {"a", "b"});
/// std::println("{}", p.title_text()); // Correlation matrix
/// @endcode
/// @par References
/// - M. Friendly (2002). "Corrgrams: exploratory displays for correlation matrices". *The
///   American Statistician* 56(4), 316-324. doi:10.1198/000313002533
/// @see pearson_correlation_test(), plot_partial_correlation_network()
[[nodiscard]] graphics::RPlot plot_correlation_matrix(const std::vector<std::vector<double>>& columns,
                                                      const std::vector<std::string>& names = {},
                                                      double confidence = 0.95);

/// @brief Partial-correlation network: variables on a circle, joined when their partial
/// correlation given all other variables is significant after Holm adjustment over all pairs.
///
/// Edge width is proportional to the absolute partial correlation; blue edges are positive and
/// red negative, labelled with the value. Under multivariate normality a missing edge means
/// conditional independence, so the graph separates direct from indirect association.
/// @param columns Variables (equal lengths, more observations than variables).
/// @param names Variable names (empty: "X1", …).
/// @param alpha Family-wise level for the Holm-adjusted partial-correlation tests.
/// @return The plot.
/// @throws std::invalid_argument As plot_correlation_matrix(), or for no more observations than
///         variables or alpha outside (0, 1).
/// @par Example
/// @code
/// const auto p = dm::stats::plot_partial_correlation_network({{1, 2, 3, 4, 5, 6}, {2, 1, 4, 3, 6, 5}, {1, 1, 2, 3, 5, 8}});
/// std::println("{}", p.title_text()); // Partial-correlation network
/// @endcode
/// @par References
/// - J. Whittaker (1990). *Graphical Models in Applied Multivariate Statistics*. Wiley, chapter 5.
/// - S. Epskamp, D. Borsboom and E. I. Fried (2018). "Estimating psychological networks and their
///   accuracy: a tutorial paper". *Behavior Research Methods* 50(1), 195-212.
///   doi:10.3758/s13428-017-0862-1
/// @see partial_correlation_matrix(), plot_correlation_matrix()
[[nodiscard]] graphics::RPlot plot_partial_correlation_network(const std::vector<std::vector<double>>& columns,
                                                               const std::vector<std::string>& names = {},
                                                               double alpha = 0.05);

/// @brief Distance-correlation matrix: the lower triangle shows the distance correlation of each
/// pair and the upper triangle the absolute Pearson correlation, on the same 0 to 1 scale.
///
/// A pair with a large distance correlation but a small Pearson correlation is dependent in a
/// nonlinear way. Cells whose distance-covariance t-test (energy::dcorT.test) is significant
/// after Holm adjustment carry an asterisk.
/// @param columns Variables (equal lengths, at least 4 observations).
/// @param names Variable names (empty: "X1", …).
/// @param alpha Family-wise level of the asterisks.
/// @return The plot.
/// @throws std::invalid_argument As plot_correlation_matrix().
/// @par Example
/// @code
/// const auto p = dm::stats::plot_distance_correlation_matrix({{1, 2, 3, 4, 5}, {4, 1, 0, 1, 4}});
/// std::println("{}", p.title_text()); // Distance correlation
/// @endcode
/// @par References
/// - G. J. Székely, M. L. Rizzo and N. K. Bakirov (2007). "Measuring and testing dependence by
///   correlation of distances". *Annals of Statistics* 35(6), 2769-2794. doi:10.1214/009053607000000505
/// - G. J. Székely and M. L. Rizzo (2013). "The distance correlation t-test of independence in
///   high dimension". *Journal of Multivariate Analysis* 117, 193-213. doi:10.1016/j.jmva.2013.02.012
/// @see distance_correlation()
[[nodiscard]] graphics::RPlot plot_distance_correlation_matrix(const std::vector<std::vector<double>>& columns,
                                                               const std::vector<std::string>& names = {},
                                                               double alpha = 0.05);

} // namespace datamunge::stats
