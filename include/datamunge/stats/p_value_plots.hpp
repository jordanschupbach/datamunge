#pragma once
/// @file p_value_plots.hpp
/// @brief Figures for many p-values: the p-value histogram with the estimated null level, sorted
/// p-values against the Benjamini–Hochberg line, and the volcano plot.

#include <datamunge/plot/plot.hpp>

#include <vector>

namespace datamunge::stats {

/// @brief Histogram of p-values on the density scale with the estimated null level
/// \f$\hat\pi_0\f$ drawn as a horizontal line.
///
/// Under the null, p-values are uniform, so true nulls fill the histogram to height
/// \f$\pi_0\f$; a peak near zero is the non-null signal. \f$\hat\pi_0\f$ is Storey's estimate at
/// λ = 0.5 (storey_qvalues()). A histogram that rises towards 1, or has a bump in the middle,
/// signals miscalibrated tests (for example discrete or conservative ones).
/// @param p P-values in [0, 1].
/// @param bins Number of equal-width bins.
/// @return The plot.
/// @throws std::invalid_argument For no p-values, a value outside [0, 1], or zero bins.
/// @par Example
/// @code
/// std::vector<double> p;
/// for (int i = 0; i < 100; ++i) p.push_back((i + 0.5) / 100);
/// std::println("{}", dm::stats::plot_p_value_histogram(p, 10).subtitle_text()); // 100 tests; estimated null fraction 1
/// @endcode
/// @par References
/// - J. D. Storey and R. Tibshirani (2003). "Statistical significance for genomewide studies".
///   *PNAS* 100(16), 9440-9445. doi:10.1073/pnas.1530509100
/// @see storey_qvalues(), plot_p_values()
[[nodiscard]] graphics::RPlot plot_p_value_histogram(const std::vector<double>& p, std::size_t bins = 20);

/// @brief Sorted p-values against their rank on log10 axes with the Benjamini–Hochberg line
/// \f$p=iq/m\f$; the rejected hypotheses (ranks up to the last crossing) are red.
///
/// On log axes the BH line is straight with slope 1; the step-up rule rejects every hypothesis up
/// to the largest rank whose p-value lies on or below the line, even if smaller ranks lie above
/// it.
/// @param p P-values in [0, 1].
/// @param q False discovery rate in (0, 1).
/// @return The plot.
/// @throws std::invalid_argument For no p-values, a value outside [0, 1], or q outside (0, 1).
/// @par Example
/// @code
/// const auto pl = dm::stats::plot_benjamini_hochberg({0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216});
/// std::println("{}", pl.subtitle_text()); // red: 2 of 10 rejected at FDR 0.05; line p = iq/m
/// @endcode
/// @par References
/// - Y. Benjamini and Y. Hochberg (1995). "Controlling the false discovery rate: a practical and
///   powerful approach to multiple testing". *Journal of the Royal Statistical Society B* 57(1),
///   289-300. doi:10.1111/j.2517-6161.1995.tb02031.x
/// @see p_adjust(), plot_p_values()
[[nodiscard]] graphics::RPlot plot_benjamini_hochberg(const std::vector<double>& p, double q = 0.05);

/// @brief Volcano plot: −log10 p against the effect estimate, with Benjamini–Hochberg discoveries
/// whose absolute effect is at least `min_effect` in red.
///
/// The horizontal line is the BH p-value cutoff (the largest rejected p-value); the vertical lines
/// are ±min_effect when it is positive. P-values of 0 are drawn at the top of the plot.
/// @param effect Effect estimate of each test (for example a log fold change).
/// @param p P-value of each test.
/// @param q False discovery rate in (0, 1).
/// @param min_effect Minimum absolute effect to highlight (0: none).
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, invalid p-values, nonfinite effects or q
///         outside (0, 1).
/// @par Example
/// @code
/// const auto pl = dm::stats::plot_volcano({-2, 0.1, 1.5, 0.3}, {1e-6, 0.8, 1e-4, 0.3});
/// std::println("{}", pl.subtitle_text()); // 2 of 4 discoveries at FDR 0.05
/// @endcode
/// @par References
/// - X. Cui and G. A. Churchill (2003). "Statistical tests for differential expression in cDNA
///   microarray experiments". *Genome Biology* 4(4), 210. doi:10.1186/gb-2003-4-4-210
/// @see plot_benjamini_hochberg(), plot_p_values()
[[nodiscard]] graphics::RPlot plot_volcano(const std::vector<double>& effect, const std::vector<double>& p,
                                           double q = 0.05, double min_effect = 0.0);

/// @brief The p-value panel: histogram, Benjamini–Hochberg plot and, when effects are given,
/// the volcano plot.
/// @param p P-values.
/// @param effect Effect estimates (empty: no volcano panel).
/// @param q False discovery rate.
/// @param min_effect Minimum absolute effect for the volcano plot.
/// @return A 1 × 2 or 1 × 3 layout.
/// @throws std::invalid_argument As the panels.
/// @par Example
/// @code
/// std::println("{}", dm::stats::plot_p_values({0.01, 0.2, 0.5, 0.9}).panel_count()); // 2
/// @endcode
/// @see plot_p_value_histogram(), plot_benjamini_hochberg(), plot_volcano()
[[nodiscard]] graphics::RLayout plot_p_values(const std::vector<double>& p, const std::vector<double>& effect = {},
                                              double q = 0.05, double min_effect = 0.0);

} // namespace datamunge::stats
