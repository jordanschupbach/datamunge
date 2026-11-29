#pragma once
/// @file source_separation_plots.hpp
/// @brief Plots for blind source separation (ICA and related methods): mixing matrices,
///        separation quality and stacked signal traces.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Draws a mixing (or unmixing) matrix as a diverging heatmap with each entry written in
///        its cell; rows are observed signals and columns are sources.
///
/// The subtitle reads "M signals from K sources; largest |entry| V (ROW, COL)".
/// @param mixing Matrix to draw (signals × sources).
/// @param signal_names Row labels; empty uses "x1", "x2", ….
/// @param source_names Column labels; empty uses "s1", "s2", ….
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If the matrix is empty or a label list has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> A(2, 2, {1, 0.5, -2, 1});
/// std::println("{}", dm::stats::plot_mixing_matrix(A).subtitle_text()); // 2 signals from 2 sources; largest |entry| 2 (x2, s1)
/// @endcode
/// @see separation_matrix(), ICA::mixing_matrix()
[[nodiscard]] graphics::RPlot plot_mixing_matrix(const linalg::DenseMatrix<double>& mixing, const std::vector<std::string>& signal_names = {},
                                                 const std::vector<std::string>& source_names = {}, const std::string& title = "Mixing matrix");

/// @brief Correlations between recovered components (columns of @p recovered) and true sources
///        (columns of @p truth): entry (i, j) is corr(truth_i, recovered_j).
///
/// Perfect separation makes this a signed permutation matrix, whatever the scale and order ICA
/// chose.
/// @param truth True sources, n × k.
/// @param recovered Recovered components, n × m.
/// @return A k × m correlation matrix (0 for a constant column).
/// @throws std::invalid_argument If the row counts differ or there are fewer than two rows.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> S(3, 2, {0, 1, 1, 0, 2, 1}), R(3, 2, {2, 0, 0, -1, 2, -2});
/// const auto C = dm::stats::separation_matrix(S, R);
/// std::println("{:.0f} {:.0f}", C(0, 1), C(1, 0)); // -1 1
/// @endcode
/// @see amari_index(), plot_separation_matrix()
[[nodiscard]] linalg::DenseMatrix<double> separation_matrix(const linalg::DenseMatrix<double>& truth, const linalg::DenseMatrix<double>& recovered);

/// @brief Amari's performance index of a square separation matrix P: 0 for a scaled permutation,
///        up to 1 for complete mixing.
///
/// \f$\frac{1}{2k(k-1)}\Big[\sum_i\Big(\frac{\sum_j|p_{ij}|}{\max_j|p_{ij}|}-1\Big)+\sum_j\Big(\frac{\sum_i|p_{ij}|}{\max_i|p_{ij}|}-1\Big)\Big]\f$.
/// @param P Square matrix with k >= 2.
/// @return The index in [0, 1].
/// @throws std::invalid_argument If P is not square, k < 2, or a row or column is all zero.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> P(2, 2, {1, 1, 0, 1});
/// std::println("{}", dm::stats::amari_index(P)); // 0.5
/// @endcode
/// @par References
/// - S. Amari, A. Cichocki and H. H. Yang (1996). A new learning algorithm for blind signal separation. NIPS 8, 757–763.
/// @see separation_matrix()
[[nodiscard]] double amari_index(const linalg::DenseMatrix<double>& P);

/// @brief Draws separation_matrix() as a heatmap of correlations on a diverging −1…1 scale, with
///        values in the cells; subtitle "Amari index A; matched |r| a, b, …" (the largest |r| in
///        each true-source row).
/// @param truth True sources.
/// @param recovered Recovered components (same count as truth).
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument As separation_matrix() and amari_index().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> S(3, 2, {0, 1, 1, 0, 2, 1}), R(3, 2, {2, 0, 0, -1, 2, -2});
/// std::println("{}", dm::stats::plot_separation_matrix(S, R).subtitle_text()); // Amari index 0; matched |r| 1, 1
/// @endcode
/// @see separation_matrix(), amari_index()
[[nodiscard]] graphics::RPlot plot_separation_matrix(const linalg::DenseMatrix<double>& truth, const linalg::DenseMatrix<double>& recovered,
                                                     const std::string& title = "Separation: corr(source, component)");

/// @brief Draws the columns of @p signals as stacked traces against @p time, each offset by
///        @p spacing times the largest per-trace range, labelled on the y axis.
/// @param time Sample times (one per row).
/// @param signals Signals, n × k.
/// @param names Trace names (k); empty uses "1", "2", ….
/// @param title Plot title.
/// @return The plot.
/// @throws std::invalid_argument If @p time and @p signals differ in length or names has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> X(2, 2, {0, 1, 1, 0});
/// std::println("{}", dm::stats::plot_signal_stack({0, 1}, X).series().size()); // 2
/// @endcode
/// @see plot_source_separation()
[[nodiscard]] graphics::RPlot plot_signal_stack(const std::vector<double>& time, const linalg::DenseMatrix<double>& signals,
                                                const std::vector<std::string>& names = {}, const std::string& title = "Signals");

/// @brief Draws true sources, observed mixtures and recovered components as three stacked-trace
///        panels over the first @p max_samples rows.
///
/// Recovered components are matched to the sources greedily by |correlation| and given the
/// matching source's sign, mean and standard deviation, so the third panel lines up with the first;
/// its subtitle lists the matched |r|. Matching uses all rows. Without sources (empty matrix), the
/// recovered components are drawn standardised and unmatched.
/// @param time Sample times.
/// @param sources True sources (n × k), or an empty matrix.
/// @param mixtures Observed mixtures (n × m).
/// @param recovered Recovered components (n × k).
/// @param max_samples Rows drawn.
/// @return A 1 × 3 (or 1 × 2 without sources) layout.
/// @throws std::invalid_argument If row counts differ or the source and component counts differ.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> S(4, 1, {0, 1, 0, -1}), X(4, 1, {0, 2, 0, -2}), R(4, 1, {0, -3, 0, 3});
/// const auto l = dm::stats::plot_source_separation({0, 1, 2, 3}, S, X, R);
/// std::println("{}", l.panel(2).subtitle_text()); // matched |r|: 1
/// @endcode
/// @see plot_signal_stack(), separation_matrix()
[[nodiscard]] graphics::RLayout plot_source_separation(const std::vector<double>& time, const linalg::DenseMatrix<double>& sources,
                                                       const linalg::DenseMatrix<double>& mixtures, const linalg::DenseMatrix<double>& recovered,
                                                       std::size_t max_samples = 200);

} // namespace datamunge::stats
