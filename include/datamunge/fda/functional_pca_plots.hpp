#pragma once
/// @file functional_pca_plots.hpp
/// @brief Plots for functional principal components: modes of variation around the mean, score
///        scatter, and curves reconstructed from leading components.

#include <datamunge/fda/functional_pca.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::fda {

/// @brief Draws each functional component as the mean curve with ±@p multiplier √λ_k φ_k added
///        (Ramsay and Silverman's "+/−" plot), one panel per component.
///
/// Panel k is titled "component k (P% of variance)" when @p explained is given (else
/// "component k") and subtitled "mean ± M·sd: largest change D at t = T".
/// @param grid Grid points.
/// @param mean Mean curve on the grid.
/// @param eigenfunctions Grid points × components.
/// @param eigenvalues Score variances, one per component (nonnegative).
/// @param explained Optional variance fractions per component (empty to omit).
/// @param multiplier Number of score standard deviations added and subtracted.
/// @return A 1 × components layout.
/// @throws std::invalid_argument If sizes disagree, there are no components, or an eigenvalue is negative.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> phi(3, 1, {0.0, 1.0, 0.0});
/// const auto l = dm::fda::plot_fpca_modes({0, 1, 2}, {1, 1, 1}, phi, {4.0}, {1.0});
/// std::println("{}", l.panel(0).subtitle_text()); // mean ± 2·sd: largest change 4 at t = 1
/// @endcode
/// @par References
/// - J. O. Ramsay and B. W. Silverman (2005). Functional Data Analysis, 2nd ed., §8.3. https://doi.org/10.1007/b98888
/// @see functional_pca(), plot_fpca_scores(), plot_fpca_reconstruction()
[[nodiscard]] graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const std::vector<double>& mean,
                                                const linalg::DenseMatrix<double>& eigenfunctions, const std::vector<double>& eigenvalues,
                                                const std::vector<double>& explained = {}, double multiplier = 2.0);

/// @brief plot_fpca_modes() for a FunctionalPCAFit.
/// @param grid Grid used in the fit.
/// @param fit Fitted functional PCA.
/// @param multiplier Score standard deviations.
/// @return A 1 × components layout.
/// @throws std::invalid_argument As plot_fpca_modes().
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(3, 2, {-1, -1, 0, 0, 1, 1});
/// std::println("{}", dm::fda::plot_fpca_modes({0, 2}, dm::fda::functional_pca({0, 2}, x, 1)).panel(0).title_text()); // component 1 (100% of variance)
/// @endcode
/// @see plot_fpca_modes()
[[nodiscard]] graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const FunctionalPCAFit& fit, double multiplier = 2.0);

/// @brief Draws functional PCA scores on two components, labelled by subject.
///
/// The subtitle reads "N subjects; score SD a and b" (sample standard deviations).
/// @param scores Subjects × components.
/// @param labels One label per subject (empty uses 1, 2, …).
/// @param component_x Component on the x axis (0-based).
/// @param component_y Component on the y axis.
/// @return The plot.
/// @throws std::invalid_argument If a component is out of range, there are fewer than two subjects, or labels has the wrong length.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> s(3, 2, {-1, 0, 0, 1, 1, -1});
/// std::println("{}", dm::fda::plot_fpca_scores(s).subtitle_text()); // 3 subjects; score SD 1 and 1
/// @endcode
/// @see plot_fpca_modes()
[[nodiscard]] graphics::RPlot plot_fpca_scores(const linalg::DenseMatrix<double>& scores, const std::vector<std::string>& labels = {},
                                               std::size_t component_x = 0, std::size_t component_y = 1);

/// @brief Draws chosen subjects' observed curves (points) with reconstructions from the mean plus
///        the first k components, for each k in @p levels (lines), one panel per subject.
///
/// Each panel's subtitle lists the root-mean-square error at each level: "RMSE k=1: a; k=2: b".
/// @param grid Grid points.
/// @param curves Subjects × grid points.
/// @param mean Mean curve.
/// @param eigenfunctions Grid points × components.
/// @param scores Subjects × components.
/// @param subjects Subjects (rows) to draw.
/// @param levels Component counts to reconstruct with (each ≤ components).
/// @return A 1 × subjects layout.
/// @throws std::invalid_argument If sizes disagree, a subject or level is out of range, or subjects or levels is empty.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> c(2, 2, {0, 2, 2, 0}), phi(2, 1, {-1, 1}), sc(2, 1, {1, -1});
/// const auto l = dm::fda::plot_fpca_reconstruction({0, 1}, c, {1, 1}, phi, sc, {0}, {0, 1});
/// std::println("{}", l.panel(0).subtitle_text()); // RMSE k=0: 1; k=1: 0
/// @endcode
/// @see plot_fpca_modes()
[[nodiscard]] graphics::RLayout plot_fpca_reconstruction(const std::vector<double>& grid, const linalg::DenseMatrix<double>& curves,
                                                         const std::vector<double>& mean, const linalg::DenseMatrix<double>& eigenfunctions,
                                                         const linalg::DenseMatrix<double>& scores, const std::vector<std::size_t>& subjects,
                                                         const std::vector<std::size_t>& levels);

} // namespace datamunge::fda
