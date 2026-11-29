#pragma once
/// @file sem_plots.hpp
/// @brief Path diagram of a fitted linear structural equation model.

#include <datamunge/causal/sem.hpp>
#include <datamunge/plot/diagram.hpp>

#include <string>
#include <vector>

namespace datamunge::causal {

/// @brief Draws a fitted linear SEM as a path diagram with its estimates on the paths.
///
/// Each variable is a box at the caller's position. Each structural path parent → child is an
/// arrow labelled with its coefficient; arrows are blue for positive and red for negative
/// effects, and thicker for larger standardized effects. Each endogenous variable has a short
/// disturbance arrow labelled with its residual variance. In the standardized solution,
/// computed from the model-implied covariance \f$\Sigma\f$, a path's coefficient is
/// \f$b\,\sigma_{\text{parent}}/\sigma_{\text{child}}\f$, and the disturbance label is the share of
/// the child's variance the model leaves unexplained, \f$1-R^2\f$.
/// @param sem A fitted model.
/// @param positions One diagram position per variable (diagram units; y increases upwards).
/// @param names One label per variable.
/// @param standardized Whether to show the standardized solution (otherwise the raw
///        coefficients and residual variances).
/// @return The diagram.
/// @throws std::invalid_argument If the numbers of positions or names do not match the model.
/// @par Example
/// @code
/// const dm::causal::DAG g(2, {{0, 1}});
/// dm::linalg::DenseMatrix<double> x(4, 2, {0, 1, 1, 2.9, 2, 5.2, 3, 7.1});
/// const auto sem = dm::causal::fit_linear_sem(g, x);
/// std::println("{}", dm::causal::plot_sem_path(sem, {{0, 0}, {5, 0}}, {"x", "y"}).to_svg().contains("1.00")); // true
/// @endcode
/// @par References
/// - K. A. Bollen (1989). *Structural Equations with Latent Variables*, chapter 4. Wiley.
///   doi:10.1002/9781118619179
/// - S. Wright (1934). "The method of path coefficients". *Annals of Mathematical Statistics*
///   5(3), 161-215. doi:10.1214/aoms/1177732676
/// @see fit_linear_sem(), DAG::diagram()
[[nodiscard]] graphics::Diagram plot_sem_path(const LinearSEM& sem, const std::vector<graphics::DiagramPoint>& positions,
                                              const std::vector<std::string>& names, bool standardized = true);

} // namespace datamunge::causal
