#pragma once
/// @file bart_plots.hpp
/// @brief Diagnostic and interpretation figures for Bayesian additive regression trees.

#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/bart.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief BART diagnostics: the posterior of the residual SD, the distribution of tree sizes,
/// the variable inclusion proportions, and partial dependence with credible bands.
///
/// - Residual SD: histogram of the retained draws with their mean.
/// - Tree sizes: share of trees with each number of leaves, over all trees and draws. BART's prior
///   keeps trees small; most mass on one or two leaves means each tree is a weak learner.
/// - Variable inclusion: for each predictor, the share of all splitting rules that use it,
///   averaged over draws, with the 2.5% and 97.5% quantiles across draws. A predictor the
///   function does not depend on still gets some splits; compare with 1 / p.
/// - Partial dependence: for a predictor j and value v, the average over the training rows of
///   f(x with x_j = v), computed for every posterior draw; the band is the pointwise 95% interval
///   of these averages. It describes the fitted function averaged over the other predictors, which
///   can hide interactions.
/// @param model Fitted BART model.
/// @param x Training predictors (rows averaged over for partial dependence).
/// @param names One name per predictor.
/// @param dependence Predictors to draw partial dependence for (empty: none).
/// @param grid_points Grid values per partial-dependence predictor, spanning its training range
///        (predictors with at most grid_points distinct values use those values).
/// @return A layout with three panels plus one per partial-dependence predictor.
/// @throws std::invalid_argument If the names do not match the predictors, an index is out of
///         range, or grid_points < 2.
/// @par Example
/// @code
/// const dm::linalg::DenseMatrix<double> x(6, 1, {0, 1, 2, 3, 4, 5});
/// const dm::stats::BART fit(x, {0, 0, 0, 1, 1, 1}, {.num_trees = 3, .warmup = 5, .draws = 10, .min_leaf = 1});
/// std::println("{}", dm::stats::plot_bart(fit, x, {"x"}, {0}).panel_count()); // 4
/// @endcode
/// @par References
/// - H. A. Chipman, E. I. George and R. E. McCulloch (2010). "BART: Bayesian additive regression
///   trees". *Annals of Applied Statistics* 4(1), 266-298. doi:10.1214/09-AOAS285
/// - J. H. Friedman (2001). "Greedy function approximation: a gradient boosting machine".
///   *Annals of Statistics* 29(5), 1189-1232. doi:10.1214/aos/1013203451
/// @see BART::tree_leaf_counts(), BART::variable_split_counts(), BART::posterior_draws()
[[nodiscard]] graphics::RLayout plot_bart(const BART& model, const linalg::DenseMatrix<double>& x,
                                          const std::vector<std::string>& names,
                                          const std::vector<std::size_t>& dependence = {}, std::size_t grid_points = 40);

} // namespace datamunge::stats
