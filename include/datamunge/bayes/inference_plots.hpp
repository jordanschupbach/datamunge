#pragma once
/// @file inference_plots.hpp
/// @brief Diagnostic figures for approximate inference algorithms: variational inference,
/// sequential Monte Carlo, importance sampling and grid integration.

#include <datamunge/bayes/advi.hpp>
#include <datamunge/bayes/grid_posterior.hpp>
#include <datamunge/bayes/inla.hpp>
#include <datamunge/bayes/smc.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::bayes {

/// @brief Variational diagnostics: the ELBO trace, and each parameter's variational marginal
/// against a reference sample (MCMC or exact draws).
///
/// The first panel draws the ELBO estimates recorded every `eval_every` iterations; a trace that
/// is still rising when the optimisation stops, or noise as large as the change, shows that the
/// convergence test was not met. The other panels overlay kernel densities of the variational
/// draws (red) and of the reference draws (black); the subtitle gives the ratio of their SDs.
/// Mean-field approximations of correlated posteriors typically give ratios well below 1.
/// @param fit ADVI result (its draws are on the constrained scale).
/// @param names One name per parameter.
/// @param reference Reference draws, one row per draw (empty: ELBO trace and variational
///        densities only).
/// @param eval_every Iterations between ELBO evaluations (AdviOptions::eval_every).
/// @return A layout with the trace and one panel per parameter.
/// @throws std::invalid_argument If the names do not match the parameters, the fit has fewer
///         than 2 draws, or a draw or reference row has the wrong length.
/// @par Example
/// @code
/// dm::bayes::AdviResult fit;
/// fit.elbo_history = {-10, -5, -4.9};
/// fit.draws = {{0.1}, {-0.2}, {0.4}, {0.0}};
/// std::println("{}", dm::bayes::plot_variational(fit, {"θ"}).panel_count()); // 2
/// @endcode
/// @par References
/// - A. Kucukelbir, D. Tran, R. Ranganath, A. Gelman and D. M. Blei (2017). "Automatic
///   differentiation variational inference". *Journal of Machine Learning Research* 18(14), 1-45.
/// - Y. Yao, A. Vehtari, D. Simpson and A. Gelman (2018). "Yes, but did it work?: Evaluating
///   variational inference". *Proceedings of ICML*, PMLR 80, 5581-5590.
/// @see advi()
[[nodiscard]] graphics::RLayout plot_variational(const AdviResult& fit, const std::vector<std::string>& names,
                                                 const std::vector<std::vector<double>>& reference = {},
                                                 std::size_t eval_every = 100);

/// @brief Sequential Monte Carlo diagnostics by stage: the tempering schedule, the effective
/// sample size with resampling events, the move step's acceptance rate and proposal scale, and
/// the particle genealogy.
///
/// The genealogy panel draws parent-to-child links at each stage (grey, thinned) and in blue the
/// ancestry of the final particles; the subtitle reports how many initial particles the final
/// cloud descends from. Few surviving lineages mean the cloud has collapsed onto a small part of
/// the prior, which the move steps must then repair.
/// @param result SMC result.
/// @param resample_threshold ESS fraction that triggers resampling (SmcOptions::resample_threshold).
/// @return A 2 × 2 layout.
/// @throws std::invalid_argument If there are no stages or particles, or a recorded ancestor index
///         is outside the particle population.
/// @par Example
/// @code
/// dm::bayes::SmcResult r;
/// r.particles = {{0.0}, {1.0}};
/// r.stages = {{.temperature = 0.5, .ess = 1.2, .resampled = true, .acceptance_rate = 0.4, .scale = 1, .ancestors = {1, 1}},
///             {.temperature = 1.0, .ess = 1.9, .acceptance_rate = 0.3, .scale = 1}};
/// std::println("{}", dm::bayes::plot_smc(r).panel_count()); // 4
/// @endcode
/// @par References
/// - P. Del Moral, A. Doucet and A. Jasra (2006). "Sequential Monte Carlo samplers". *Journal of
///   the Royal Statistical Society B* 68(3), 411-436. doi:10.1111/j.1467-9868.2006.00553.x
/// - N. Chopin and O. Papaspiliopoulos (2020). *An Introduction to Sequential Monte Carlo*.
///   Springer. doi:10.1007/978-3-030-47845-2
/// @see sequential_monte_carlo()
[[nodiscard]] graphics::RLayout plot_smc(const SmcResult& result, double resample_threshold = 0.5);

/// @brief Importance-weight diagnostics: the normalised raw weights by draw, and the largest
/// weights against the generalized Pareto tail that Pareto smoothing fits to them.
///
/// The left panel shows whether a few draws dominate (the subtitle gives the raw and PSIS
/// effective sample sizes). The right panel plots the M largest weights, relative to the largest,
/// on a log scale against their rank in the tail, with the fitted Pareto quantiles; the shape
/// \f$\hat k\f$ is in the subtitle. Above about 0.7 the weights' variance is effectively infinite
/// and estimates are unreliable.
/// @param log_ratios Log importance ratios (log target − log proposal, any additive constant).
/// @param relative_efficiency Relative efficiency of the draws (1 for independent draws).
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument For fewer than 25 ratios, nonfinite ratios, or nonpositive or
///         nonfinite relative efficiency.
/// @par Example
/// @code
/// std::vector<double> lr;
/// for (int i = 0; i < 100; ++i) lr.push_back(std::sin(i * 1.7));
/// std::println("{}", dm::bayes::plot_importance_weights(lr).panel_count()); // 2
/// @endcode
/// @par References
/// - A. Vehtari, D. Simpson, A. Gelman, Y. Yao and J. Gabry (2024). "Pareto smoothed importance
///   sampling". *Journal of Machine Learning Research* 25(72), 1-58.
/// @see pareto_smoothed_importance_sampling(), ImportanceSampling
[[nodiscard]] graphics::RLayout plot_importance_weights(const std::vector<double>& log_ratios,
                                                        double relative_efficiency = 1.0);

/// @brief Grid posterior: each coordinate's marginal density with its highest-density region,
/// and the joint density of the first two coordinates with 50%, 80% and 95% highest-density
/// regions.
///
/// A highest-density region of mass m is the set of cells with the largest density whose total
/// posterior mass first reaches m; for a multimodal or skewed posterior it differs from the
/// equal-tailed interval. The subtitle of each marginal gives the posterior mean and SD, and of
/// the joint panel the mass in the grid's outer cells (it should be negligible).
/// @param posterior Result of grid_posterior().
/// @param names One name per coordinate.
/// @param mass Mass of the marginal highest-density regions.
/// @return A layout with one panel per coordinate plus the joint panel when there are two or
///         more coordinates.
/// @throws std::invalid_argument If the names do not match, mass is not in (0, 1), or a grid and
///         its density have incompatible dimensions.
/// @par Example
/// @code
/// dm::bayes::GridPosterior g;
/// g.mean = {0.5};
/// g.sd = {0.3};
/// g.marginal_grid = {{0.1, 0.3, 0.5, 0.7, 0.9}};
/// g.marginal_density = {{0.2, 1.0, 2.0, 1.0, 0.8}};
/// std::println("{}", dm::bayes::plot_grid_posterior(g, {"p"}).panel_count()); // 1
/// @endcode
/// @par References
/// - R. J. Hyndman (1996). "Computing and graphing highest density regions". *The American
///   Statistician* 50(2), 120-126. doi:10.1080/00031305.1996.10474359
/// @see grid_posterior()
[[nodiscard]] graphics::RLayout plot_grid_posterior(const GridPosterior& posterior,
                                                    const std::vector<std::string>& names, double mass = 0.95);

/// @brief INLA diagnostics: the marginal posterior of each hyperparameter, the integration
/// points with their log posterior and weights, and selected latent coordinates with mixture
/// credible intervals.
///
/// A hyperparameter's marginal is the retained weight per unit volume at each grid value (one
/// hyperparameter) or a weighted histogram of the grid points (several). The integration-point
/// panel shows where the outer integral was evaluated: for one hyperparameter, the log posterior
/// relative to its maximum at each point, with the normalised weight in the subtitle's range; for
/// several, the first two coordinates, darker for larger weight. A latent coordinate's interval
/// comes from the Gaussian mixture over the grid (quantiles of
/// \f$\sum_k w_k N(\mu_{kj},\Sigma_{k,jj})\f$), not a symmetric mean ± 2 SD.
/// @param result INLA result from the grid strategy.
/// @param theta_names One name per hyperparameter.
/// @param latent Latent indices to show (empty: all).
/// @param latent_names One name per shown latent coordinate (empty: x[j]).
/// @param level Credible level of the latent intervals.
/// @return A layout with one panel per hyperparameter, the integration points and the latent
///         intervals.
/// @throws std::invalid_argument If there are no grid points, the conditional fits are malformed,
///         names do not match, an index is out of range, or level is not in (0, 1).
/// @par Example
/// @code
/// dm::bayes::INLAResult r;
/// r.theta_dim = 1;
/// r.theta_grid = {0.5, 1.0, 1.5};
/// r.theta_grid_weights = {0.25, 0.5, 0.25};
/// r.theta_grid_cell_volumes = {0.5, 0.5, 0.5};
/// r.theta_log_posterior = {-1, 0, -1};
/// r.conditional_means = {{0.0}, {0.1}, {0.2}};
/// r.conditional_covariances.assign(3, dm::linalg::DenseMatrix<double>(1, 1, 1.0));
/// r.latent_mean = {0.1};
/// std::println("{}", dm::bayes::plot_inla(r, {"τ"}).panel_count()); // 3
/// @endcode
/// @par References
/// - H. Rue, S. Martino and N. Chopin (2009). "Approximate Bayesian inference for latent Gaussian
///   models by using integrated nested Laplace approximations". *Journal of the Royal Statistical
///   Society B* 71(2), 319-392. doi:10.1111/j.1467-9868.2008.00700.x
/// @see INLA
[[nodiscard]] graphics::RLayout plot_inla(const INLAResult& result, const std::vector<std::string>& theta_names,
                                          const std::vector<std::size_t>& latent = {},
                                          const std::vector<std::string>& latent_names = {}, double level = 0.95);

} // namespace datamunge::bayes
