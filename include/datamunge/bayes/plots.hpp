#pragma once
/// @file plots.hpp
/// @brief Figures for Bayesian computation: MCMC trace, rank, autocorrelation, effective sample
/// size, convergence, energy and sampler-parameter plots; posterior densities, intervals, pair
/// and parallel-coordinate plots; and prior-against-posterior plots.
///
/// Draws of one parameter are passed as ChainDraws, one row per chain, so any sampler's output
/// can be drawn; chains_of() extracts them from NUTS runs.
/// Native posterior and diagnostic builders are declared in datamunge/bayes/plots.h.

#include <datamunge/bayes/diagnostics.hpp>
#include <datamunge/bayes/nuts.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::bayes {

/// @brief Draws of one parameter: one row per chain, all of equal length.
using ChainDraws = std::vector<std::vector<double>>;

/// @brief Trace plots: each chain's draws against iteration, one panel per parameter.
///
/// Well-mixed chains look like overlapping stationary noise; a chain stuck in one region, a
/// trend, or long excursions show non-convergence. The first `warmup` iterations of every row are
/// drawn on a shaded background and excluded from the subtitle's R-hat.
/// @param parameters One ChainDraws per parameter.
/// @param names One name per parameter.
/// @param warmup Number of leading warmup iterations in every chain.
/// @return A K × 1 layout.
/// @throws std::invalid_argument If there are no parameters, the names do not match, chains differ
///         in length, or warmup leaves fewer than 4 kept draws.
/// @par Example
/// @code
/// const dm::bayes::ChainDraws a{{0, 1, 0.5, 0.2, 0.9, 0.4}, {0.3, 0.8, 0.1, 0.6, 0.7, 0.2}};
/// std::println("{}", dm::bayes::plot_trace({a}, {"a"}).panel_count()); // 1
/// @endcode
/// @par References
/// - A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari and D. B. Rubin (2013).
///   *Bayesian Data Analysis*, 3rd ed., section 11.4. CRC Press.
/// @see plot_rank(), chains_of()
[[nodiscard]] graphics::RLayout plot_trace(const std::vector<ChainDraws>& parameters,
                                           const std::vector<std::string>& names, std::size_t warmup = 0);

/// @brief Trace plots of NUTS chains, optionally including their warmup iterations.
/// @param run NUTS chains (as from NUTS::sample_chains()).
/// @param indices Parameter indices to draw.
/// @param names One name per index.
/// @param include_warmup Prepend the warmup draws (shaded).
/// @return A K × 1 layout.
/// @throws std::invalid_argument If an index is out of range or the chains have no warmup draws
///         when they are requested.
/// @par Example
/// @code
/// dm::bayes::NUTSResult r;
/// r.samples = {{0.1}, {0.4}, {0.2}, {0.3}};
/// std::println("{}", dm::bayes::plot_trace({r, r}, {0}, {"x"}, false).panel_count()); // 1
/// @endcode
/// @par References
/// - M. D. Hoffman and A. Gelman (2014). "The No-U-Turn Sampler". *Journal of Machine Learning
///   Research* 15, 1593-1623. https://jmlr.org/papers/v15/hoffman14a.html
/// @see plot_trace()
[[nodiscard]] graphics::RLayout plot_trace(const std::vector<NUTSResult>& run, const std::vector<std::size_t>& indices,
                                           const std::vector<std::string>& names, bool include_warmup = true);

/// @brief Rank plots: per parameter, the histogram of each chain's ranks among the pooled draws,
/// drawn as overlaid step lines.
///
/// If the chains sample the same distribution, every chain's ranks are uniform. The dashed line
/// is the expected count per bin and the grey band its central 99% binomial range. A chain whose
/// histogram rises at one end spends too long in that tail. Rank plots are more sensitive than
/// trace plots and recommended instead of them (Vehtari et al. 2021).
/// @param parameters One ChainDraws per parameter.
/// @param names One name per parameter.
/// @param bins Number of rank bins (at least 2).
/// @return A K × 1 layout.
/// @throws std::invalid_argument As plot_trace(), or for fewer than 2 bins.
/// @par Example
/// @code
/// const dm::bayes::ChainDraws a{{0, 1, 0.5, 0.2, 0.9, 0.4}, {0.3, 0.8, 0.1, 0.6, 0.7, 0.2}};
/// std::println("{}", dm::bayes::plot_rank({a}, {"a"}, 3).panel_count()); // 1
/// @endcode
/// @par References
/// - A. Vehtari, A. Gelman, D. Simpson, B. Carpenter and P.-C. Bürkner (2021). "Rank-normalization,
///   folding, and localization: an improved R-hat for assessing convergence of MCMC". *Bayesian
///   Analysis* 16(2), 667-718. doi:10.1214/20-BA1221
/// @see plot_trace(), rank_normalized_rhat()
[[nodiscard]] graphics::RLayout plot_rank(const std::vector<ChainDraws>& parameters,
                                          const std::vector<std::string>& names, std::size_t bins = 20);

/// @brief Options for plot_posterior().
struct PosteriorPlotOptions {
    double mass{0.95};       ///< Credible mass of the interval.
    bool hdi{true};          ///< Highest-density interval (true) or equal-tailed interval.
    bool median{true};       ///< Point estimate: median (true) or mean.
    std::optional<std::array<double, 2>> rope; ///< Region of practical equivalence, if any.
    double reference{std::numeric_limits<double>::quiet_NaN()}; ///< A value to mark (e.g. the truth); NaN for none.
    std::size_t bins{40};    ///< Histogram bins.
};

/// @brief Marginal posterior: histogram and kernel density, the point estimate, a credible
/// interval and, optionally, a region of practical equivalence (ROPE).
///
/// With a ROPE the subtitle reports the posterior probability inside it, the quantity behind
/// Kruschke's decision rule.
/// @param draws Pooled posterior draws (at least 2).
/// @param name Parameter name.
/// @param options Interval, point estimate, ROPE and reference value.
/// @return The plot.
/// @throws std::invalid_argument For fewer than 2 or non-finite draws, a mass outside (0, 1), an
///         empty ROPE or zero bins.
/// @par Example
/// @code
/// const auto p = dm::bayes::plot_posterior({0.1, 0.4, 0.2, 0.9, 0.5, 0.3}, "θ", {.rope = std::array{-0.1, 0.1}});
/// std::println("{}", p.title_text()); // Posterior of θ
/// @endcode
/// @par References
/// - J. K. Kruschke (2018). "Rejecting or accepting parameter values in Bayesian estimation".
///   *Advances in Methods and Practices in Psychological Science* 1(2), 270-280.
///   doi:10.1177/2515245918771304
/// @see highest_density_interval(), plot_posterior_intervals()
[[nodiscard]] graphics::RPlot plot_posterior(const std::vector<double>& draws, const std::string& name,
                                             const PosteriorPlotOptions& options = {});

/// @brief Posterior medians with 50% and 95% equal-tailed intervals for many parameters, or
/// their densities as ridgelines.
/// @param draws Pooled draws, one vector per parameter.
/// @param names One name per parameter (listed from the top).
/// @param ridgeline Draw ridgeline densities instead of intervals.
/// @param reference Vertical reference line (NaN for none).
/// @return The plot.
/// @throws std::invalid_argument If there are no parameters, the names do not match, or a
///         parameter has fewer than 2 draws.
/// @par Example
/// @code
/// const auto p = dm::bayes::plot_posterior_intervals({{0, 1, 2, 3}, {2, 3, 4, 5}}, {"a", "b"});
/// std::println("{}", p.title_text()); // Posterior intervals
/// @endcode
/// @par References
/// - J. Gabry, D. Simpson, A. Vehtari, M. Betancourt and A. Gelman (2019). "Visualization in
///   Bayesian workflow". *Journal of the Royal Statistical Society A* 182(2), 389-402.
///   doi:10.1111/rssa.12378
/// @see plot_posterior()
[[nodiscard]] graphics::RPlot plot_posterior_intervals(const std::vector<std::vector<double>>& draws,
                                                       const std::vector<std::string>& names, bool ridgeline = false,
                                                       double reference = std::numeric_limits<double>::quiet_NaN());

/// @brief Pair plot: pairwise scatter of posterior draws with marginal histograms on the
/// diagonal; draws from divergent transitions are drawn on top in red.
///
/// Divergences that cluster in one region (typically the neck of a funnel) mark where the sampler
/// cannot follow the posterior; divergences scattered like the other draws are usually false
/// positives.
/// Non-divergent draws are thinned evenly to at most 1000 per panel to keep the figure small.
/// @param draws Pooled draws, one vector per parameter (all of the same length).
/// @param names One name per parameter.
/// @param divergent Divergence flag per draw (empty for none).
/// @return A K × K layout.
/// @throws std::invalid_argument If there are fewer than 2 parameters, lengths differ, or the flags
///         do not match.
/// @par Example
/// @code
/// const auto l = dm::bayes::plot_pairs({{0, 1, 2, 3}, {1, 0, 3, 2}}, {"a", "b"}, {0, 0, 1, 0});
/// std::println("{}", l.panel_count()); // 4
/// @endcode
/// @par References
/// - M. Betancourt (2017). "A conceptual introduction to Hamiltonian Monte Carlo".
///   arXiv:1701.02434. https://arxiv.org/abs/1701.02434
/// @see plot_parallel(), divergent_flags()
[[nodiscard]] graphics::RLayout plot_pairs(const std::vector<std::vector<double>>& draws,
                                           const std::vector<std::string>& names,
                                           const std::vector<int>& divergent = {});

/// @brief Parallel-coordinates plot of posterior draws, divergent draws in red on top.
///
/// Each draw is a line across the parameters (standardized to mean 0 and SD 1 when asked).
/// Divergent draws that share a pattern, such as a low value of a scale parameter, point to the
/// geometry the sampler fails on.
/// @param draws Pooled draws, one vector per parameter.
/// @param names One name per parameter.
/// @param divergent Divergence flag per draw (empty for none).
/// @param standardize Standardize each parameter.
/// @param max_lines Largest number of non-divergent draws drawn (evenly thinned).
/// @return The plot.
/// @throws std::invalid_argument As plot_pairs().
/// @par Example
/// @code
/// const auto p = dm::bayes::plot_parallel({{0, 1, 2, 3}, {1, 0, 3, 2}}, {"a", "b"}, {0, 0, 1, 0});
/// std::println("{}", p.subtitle_text()); // 1 of 4 draws divergent (red)
/// @endcode
/// @par References
/// - J. Gabry, D. Simpson, A. Vehtari, M. Betancourt and A. Gelman (2019). "Visualization in
///   Bayesian workflow". *Journal of the Royal Statistical Society A* 182(2), 389-402.
///   doi:10.1111/rssa.12378
/// @see plot_pairs()
[[nodiscard]] graphics::RPlot plot_parallel(const std::vector<std::vector<double>>& draws,
                                            const std::vector<std::string>& names,
                                            const std::vector<int>& divergent = {}, bool standardize = true,
                                            std::size_t max_lines = 400);

/// @brief Autocorrelation of each parameter's draws, one line per chain.
///
/// Slowly decaying autocorrelation means few effective draws; chains that differ suggest some
/// mix worse than others.
/// @param parameters One ChainDraws per parameter.
/// @param names One name per parameter.
/// @param max_lag Largest lag (shorter than the chains).
/// @return A K × 1 layout.
/// @throws std::invalid_argument As plot_trace(), or for a lag not below the chain length.
/// @par Example
/// @code
/// const dm::bayes::ChainDraws a{{0, 1, 0.5, 0.2, 0.9, 0.4}, {0.3, 0.8, 0.1, 0.6, 0.7, 0.2}};
/// std::println("{}", dm::bayes::plot_chain_autocorrelation({a}, {"a"}, 3).panel_count()); // 1
/// @endcode
/// @par References
/// - C. J. Geyer (1992). "Practical Markov chain Monte Carlo". *Statistical Science* 7(4),
///   473-483. doi:10.1214/ss/1177011137
/// @see effective_sample_size()
[[nodiscard]] graphics::RLayout plot_chain_autocorrelation(const std::vector<ChainDraws>& parameters,
                                                           const std::vector<std::string>& names,
                                                           std::size_t max_lag = 30);

/// @brief Effective-sample-size diagnostics of one parameter: local efficiency across the
/// distribution, efficiency for quantiles, and bulk and tail ESS as the number of draws grows.
///
/// The dashed lines mark 400 effective draws, the usual minimum for reliable R-hat and ESS
/// estimates (Vehtari et al. 2021). Local and quantile ESS that drop in one tail show where the
/// sampler is slow; bulk and tail ESS should grow linearly with the draws.
/// @param chains Draws of the parameter (at least 8 per chain).
/// @param name Parameter name.
/// @param intervals Number of quantile intervals for the local panel (at least 2).
/// @return A 1 × 3 layout.
/// @throws std::invalid_argument For invalid chains or fewer than 2 intervals.
/// @par Example
/// @code
/// std::vector<std::vector<double>> c(2);
/// for (int i = 0; i < 40; ++i) c[0].push_back(std::sin(1.7 * i)), c[1].push_back(std::cos(2.3 * i));
/// std::println("{}", dm::bayes::plot_ess(c, "x", 4).panel_count()); // 3
/// @endcode
/// @par References
/// - A. Vehtari, A. Gelman, D. Simpson, B. Carpenter and P.-C. Bürkner (2021). "Rank-normalization,
///   folding, and localization: an improved R-hat for assessing convergence of MCMC". *Bayesian
///   Analysis* 16(2), 667-718. doi:10.1214/20-BA1221
/// @see local_effective_sample_size(), quantile_effective_sample_size(), bulk_tail_effective_sample_size()
[[nodiscard]] graphics::RLayout plot_ess(const ChainDraws& chains, const std::string& name,
                                         std::size_t intervals = 20);

/// @brief Convergence summary across parameters: rank-normalized R-hat, and bulk and tail ESS,
/// with the thresholds 1.01 and 400.
/// @param parameters One ChainDraws per parameter.
/// @param names One name per parameter.
/// @return A 1 × 2 layout.
/// @throws std::invalid_argument As plot_trace().
/// @par Example
/// @code
/// std::vector<std::vector<double>> c(2);
/// for (int i = 0; i < 40; ++i) c[0].push_back(std::sin(1.7 * i)), c[1].push_back(std::cos(2.3 * i));
/// std::println("{}", dm::bayes::plot_convergence({c, c}, {"a", "b"}).panel_count()); // 2
/// @endcode
/// @par References
/// - A. Vehtari, A. Gelman, D. Simpson, B. Carpenter and P.-C. Bürkner (2021). "Rank-normalization,
///   folding, and localization: an improved R-hat for assessing convergence of MCMC". *Bayesian
///   Analysis* 16(2), 667-718. doi:10.1214/20-BA1221
/// @see rank_normalized_rhat(), bulk_tail_effective_sample_size()
[[nodiscard]] graphics::RLayout plot_convergence(const std::vector<ChainDraws>& parameters,
                                                 const std::vector<std::string>& names);

/// @brief Energy plot: densities of the centred Hamiltonian energy and of its changes between
/// iterations, with the E-BFMI of each chain.
///
/// Momentum resampling moves the energy by \f$\Delta E\f$ per iteration. When the \f$\Delta E\f$
/// distribution is much narrower than the marginal energy distribution (E-BFMI below about 0.3),
/// the sampler cannot explore the energy levels of the posterior, typically because of heavy
/// tails or a funnel.
/// @param run NUTS chains with energies.
/// @return The plot.
/// @throws std::invalid_argument If a chain has fewer than 4 energies.
/// @par Example
/// @code
/// dm::bayes::NUTSResult r;
/// r.energy = {1.0, 2.5, 1.7, 3.1, 2.2, 1.4};
/// std::println("{}", dm::bayes::plot_energy({r}).title_text()); // Energy
/// @endcode
/// @par References
/// - M. Betancourt (2016). "Diagnosing suboptimal cotangent disintegrations in Hamiltonian Monte
///   Carlo". arXiv:1604.00695. https://arxiv.org/abs/1604.00695
/// @see energy_bfmi()
[[nodiscard]] graphics::RPlot plot_energy(const std::vector<NUTSResult>& run);

/// @brief Sampler parameters by iteration: step size (with the warmup adaptation), tree depth
/// and acceptance statistic, one colour per chain; divergent iterations are marked in red.
/// @param run NUTS chains.
/// @param target_accept Target acceptance statistic drawn as a dashed line (NaN for none).
/// @return A 3 × 1 layout.
/// @throws std::invalid_argument If the run is empty or a chain lacks the per-draw diagnostics.
/// @par Example
/// @code
/// dm::bayes::NUTSResult r;
/// r.samples = {{0.0}, {1.0}};
/// r.tree_depth = {2, 3}, r.accept_stat = {0.8, 0.9}, r.divergent = {0, 1}, r.final_step_size = 0.5;
/// std::println("{}", dm::bayes::plot_sampler_parameters({r}).panel_count()); // 3
/// @endcode
/// @par References
/// - M. D. Hoffman and A. Gelman (2014). "The No-U-Turn Sampler". *Journal of Machine Learning
///   Research* 15, 1593-1623. https://jmlr.org/papers/v15/hoffman14a.html
/// @see NUTSResult
[[nodiscard]] graphics::RLayout plot_sampler_parameters(const std::vector<NUTSResult>& run,
                                                        double target_accept = 0.8);

/// @brief Prior and posterior densities of each parameter overlaid, from draws of each.
///
/// Shows how much the data moved each parameter; a posterior that looks like its prior means the
/// data say little about that parameter. The subtitle gives the ratio of the posterior to the
/// prior interquartile range (robust for heavy-tailed priors). The horizontal range covers the
/// central 80% of the prior draws and 99% of the posterior draws, so a heavy-tailed prior does
/// not squeeze the posterior; the prior density is scaled by the share of prior draws in view.
/// @param prior Prior draws, one vector per parameter.
/// @param posterior Posterior draws, one vector per parameter.
/// @param names One name per parameter.
/// @return A 1 × K layout.
/// @throws std::invalid_argument If the counts do not match or a sample has fewer than 2 draws.
/// @par Example
/// @code
/// const auto l = dm::bayes::plot_prior_posterior({{-2, 0, 2, 1, -1}}, {{0.1, 0.2, 0.0, 0.3, 0.15}}, {"θ"});
/// std::println("{}", l.panel_count()); // 1
/// @endcode
/// @par References
/// - J. Gabry, D. Simpson, A. Vehtari, M. Betancourt and A. Gelman (2019). "Visualization in
///   Bayesian workflow". *Journal of the Royal Statistical Society A* 182(2), 389-402.
///   doi:10.1111/rssa.12378
/// @see plot_posterior()
[[nodiscard]] graphics::RLayout plot_prior_posterior(const std::vector<std::vector<double>>& prior,
                                                     const std::vector<std::vector<double>>& posterior,
                                                     const std::vector<std::string>& names);

/// @brief Concatenates the chains of each parameter into one vector of draws.
/// @param parameters One ChainDraws per parameter.
/// @return One pooled vector per parameter (chain 1's draws first).
/// @par Example
/// @code
/// const auto p = dm::bayes::pool_chains({{{1, 2}, {3, 4}}});
/// std::println("{}", p[0].size()); // 4
/// @endcode
/// @par References
/// - A. Gelman, J. B. Carlin, H. S. Stern, D. B. Dunson, A. Vehtari and D. B. Rubin (2013).
///   *Bayesian Data Analysis*, 3rd ed., section 11.4. CRC Press.
/// @see chains_of()
[[nodiscard]] std::vector<std::vector<double>> pool_chains(const std::vector<ChainDraws>& parameters);

/// @brief Divergence flags of all post-warmup draws, chain 1 first (matching pool_chains()).
/// @param run NUTS chains.
/// @return One flag per draw.
/// @par Example
/// @code
/// dm::bayes::NUTSResult r;
/// r.divergent = {0, 1};
/// std::println("{}", dm::bayes::divergent_flags({r, r}).size()); // 4
/// @endcode
/// @par References
/// - M. Betancourt (2017). "A conceptual introduction to Hamiltonian Monte Carlo".
///   arXiv:1701.02434. https://arxiv.org/abs/1701.02434
/// @see plot_pairs(), plot_parallel()
[[nodiscard]] std::vector<int> divergent_flags(const std::vector<NUTSResult>& run);

} // namespace datamunge::bayes
