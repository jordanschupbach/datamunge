/// @file inference_plots.cpp
/// @brief C++ view and layout adapters for the native Bayesian inference panels.

#include <datamunge/bayes/inference_plots.h>
#include <datamunge/bayes/inference_plots.hpp>

#include "../plot/detail/builder.hpp"
#include "../stats/model_plot_helpers.hpp"

#include <array>
#include <stdexcept>

namespace datamunge::bayes {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Adapts C++ result storage and assigns figures to their original layout cells.
namespace {

/// @brief Number of columns and rows for the standard inference panel grid.
struct PanelGrid {
  std::size_t cols; ///< Column count.
  std::size_t rows; ///< Row count.

  /// @brief Computes the original nearly square arrangement for a positive panel count.
  explicit PanelGrid(std::size_t count) : cols(stats::plot_detail::grid_cols(count)), rows((count + cols - 1) / cols) {}

  /// @brief Applies the standard canvas dimensions and fits the panels.
  void size(RLayout& layout) const { layout.size(420 * cols, 380 * rows + 40).fit_panels(); }
};

/// @brief Returns an optional summary entry or the original NaN placeholder.
double moment(const std::vector<double>& values, std::size_t j) {
  return j < values.size() ? values[j] : stats::plot_detail::kNaN;
}

/// @brief Borrows the subset of an INLA result used by the figures.
struct InlaView {
  std::vector<datamunge_cvec_f64> means;       ///< Mean vectors borrowed from the conditional fits.
  std::vector<datamunge_cmat_f64> covariances; ///< Conditional covariance views.
  datamunge_bayes_INLAResultView fit{};        ///< Native integration and conditional view.

  /// @brief Adapts the conditional row and matrix dimensions without copying their values.
  explicit InlaView(const INLAResult& result) : means(graphics::detail::rows(result.conditional_means)) {
    covariances.reserve(result.conditional_covariances.size());
    for (const auto& c : result.conditional_covariances)
      covariances.push_back(datamunge_cmat_f64_of(c.data().data(), c.rows(), c.cols()));
    fit.theta_dim = result.theta_dim;
    fit.theta_grid = base::cview(result.theta_grid);
    fit.theta_grid_weights = base::cview(result.theta_grid_weights);
    fit.theta_grid_cell_volumes = base::cview(result.theta_grid_cell_volumes);
    fit.theta_log_posterior = base::cview(result.theta_log_posterior);
    fit.conditional_means = means.data();
    fit.conditional_means_size = means.size();
    fit.conditional_covariances = covariances.data();
    fit.conditional_covariances_size = covariances.size();
  }
};

} // namespace

RLayout plot_variational(const AdviResult& fit, const std::vector<std::string>& names,
    const std::vector<std::vector<double>>& reference, std::size_t eval_every) {
  if (fit.draws.size() < 2) throw std::invalid_argument("plot_variational: need at least 2 draws");
  const auto d = fit.draws[0].size();
  if (names.size() != d) throw std::invalid_argument("plot_variational: one name per parameter");
  for (const auto& r : reference)
    if (r.size() != d) throw std::invalid_argument("plot_variational: reference rows must have one value per parameter");
  for (const auto& r : fit.draws)
    if (r.size() != d) throw std::invalid_argument("plot_variational: draw rows must have one value per parameter");

  const PanelGrid grid(d + 1);
  auto layout = RLayout::create(grid.rows, grid.cols);
  auto trace = RPlot::create();
  graphics::detail::Builder builder(trace);
  base::check(datamunge_bayes_plot_variational_elbo(builder.c(), base::cview(fit.elbo_history), fit.iterations,
      fit.converged, fit.elbo, eval_every));
  layout.add(trace);
  const auto draws = graphics::detail::rows(fit.draws), ref = graphics::detail::rows(reference);
  for (std::size_t j = 0; j < d; ++j) {
    auto plot = RPlot::create();
    graphics::detail::Builder marginal(plot);
    base::check(datamunge_bayes_plot_variational_marginal(marginal.c(), draws.data(), draws.size(), ref.data(),
        ref.size(), j, base::text(names[j])));
    layout.add(plot);
  }
  grid.size(layout);
  return layout;
}

RLayout plot_smc(const SmcResult& result, double resample_threshold) {
  std::vector<datamunge_bayes_SmcPlotStage> stages;
  stages.reserve(result.stages.size());
  for (const auto& stage : result.stages)
    stages.push_back({stage.temperature, stage.ess, stage.acceptance_rate, stage.scale, stage.resampled,
        datamunge_cvec_sz_of(stage.ancestors.data(), stage.ancestors.size())});
  auto schedule = RPlot::create(), ess = RPlot::create(), move = RPlot::create(), genealogy = RPlot::create();
  graphics::detail::Builder a(schedule), b(ess), c(move), d(genealogy);
  std::array panels{*a.c(), *b.c(), *c.c(), *d.c()};
  base::check(datamunge_bayes_plot_smc(panels.data(), stages.data(), stages.size(), result.particles.size(),
      result.log_evidence, resample_threshold));
  auto layout = RLayout::create(2, 2);
  layout.add(schedule).add(ess).add(move).add(genealogy).size(1200, 860).fit_panels();
  return layout;
}

RLayout plot_importance_weights(const std::vector<double>& log_ratios, double relative_efficiency) {
  auto weights = RPlot::create(), tail = RPlot::create();
  graphics::detail::Builder a(weights), b(tail);
  base::check(datamunge_bayes_plot_importance_weights(a.c(), b.c(), base::cview(log_ratios), relative_efficiency));
  auto layout = RLayout::create(1, 2);
  layout.add(weights).add(tail).size(1200, 440).fit_panels();
  return layout;
}

RLayout plot_grid_posterior(const GridPosterior& posterior, const std::vector<std::string>& names, double mass) {
  const auto d = posterior.marginal_grid.size();
  if (!d || names.size() != d || posterior.marginal_density.size() != d)
    throw std::invalid_argument("plot_grid_posterior: one name per coordinate");
  if (!(mass > 0 && mass < 1)) throw std::invalid_argument("plot_grid_posterior: mass must be in (0, 1)");
  const bool joint = d >= 2 && !posterior.joint_density.empty();
  const PanelGrid grid(d + joint);
  auto layout = RLayout::create(grid.rows, grid.cols);
  for (std::size_t j = 0; j < d; ++j) {
    auto plot = RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_bayes_plot_grid_marginal(builder.c(), base::cview(posterior.marginal_grid[j]),
        base::cview(posterior.marginal_density[j]), base::text(names[j]), moment(posterior.mean, j), moment(posterior.sd, j), mass));
    layout.add(plot);
  }
  if (joint) {
    const std::array axes{base::cview(posterior.marginal_grid[0]), base::cview(posterior.marginal_grid[1])};
    const std::array marginals{base::cview(posterior.marginal_density[0]), base::cview(posterior.marginal_density[1])};
    const std::array labels{base::text(names[0]), base::text(names[1])};
    const auto density = graphics::detail::rows(posterior.joint_density);
    auto plot = RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_bayes_plot_grid_joint(builder.c(), axes.data(), marginals.data(), density.data(), density.size(),
        labels.data(), base::cview(posterior.mean), posterior.edge_mass));
    layout.add(plot);
  }
  grid.size(layout);
  return layout;
}

RLayout plot_inla(const INLAResult& result, const std::vector<std::string>& theta_names,
    const std::vector<std::size_t>& latent, const std::vector<std::string>& latent_names, double level) {
  const auto d = result.theta_dim, k = result.theta_grid_weights.size();
  if (!d || !k || k > SIZE_MAX / d || result.theta_grid.size() != k * d)
    throw std::invalid_argument("plot_inla: no integration points");
  if (theta_names.size() != d) throw std::invalid_argument("plot_inla: one name per hyperparameter");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_inla: level must be in (0, 1)");
  if (result.conditional_means.size() != k || result.conditional_covariances.size() != k)
    throw std::invalid_argument("plot_inla: conditional fits missing");
  const auto p = result.conditional_means[0].size();
  for (auto j : latent)
    if (j >= p) throw std::invalid_argument("plot_inla: latent index out of range");
  if (!latent_names.empty() && latent_names.size() != (latent.empty() ? p : latent.size()))
    throw std::invalid_argument("plot_inla: one name per shown latent coordinate");
  const InlaView view(result);
  const graphics::detail::TextArray theta(theta_names), labels(latent_names);
  const PanelGrid grid(d + 2);
  auto layout = RLayout::create(grid.rows, grid.cols);
  for (std::size_t j = 0; j < d; ++j) {
    auto plot = RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_bayes_plot_inla_marginal(builder.c(), &view.fit, j, theta.data()[j], result.grid_cell_volume,
        moment(result.theta_mean, j), moment(result.theta_sd, j)));
    layout.add(plot);
  }
  auto points = RPlot::create(), field = RPlot::create();
  graphics::detail::Builder a(points), b(field);
  base::check(datamunge_bayes_plot_inla_points(a.c(), &view.fit, theta.data(), result.grid_skipped_points, result.grid_edge_mass));
  base::check(datamunge_bayes_plot_inla_latent(b.c(), &view.fit, datamunge_cvec_sz_of(latent.data(), latent.size()),
      labels.size() ? labels.data() : nullptr, level));
  layout.add(points).add(field);
  grid.size(layout);
  return layout;
}

} // namespace datamunge::bayes
