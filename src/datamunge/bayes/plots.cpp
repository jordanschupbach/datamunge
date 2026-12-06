/// @file plots.cpp
/// @brief C++ view and layout adapters for native Bayesian diagnostics and posterior figures.

#include <datamunge/bayes/plots.hpp>
#include <datamunge/bayes/plots.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <deque>
#include <stdexcept>

namespace datamunge::bayes {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Keeps backing views and plot destinations alive through their native calls.
namespace {

/// @brief One native descriptor per parameter and an owned array of borrowed row views per descriptor.
class ChainViews {
 public:
  /// @brief Adapts chain rows without copying their samples.
  explicit ChainViews(const std::vector<ChainDraws>& parameters) {
    rows_.reserve(parameters.size());
    views_.reserve(parameters.size());
    for (const auto& chains : parameters) {
      rows_.push_back(graphics::detail::rows(chains));
      views_.push_back({rows_.back().data(), rows_.back().size()});
    }
  }

  /// @brief The native descriptors. @return A pointer valid for the lifetime of the adapter.
  const datamunge_bayes_PlotChains* data() const noexcept { return views_.data(); }

 private:
  std::vector<std::vector<datamunge_cvec_f64>> rows_; ///< Owns the row view arrays.
  std::vector<datamunge_bayes_PlotChains> views_;     ///< Points into the row view arrays.
};

/// @brief Owns C++ plots and the stable C builders that target them.
class Panels {
 public:
  /// @brief Creates empty plot destinations for the native layers.
  explicit Panels(std::size_t count) : plots_(count, RPlot::create()) {
    views_.reserve(count);
    for (auto& plot : plots_) views_.push_back(*builders_.emplace_back(plot).c());
  }

  /// @brief The native builders. @return Array of destinations in layout order.
  datamunge_plot_PlotBuilder* data() noexcept { return views_.data(); }

  /// @brief Builds and fits the C++ layout. @return The arranged figure.
  RLayout layout(std::size_t rows, std::size_t cols, std::size_t width, std::size_t height) const {
    auto layout = RLayout::create(rows, cols);
    for (const auto& plot : plots_) layout.add(plot);
    layout.size(width, height).fit_panels();
    return layout;
  }

 private:
  std::vector<RPlot> plots_;                      ///< Plot storage.
  std::deque<graphics::detail::Builder> builders_; ///< Stable backing objects for the native builders.
  std::vector<datamunge_plot_PlotBuilder> views_;   ///< Array passed to native builders.
};

/// @brief Borrows one integer diagnostic series from its C++ result.
datamunge_bayes_PlotIntRow int_row(const std::vector<int>& values) { return {values.data(), values.size()}; }

} // namespace

std::vector<std::vector<double>> pool_chains(const std::vector<ChainDraws>& parameters) {
  std::vector<std::vector<double>> out;
  out.reserve(parameters.size());
  for (const auto& chains : parameters) {
    const auto rows = graphics::detail::rows(chains);
    std::size_t n = 0;
    for (const auto& row : rows) {
      if (row.size > std::vector<double>().max_size() - n) throw std::length_error("pool_chains: too many draws");
      n += row.size;
    }
    auto& pooled = out.emplace_back(n);
    base::check(datamunge_bayes_pool_plot_chains({rows.data(), rows.size()}, pooled.data(), pooled.size()));
  }
  return out;
}

std::vector<int> divergent_flags(const std::vector<NUTSResult>& run) {
  std::vector<datamunge_bayes_PlotIntRow> rows;
  rows.reserve(run.size());
  std::size_t n = 0;
  for (const auto& chain : run) {
    if (chain.divergent.size() > std::vector<int>().max_size() - n) throw std::length_error("divergent_flags: too many draws");
    n += chain.divergent.size();
    rows.push_back(int_row(chain.divergent));
  }
  std::vector<int> out(n);
  base::check(datamunge_bayes_pool_divergent(rows.data(), rows.size(), out.data(), out.size()));
  return out;
}

RLayout plot_trace(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names, std::size_t warmup) {
  const ChainViews views(parameters);
  const graphics::detail::TextArray labels(names);
  Panels panels(parameters.size());
  base::check(datamunge_bayes_plot_trace(panels.data(), views.data(), parameters.size(), labels.data(), labels.size(), warmup));
  return panels.layout(parameters.size(), 1, 1100, 300 * parameters.size() + 80);
}

RLayout plot_trace(const std::vector<NUTSResult>& run, const std::vector<std::size_t>& indices,
                   const std::vector<std::string>& names, bool include_warmup) {
  if (run.empty()) throw std::invalid_argument("plot_trace: no chains");
  const std::size_t warmup = include_warmup ? run[0].warmup_samples.size() : 0;
  if (include_warmup && warmup == 0) throw std::invalid_argument("plot_trace: the chains have no warmup draws");
  std::vector<ChainDraws> parameters;
  parameters.reserve(indices.size());
  std::vector<std::vector<datamunge_cvec_f64>> retained, warm;
  if (!indices.empty()) {
    retained.reserve(run.size());
    warm.reserve(run.size());
    for (const auto& chain : run) {
      retained.push_back(graphics::detail::rows(chain.samples));
      warm.push_back(include_warmup ? graphics::detail::rows(chain.warmup_samples) : std::vector<datamunge_cvec_f64>{});
    }
  }
  for (std::size_t index : indices) {
    auto& chains = parameters.emplace_back();
    chains.reserve(run.size());
    for (std::size_t c = 0; c < run.size(); ++c) {
      if (warm[c].size() != warmup) throw std::invalid_argument("plot_trace: chains differ in warmup length");
      if (retained[c].size() > std::vector<double>().max_size() - warmup)
        throw std::length_error("plot_trace: too many draws");
      auto& values = chains.emplace_back(warmup + retained[c].size());
      base::check(datamunge_bayes_extract_trace(warm[c].data(), warmup, retained[c].data(), retained[c].size(), index,
          values.data(), values.size()));
    }
  }
  return plot_trace(parameters, names, warmup);
}

RLayout plot_rank(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names, std::size_t bins) {
  const ChainViews views(parameters);
  const graphics::detail::TextArray labels(names);
  Panels panels(parameters.size());
  base::check(datamunge_bayes_plot_rank(panels.data(), views.data(), parameters.size(), labels.data(), labels.size(), bins));
  return panels.layout(parameters.size(), 1, 1000, 300 * parameters.size() + 80);
}

RPlot plot_posterior(const std::vector<double>& draws, const std::string& name, const PosteriorPlotOptions& options) {
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  const datamunge_bayes_PosteriorPlotOptions native{options.mass, options.hdi, options.median, options.rope.has_value(),
      options.rope ? (*options.rope)[0] : 0, options.rope ? (*options.rope)[1] : 0, options.reference, options.bins};
  base::check(datamunge_bayes_plot_posterior(builder.c(), base::cview(draws), base::text(name), native));
  return plot;
}

RPlot plot_posterior_intervals(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                               bool ridgeline, double reference) {
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  const auto rows = graphics::detail::rows(draws);
  const graphics::detail::TextArray labels(names);
  base::check(datamunge_bayes_plot_posterior_intervals(builder.c(), rows.data(), rows.size(), labels.data(),
      labels.size(), ridgeline, reference));
  return plot;
}

RLayout plot_pairs(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                   const std::vector<int>& divergent) {
  const auto k = draws.size();
  if (k < 2 || names.size() != k)
    throw std::invalid_argument("plot_pairs: need at least 2 parameters, each named");
  if (k > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 260)
    throw std::length_error("plot_pairs: too many parameters");
  const auto rows = graphics::detail::rows(draws);
  const graphics::detail::TextArray labels(names);
  Panels panels(k * k);
  base::check(datamunge_bayes_plot_pairs(panels.data(), k * k, rows.data(), rows.size(),
      labels.data(), labels.size(), divergent.data(), divergent.size()));
  const auto side = std::max<std::size_t>(260, 1300 / k) * k;
  return panels.layout(k, k, side, side);
}

RPlot plot_parallel(const std::vector<std::vector<double>>& draws, const std::vector<std::string>& names,
                    const std::vector<int>& divergent, bool standardize, std::size_t max_lines) {
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  const auto rows = graphics::detail::rows(draws);
  const graphics::detail::TextArray labels(names);
  base::check(datamunge_bayes_plot_parallel(builder.c(), rows.data(), rows.size(), labels.data(), labels.size(),
      divergent.data(), divergent.size(), standardize, max_lines));
  return plot;
}

RLayout plot_chain_autocorrelation(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names,
                                   std::size_t max_lag) {
  const ChainViews views(parameters);
  const graphics::detail::TextArray labels(names);
  Panels panels(parameters.size());
  base::check(datamunge_bayes_plot_chain_autocorrelation(panels.data(), views.data(), parameters.size(), labels.data(),
      labels.size(), max_lag));
  return panels.layout(parameters.size(), 1, 1000, 280 * parameters.size() + 80);
}

RLayout plot_ess(const ChainDraws& chains, const std::string& name, std::size_t intervals) {
  const auto rows = graphics::detail::rows(chains);
  Panels panels(3);
  base::check(datamunge_bayes_plot_ess(panels.data(), {rows.data(), rows.size()}, base::text(name), intervals));
  return panels.layout(1, 3, 1400, 430);
}

RLayout plot_convergence(const std::vector<ChainDraws>& parameters, const std::vector<std::string>& names) {
  const ChainViews views(parameters);
  const graphics::detail::TextArray labels(names);
  Panels panels(2);
  base::check(datamunge_bayes_plot_convergence(panels.data(), views.data(), parameters.size(), labels.data(), labels.size()));
  return panels.layout(1, 2, 1200, std::max<std::size_t>(360, 34 * parameters.size() + 200));
}

RPlot plot_energy(const std::vector<NUTSResult>& run) {
  std::vector<datamunge_cvec_f64> energies;
  energies.reserve(run.size());
  for (const auto& chain : run) energies.push_back(base::cview(chain.energy));
  auto plot = RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_bayes_plot_energy(builder.c(), energies.data(), energies.size()));
  return plot;
}

RLayout plot_sampler_parameters(const std::vector<NUTSResult>& run, double target_accept) {
  std::vector<datamunge_bayes_SamplerPlotChain> chains;
  chains.reserve(run.size());
  for (const auto& chain : run)
    chains.push_back({base::cview(chain.warmup_step_size), int_row(chain.warmup_tree_depth),
        base::cview(chain.warmup_accept_stat), int_row(chain.tree_depth), base::cview(chain.accept_stat),
        int_row(chain.divergent), chain.samples.size(), chain.final_step_size});
  Panels panels(3);
  base::check(datamunge_bayes_plot_sampler_parameters(panels.data(), chains.data(), chains.size(), target_accept));
  return panels.layout(3, 1, 1100, 900);
}

RLayout plot_prior_posterior(const std::vector<std::vector<double>>& prior,
                             const std::vector<std::vector<double>>& posterior, const std::vector<std::string>& names) {
  if (prior.empty() || prior.size() != posterior.size() || names.size() != prior.size())
    throw std::invalid_argument("plot_prior_posterior: need prior and posterior draws and a name per parameter");
  auto layout = RLayout::create(1, prior.size());
  for (std::size_t k = 0; k < prior.size(); ++k) {
    auto plot = RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_bayes_plot_prior_posterior_panel(builder.c(), base::cview(prior[k]), base::cview(posterior[k]),
        base::text(names[k]), k == 0));
    layout.add(plot);
  }
  layout.size(std::max(500, 360 * static_cast<int>(prior.size())), 420).fit_panels();
  return layout;
}

} // namespace datamunge::bayes
