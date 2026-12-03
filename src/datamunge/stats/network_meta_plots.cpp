/// @file network_meta_plots.cpp
/// @brief Network, league-table and ranking plots (wrappers over the C API in
///        network_meta_plots.h).

#include <datamunge/stats/network_meta_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/network_meta_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {

datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

graphics::RPlot plot_network(const std::vector<NetworkStudy>& studies, const std::vector<std::string>& names) {
  std::vector<datamunge_stats_NetworkStudy> c(studies.size());
  for (std::size_t k = 0; k < studies.size(); ++k)
    c[k] = {studies[k].treatments.data(), studies[k].treatments.size(), nullptr, 0, {nullptr, 0, 0, 0, 0}};
  const graphics::detail::TextArray n(names);
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_network(b.c(), c.data(), c.size(), n.data(), n.size()));
  return result;
}

graphics::RPlot plot_league(const NetworkEstimates& estimates, const std::vector<std::string>& names, bool ratio_scale,
                            bool larger_is_better) {
  const graphics::detail::TextArray n(names);
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_league(b.c(), view(estimates.estimate), view(estimates.lower),
                                          view(estimates.upper), estimates.p_scores.data(),
                                          estimates.p_scores.size(), n.data(), n.size(), ratio_scale,
                                          larger_is_better));
  return result;
}

graphics::RPlot plot_network_ranking(const NetworkRanking& ranking, const std::vector<std::string>& names) {
  const graphics::detail::TextArray n(names);
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_network_ranking(b.c(), view(ranking.cumulative), ranking.sucra.data(),
                                                   ranking.sucra.size(), ranking.draws, n.data(), n.size()));
  return result;
}

} // namespace datamunge::stats
