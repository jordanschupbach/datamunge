/// @file tail_index_plots.cpp
/// @brief Tail-index paths with bands (wrapper over the C API in tail_index_plots.h).

#include <datamunge/stats/tail_index_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tail_index_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

graphics::RPlot plot_tail_index(const std::vector<double>& data, std::size_t k_min, std::size_t k_max,
                                const std::vector<TailIndexMethod>& methods, double confidence, double reference) {
  std::vector<datamunge_stats_TailIndexMethod> m;
  m.reserve(methods.size());
  for (const auto x : methods) m.push_back(static_cast<datamunge_stats_TailIndexMethod>(x));
  auto result = graphics::RPlot::create();
  graphics::detail::Builder b(result);
  base::check(datamunge_stats_plot_tail_index(b.c(), data.data(), data.size(), k_min, k_max, m.data(), m.size(),
                                              confidence, reference));
  return result;
}

} // namespace datamunge::stats
