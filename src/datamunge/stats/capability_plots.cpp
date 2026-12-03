/// @file capability_plots.cpp
/// @brief Process-capability histogram and index display (wrapper over capability_plots.h).

#include <datamunge/stats/capability_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/capability_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_process_capability(const std::vector<std::vector<double>>& subgroups, const CapabilityOptions& options,
                                const std::string& x_label, double benchmark) {
  std::vector<double> values;
  std::vector<std::size_t> sizes;
  sizes.reserve(subgroups.size());
  for (const auto& g : subgroups) {
    values.insert(values.end(), g.begin(), g.end());
    sizes.push_back(g.size());
  }
  const datamunge_stats_CapabilityOptions o{options.lsl,
                                            options.usl,
                                            options.target,
                                            static_cast<datamunge_stats_WithinSigma>(options.within),
                                            options.moving_range_span,
                                            options.unbiased_overall ? 1 : 0,
                                            options.confidence};
  auto h = RPlot::create();
  auto ip = RPlot::create();
  {
    graphics::detail::Builder bh(h), bi(ip);
    base::check(datamunge_stats_plot_process_capability(bh.c(), bi.c(), values.data(), sizes.data(), sizes.size(), &o,
                                                        base::text(x_label), benchmark));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(h).add(ip);
  return layout;
}

} // namespace datamunge::stats
