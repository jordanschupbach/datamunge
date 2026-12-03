/// @file distribution_fit_plots.cpp
/// @brief Density, QQ, PP and CDF goodness-of-fit panels: wrapper over distribution_fit_plots.h.

#include <datamunge/stats/distribution_fit_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/distribution_fit_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

namespace {

/// Calls one of the law's std::functions; exceptions cross the C layer through base::guard.
template <std::function<double(double)> ContinuousLaw::*F>
datamunge_status call(double x, double* out, void* user) noexcept {
  return base::guard([&] { *out = (static_cast<const ContinuousLaw*>(user)->*F)(x); });
}

} // namespace

RLayout plot_distribution_fit(const std::vector<double>& data, const ContinuousLaw& law, const std::string& name,
                              std::size_t bins) {
  const datamunge_stats_ContinuousLaw c{law.pdf ? &call<&ContinuousLaw::pdf> : nullptr,
                                        law.cdf ? &call<&ContinuousLaw::cdf> : nullptr,
                                        law.quantile ? &call<&ContinuousLaw::quantile> : nullptr,
                                        const_cast<ContinuousLaw*>(&law)};
  RPlot hist = RPlot::create(), qq = RPlot::create(), pp = RPlot::create(), cdf = RPlot::create();
  graphics::detail::Builder bh(hist), bq(qq), bp(pp), bc(cdf);
  datamunge_plot_PlotBuilder* const panels[4] = {bh.c(), bq.c(), bp.c(), bc.c()};
  base::check(datamunge_stats_plot_distribution_fit(panels, data.data(), data.size(), &c,
                                                    datamunge_text{name.data(), name.size()}, bins));
  auto layout = RLayout::create(2, 2);
  layout.add(hist).add(qq).add(pp).add(cdf).size(1100, 820).fit_panels();
  return layout;
}

} // namespace datamunge::stats
