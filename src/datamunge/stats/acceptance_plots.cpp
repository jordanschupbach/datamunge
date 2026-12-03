/// @file acceptance_plots.cpp
/// @brief OC, AOQ, ATI and ASN curves (wrapper over acceptance_plots.h).

#include <datamunge/stats/acceptance_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/acceptance_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

RLayout plot_acceptance_sampling(const AttributePlan& single, const std::optional<DoublePlan>& dp,
                                 const AcceptancePlotOptions& o) {
  const datamunge_stats_AcceptancePlotOptions co{o.lot_size,      o.aql,         o.producer_risk,
                                                 o.rql,           o.consumer_risk, o.max_quality,
                                                 static_cast<datamunge_stats_SamplingModel>(o.model)};
  datamunge_stats_DoublePlan cdp{};
  if (dp) cdp = {dp->n1, dp->c1, dp->r1, dp->n2, dp->c2};
  auto oc = RPlot::create();
  auto aq = RPlot::create();
  auto at = RPlot::create();
  auto as = RPlot::create();
  {
    graphics::detail::Builder b1(oc), b2(aq), b3(at), b4(as);
    base::check(datamunge_stats_plot_acceptance_sampling(b1.c(), b2.c(), b3.c(), b4.c(), {single.n, single.c},
                                                         dp ? &cdp : nullptr, &co));
  }
  auto layout = RLayout::create(2, 2);
  layout.add(oc).add(aq).add(at).add(as);
  return layout;
}

} // namespace datamunge::stats
