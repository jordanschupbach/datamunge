/// @file acceptance_plots.cpp
/// @brief OC, AOQ, ATI and ASN curves.

#include <datamunge/stats/acceptance_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RLayout plot_acceptance_sampling(const AttributePlan& single, const std::optional<DoublePlan>& dp,
                                 const AcceptancePlotOptions& o) {
  if (o.model == SamplingModel::hypergeometric) throw std::invalid_argument("plot_acceptance_sampling: use the binomial or Poisson model");
  if (o.lot_size < single.n || (dp && o.lot_size < dp->n1 + dp->n2))
    throw std::invalid_argument("plot_acceptance_sampling: lot size smaller than the sample");
  const SamplingOptions so{.model = o.model};
  const bool poisson = o.model == SamplingModel::poisson;
  double pmax = o.max_quality;
  if (!std::isfinite(pmax)) {
    pmax = 1e-4;
    while (pmax < (poisson ? 50.0 : 1.0) &&
           (acceptance_probability(single, pmax, so) > 0.01 || (dp && double_plan_performance(*dp, pmax, 0, so).acceptance > 0.01)))
      pmax *= 1.05;
    if (!poisson) pmax = std::min(pmax, 1.0);
  }
  if (!(pmax > 0)) throw std::invalid_argument("plot_acceptance_sampling: maximum quality must be positive");
  const auto ps = linspace(0.0, pmax, 301);
  const double N = static_cast<double>(o.lot_size);
  std::vector<double> oc1, aoq1, ati1, asn1, oc2, aoq2, ati2, asn2;
  for (double p : ps) {
    const double pa = acceptance_probability(single, p, so);
    oc1.push_back(pa), aoq1.push_back(p * pa * (N - static_cast<double>(single.n)) / N);
    ati1.push_back(static_cast<double>(single.n) + (1 - pa) * (N - static_cast<double>(single.n)));
    asn1.push_back(static_cast<double>(single.n));
    if (dp) {
      const auto d = double_plan_performance(*dp, p, o.lot_size, so);
      oc2.push_back(d.acceptance), aoq2.push_back(d.aoq), ati2.push_back(d.ati), asn2.push_back(d.asn);
    }
  }
  const std::string l1 = std::format("single n={}, c={}", single.n, single.c);
  const std::string l2 = dp ? std::format("double ({},{},{}; {},{})", dp->n1, dp->c1, dp->r1, dp->n2, dp->c2) : "";
  const RGBA c2{220, 38, 38};
  const std::string q = poisson ? "Defects per unit" : "Incoming fraction nonconforming";
  // OC.
  auto oc = RPlot::create();
  oc.lines(ps, oc1, l1, kBlue, 2.2);
  if (dp) oc.lines(ps, oc2, l2, c2, 2.2);
  std::string risk;
  if (std::isfinite(o.aql)) {
    oc.points({o.aql}, {1 - o.producer_risk}, kInk, 7).abline_v(o.aql, kLight, 1.0);
    risk += std::format("P(accept) at AQL {:g}: {:.3f}", o.aql, acceptance_probability(single, o.aql, so));
    if (dp) risk += std::format(" / {:.3f}", double_plan_performance(*dp, o.aql, 0, so).acceptance);
  }
  if (std::isfinite(o.rql)) {
    oc.points({o.rql}, {o.consumer_risk}, kInk, 7).abline_v(o.rql, kLight, 1.0);
    risk += std::format("{}at RQL {:g}: {:.3f}", risk.empty() ? "P(accept) " : "; ", o.rql, acceptance_probability(single, o.rql, so));
    if (dp) risk += std::format(" / {:.3f}", double_plan_performance(*dp, o.rql, 0, so).acceptance);
  }
  oc.title("Operating characteristic").subtitle(risk.empty() ? "probability of accepting the lot" : risk).x_label(q).y_label("P(accept)")
      .x_limits(0, pmax).y_limits(0, 1.05);
  // AOQ.
  auto aq = RPlot::create();
  const auto peak = [&](const std::vector<double>& v) { return static_cast<std::size_t>(std::ranges::max_element(v) - v.begin()); };
  const std::size_t k1 = peak(aoq1);
  aq.lines(ps, aoq1, kBlue, 2.2).abline_h(aoq1[k1], RGBA{37, 99, 235, 0.5}, 1.0);
  std::string sub = std::format("AOQL {:.4f} at p = {:.3f}", aoq1[k1], ps[k1]);
  double top = aoq1[k1];
  if (dp) {
    const std::size_t k2 = peak(aoq2);
    aq.lines(ps, aoq2, c2, 2.2).abline_h(aoq2[k2], RGBA{220, 38, 38, 0.5}, 1.0);
    sub += std::format(" / {:.4f} at {:.3f}", aoq2[k2], ps[k2]);
    top = std::max(top, aoq2[k2]);
  }
  aq.title("Average outgoing quality").subtitle(sub).x_label(q).y_label("AOQ").x_limits(0, pmax).y_limits(0, 1.2 * top);
  // ATI.
  auto at = RPlot::create();
  at.lines(ps, ati1, kBlue, 2.2);
  if (dp) at.lines(ps, ati2, c2, 2.2);
  at.abline_h(N, kLight, 1.0).title("Average total inspection").subtitle(std::format("rejected lots screened; lot size {}", o.lot_size))
      .x_label(q).y_label("Items inspected per lot").x_limits(0, pmax).y_limits(0, 1.08 * N);
  // ASN.
  auto as = RPlot::create();
  as.lines(ps, asn1, kBlue, 2.2);
  double amax = static_cast<double>(single.n);
  std::string asub = std::format("single plan: always {}", single.n);
  if (dp) {
    as.lines(ps, asn2, c2, 2.2);
    const std::size_t k = peak(asn2);
    amax = std::max(amax, asn2[k]);
    asub += std::format("; double: {:.1f} to {:.1f}", *std::ranges::min_element(asn2), asn2[k]);
  }
  as.title("Average sample number").subtitle(asub).x_label(q).y_label("Items sampled per lot").x_limits(0, pmax).y_limits(0, 1.25 * amax);
  auto layout = RLayout::create(2, 2);
  layout.add(oc).add(aq).add(at).add(as);
  return layout;
}

} // namespace datamunge::stats
