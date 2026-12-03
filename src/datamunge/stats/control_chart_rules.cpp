/// @file control_chart_rules.cpp
/// @brief Run rules, T² decomposition and their plots (wrappers over control_chart_rules.h).

#include <datamunge/stats/control_chart_rules.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/control_chart_rules.h>

#include "../plot/detail/builder.hpp"

#include <cstddef>
#include <memory>

namespace datamunge::stats {

static_assert(sizeof(RuleViolation) == sizeof(datamunge_stats_RuleViolation));
static_assert(offsetof(RuleViolation, position) == offsetof(datamunge_stats_RuleViolation, position));
static_assert(offsetof(RuleViolation, rule) == offsetof(datamunge_stats_RuleViolation, rule));
static_assert(sizeof(RunRule) == sizeof(datamunge_stats_RunRule));
static_assert(sizeof(ControlChartPoint) == sizeof(datamunge_stats_ControlChartPoint));

namespace {

const datamunge_stats_ControlChartPoint* c_points(const ControlChart& chart) noexcept {
  return reinterpret_cast<const datamunge_stats_ControlChartPoint*>(chart.points.data());
}

} // namespace

std::vector<RuleViolation> run_rule_violations(const ControlChart& chart, RuleSet rules, double sigma_multiplier) {
  datamunge_stats_RuleViolation* v = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_run_rule_violations(c_points(chart), chart.points.size(),
                                                  static_cast<datamunge_stats_RuleSet>(rules), sigma_multiplier, &v,
                                                  &n));
  const std::unique_ptr<datamunge_stats_RuleViolation, decltype(&datamunge_free)> owned(v, &datamunge_free);
  const auto* first = reinterpret_cast<const RuleViolation*>(v);
  return n ? std::vector<RuleViolation>(first, first + n) : std::vector<RuleViolation>{};
}

graphics::RPlot plot_run_rules(const ControlChart& chart, RuleSet rules, double sigma_multiplier) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_run_rules(b.c(), base::text(chart.title), base::text(chart.statistic),
                                             c_points(chart), chart.points.size(),
                                             static_cast<datamunge_stats_RuleSet>(rules), sigma_multiplier));
  return plot;
}

T2Decomposition t2_decomposition(const std::vector<double>& observation, const std::vector<double>& target,
                                 const linalg::DenseMatrix<double>& covariance, double alpha) {
  T2Decomposition out;
  out.unconditional.resize(target.size());
  out.conditional.resize(target.size());
  datamunge_stats_T2Decomposition s{};
  base::check(datamunge_stats_t2_decomposition(
      observation.data(), observation.size(), target.data(), target.size(),
      datamunge_cmat_f64_of(covariance.data().data(), covariance.rows(), covariance.cols()), alpha, &s,
      out.unconditional.data(), out.conditional.data()));
  out.total = s.total, out.critical = s.critical, out.total_critical = s.total_critical;
  return out;
}

graphics::RPlot plot_t2_decomposition(const T2Decomposition& dec, const std::vector<std::string>& names,
                                      const std::string& title) {
  const datamunge_stats_T2Decomposition s{dec.total, dec.critical, dec.total_critical};
  const graphics::detail::TextArray n(names);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_t2_decomposition(b.c(), &s, dec.unconditional.data(), dec.unconditional.size(),
                                                    dec.conditional.data(), dec.conditional.size(), n.data(),
                                                    n.size(), base::text(title)));
  return plot;
}

} // namespace datamunge::stats
