/// @file synthetic_control_plots.cpp
/// @brief Synthetic-control paths, gaps, weights and placebos (C++ wrapper over
///        synthetic_control_plots.h).

#include <datamunge/causal/synthetic_control_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/synthetic_control_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Helpers private to this file.
namespace {

/// @brief Borrowed C view of a fit for the plot (read only). The C fit has one period count for
///        the synthetic path and the gap: when they differ, a size that is not @p T is chosen so
///        the C size check fails as the C++ one did.
datamunge_causal_SyntheticControlFit view(const SyntheticControlFit& f, std::size_t T) noexcept {
  datamunge_causal_SyntheticControlFit c{};
  c.weights = const_cast<double*>(f.weights.data());
  c.donor_count = f.weights.size();
  c.synthetic = const_cast<double*>(f.synthetic.data());
  c.gap = const_cast<double*>(f.gap.data());
  c.period_count = f.synthetic.size() != T ? f.synthetic.size() : f.gap.size();
  c.pre_rmspe = f.pre_rmspe;
  c.post_rmspe = f.post_rmspe;
  c.rmspe_ratio = f.rmspe_ratio;
  c.predictor_loss = f.predictor_loss;
  c.fit_mspe = f.fit_mspe;
  return c;
}

} // namespace

RLayout plot_synthetic_control(const SyntheticControlData& data, const SyntheticControlPlacebos& result,
                               const std::vector<std::string>& donor_names, const std::vector<double>& periods) {
  const std::size_t T = data.treated_outcome.size();
  std::vector<datamunge_causal_SyntheticControlFit> placebos;
  placebos.reserve(result.placebos.size());
  for (const auto& p : result.placebos) {
    auto c = view(p, T);
    c.period_count = p.gap.size(); // only the gap of a placebo is drawn
    placebos.push_back(c);
  }
  datamunge_causal_SyntheticControlPlacebos c{};
  c.treated = view(result.treated, T);
  c.placebos = placebos.data();
  c.placebo_count = placebos.size();
  c.included = const_cast<std::size_t*>(result.included.data());
  c.included_count = result.included.size();
  c.p_value = result.p_value;
  const graphics::detail::TextArray names(donor_names);
  auto paths = RPlot::create();
  auto gap = RPlot::create();
  auto weights = RPlot::create();
  auto plac = RPlot::create();
  {
    graphics::detail::Builder pb(paths), gb(gap), wb(weights), lb(plac);
    base::check(datamunge_causal_plot_synthetic_control(pb.c(), gb.c(), wb.c(), lb.c(), data.treated_outcome.data(), T,
                                                        data.treatment_period, &c, names.data(), names.size(),
                                                        periods.data(), periods.size()));
  }
  auto layout = RLayout::create(2, 2);
  layout.add(paths).add(gap).add(weights).add(plac).size(1200, 820).fit_panels();
  return layout;
}

} // namespace datamunge::causal
