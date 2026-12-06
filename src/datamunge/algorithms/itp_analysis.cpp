/// @file itp_analysis.cpp
/// @brief C++ trace and scene adapters for the native ITP visualizations.
#include <datamunge/algorithms/itp_analysis.h>

#include <datamunge/algorithms/itp_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

/// @brief Borrow the original history owners for scalar plot queries.
struct Histories {
  const ItpTrace&       itp;
  const BisectionTrace& bisection;
};

/// @brief Read one record without copying a full trace or evaluating either function.
datamunge_algorithms_ItpComparisonPoint
read(const void* context, bool bisection, std::size_t index) noexcept {
  const auto& traces = *static_cast<const Histories*>(context);
  if (bisection) {
    const auto& s = traces.bisection.steps[index];
    return {s.lower, s.upper, s.f_midpoint};
  }
  const auto& s = traces.itp.steps[index];
  return {s.lower, s.upper, s.f_x};
}

} // namespace

graphics::Diagram itp_stage_diagram(const ItpTrace& trace, std::size_t step) {
  datamunge_algorithms_ItpStep native{};
  const bool                   present = step < trace.steps.size();
  if (present) {
    const auto& s = trace.steps[step];
    native        = {
        s.iteration,
        s.projected,
        s.lower,
        s.upper,
        s.f_lower,
        s.f_upper,
        s.midpoint,
        s.interpolated,
        s.delta,
        s.truncated,
        s.projection_radius,
        s.x,
        s.f_x,
        s.radius,
        s.rounding_adjusted};
  }
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_itp_stage_diagram(present ? &native : nullptr, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot itp_bisection_plot(
    const ItpTrace&       itp,
    const BisectionTrace& bisection,
    bool                  residual,
    double                floor,
    std::size_t           max_points) {
  const Histories           traces{itp, bisection};
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_itp_bisection_plot(
      itp.steps.size(),
      itp.run.evaluations,
      bisection.steps.size(),
      bisection.evaluations,
      residual,
      floor,
      max_points,
      read,
      &traces,
      builder.c()));
  return plot;
}

} // namespace datamunge::algorithms
