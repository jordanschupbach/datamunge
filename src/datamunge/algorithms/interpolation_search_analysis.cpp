/// @file interpolation_search_analysis.cpp
/// @brief C++ adapters for native interpolation search examples and graphics.
#include <datamunge/algorithms/interpolation_search_analysis.h>

#include <datamunge/algorithms/interpolation_search_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

using Probe = datamunge_algorithms_InterpolationSearchProbe;

/// @brief Copy the requested scalar record while leaving missing-probe validation in C.
const Probe* probe_at(const InterpolationSearchTrace& trace, std::size_t step, Probe& storage) {
  if (step >= trace.probes.size())
    return nullptr;
  const auto& p = trace.probes[step];
  storage       = {
      p.lo,
      p.hi,
      p.position,
      p.low_value,
      p.high_value,
      p.value,
      p.numerator,
      p.denominator,
      p.offset,
      p.flat};
  return &storage;
}

} // namespace

std::vector<int> interpolation_example_values(bool skew) {
  std::vector<int> out(10);
  datamunge_algorithms_interpolation_example_values(skew, out.data());
  return out;
}

std::vector<int> interpolation_adversary(std::size_t n, std::size_t max_elements) {
  int* values = nullptr;
  base::check(datamunge_algorithms_interpolation_adversary(n, max_elements, &values));
  const base::CBuffer<int> owner(values);
  return {values, values + n};
}

graphics::Diagram interpolation_probe_diagram(
    const InterpolationSearchTrace& trace,
    std::size_t                     step) {
  Probe                   probe{};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(
      datamunge_algorithms_interpolation_probe_diagram(probe_at(trace, step, probe), &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot interpolation_secant_plot(
    const std::vector<int>&         values,
    int                             key,
    const InterpolationSearchTrace& trace,
    std::size_t                     step,
    std::size_t                     max_elements) {
  Probe                     probe{};
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_interpolation_secant_plot(
      values.data(), values.size(), key, probe_at(trace, step, probe), max_elements, builder.c()));
  return plot;
}

} // namespace datamunge::algorithms
