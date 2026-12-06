/// @file inverse_iteration_analysis.cpp
/// @brief C++ fixture and trace adapters for the native inverse-iteration graphics.
#include <datamunge/algorithms/inverse_iteration_analysis.h>

#include <datamunge/algorithms/inverse_iteration_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

/// @brief Borrow one actual normalized iterate for the native diagram.
datamunge_algorithms_InverseTransitionState view(const InverseIterationStep& step) {
  const auto& direction = step.pair.vector;
  return {
      step.iteration,
      datamunge_cvec_f64_of(direction.data(), direction.size()),
      step.pair.value,
      step.residual};
}

/// @brief Read original scalar diagnostics without copying vector histories.
datamunge_algorithms_InverseResidualPoint
residual(const void* context, std::size_t series, std::size_t step) noexcept {
  const auto& traces = *static_cast<const std::vector<InverseIterationTrace>*>(context);
  const auto& point  = traces[series].steps[step];
  return {point.iteration, point.residual};
}

} // namespace

std::vector<std::vector<double>> inverse_iteration_fixture(bool rounded) {
  double values[9];
  datamunge_algorithms_inverse_iteration_fixture(rounded, values);
  return {{values, values + 3}, {values + 3, values + 6}, {values + 6, values + 9}};
}

graphics::Diagram inverse_iteration_diagram(const InverseIterationTrace& trace, std::size_t step) {
  const bool present = step > 0 && step < trace.steps.size();
  const auto before =
      present ? view(trace.steps[step - 1]) : datamunge_algorithms_InverseTransitionState{};
  const auto after =
      present ? view(trace.steps[step]) : datamunge_algorithms_InverseTransitionState{};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_inverse_iteration_diagram(
      present ? &before : nullptr, present ? &after : nullptr, step, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot inverse_iteration_residual_plot(
    const std::vector<InverseIterationTrace>& traces,
    const std::vector<std::string>&           labels,
    double                                    floor,
    std::size_t                               max_points) {
  std::vector<std::size_t> lengths;
  lengths.reserve(traces.size());
  for (const auto& trace : traces)
    lengths.push_back(trace.steps.size());
  const graphics::detail::TextArray native_labels(labels);
  auto                              plot = graphics::RPlot::create();
  graphics::detail::Builder         builder(plot);
  base::check(datamunge_algorithms_inverse_iteration_residual_plot(
      lengths.data(),
      lengths.size(),
      native_labels.data(),
      native_labels.size(),
      floor,
      max_points,
      residual,
      &traces,
      builder.c()));
  return plot;
}

} // namespace datamunge::algorithms
