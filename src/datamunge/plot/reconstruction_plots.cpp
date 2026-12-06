/// @file reconstruction_plots.cpp
/// @brief C++ row and diagram adapters for native reconstruction plots.
#include <datamunge/plot/reconstruction_plots.hpp>

#include <datamunge/plot/reconstruction_plots.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <algorithm>

namespace datamunge::graphics {
/// @brief Adapts C++ reconstruction selection to the native rules.
namespace {

/// @brief Preserves the original best-and-worst fallback for unrecognized modes.
datamunge_plot_ReconstructionSelection native_selection(ReconstructionSelection select) {
  switch (select) {
    case ReconstructionSelection::First: return DATAMUNGE_PLOT_RECONSTRUCTION_FIRST;
    case ReconstructionSelection::Worst: return DATAMUNGE_PLOT_RECONSTRUCTION_WORST;
    case ReconstructionSelection::Best: return DATAMUNGE_PLOT_RECONSTRUCTION_BEST;
    case ReconstructionSelection::BestAndWorst: return DATAMUNGE_PLOT_RECONSTRUCTION_BEST_AND_WORST;
  }
  return DATAMUNGE_PLOT_RECONSTRUCTION_BEST_AND_WORST;
}

} // namespace

std::vector<double> reconstruction_errors(const std::vector<std::vector<double>>& input,
                                           const std::vector<std::vector<double>>& output) {
  const auto originals = detail::rows(input), reconstructed = detail::rows(output);
  std::vector<double> errors(input.size());
  base::check(datamunge_plot_reconstruction_errors(originals.data(), originals.size(), reconstructed.data(),
      reconstructed.size(), errors.data()));
  return errors;
}

std::vector<std::size_t> select_reconstructions(const std::vector<double>& errors, std::size_t count, ReconstructionSelection select) {
  std::vector<std::size_t> indices(std::min(count, errors.size()));
  base::check(datamunge_plot_select_reconstructions(datamunge_cvec_f64_of(errors.data(), errors.size()), count,
      native_selection(select), indices.data()));
  return indices;
}

Diagram plot_reconstructions(const std::vector<std::vector<double>>& input, const std::vector<std::vector<double>>& output,
                              std::size_t height, std::size_t width, const ReconstructionOptions& options) {
  const auto originals = detail::rows(input), reconstructed = detail::rows(output);
  const detail::TextArray labels(options.labels);
  const datamunge_plot_ReconstructionOptions spec{labels.data(), labels.size(), options.count, native_selection(options.select),
      base::text(options.title), options.low, options.high};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_plot_reconstructions(originals.data(), originals.size(), reconstructed.data(), reconstructed.size(),
      height, width, &spec, &diagram));
  return DiagramAccess::adopt(diagram);
}

} // namespace datamunge::graphics
