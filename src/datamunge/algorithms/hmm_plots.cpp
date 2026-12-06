/// @file hmm_plots.cpp
/// @brief C++ adapters for native HMM diagrams and decoding plot panels.
#include <datamunge/algorithms/hmm_plots.h>

#include <datamunge/algorithms/hmm_plots.hpp>
#include <format>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {

graphics::Diagram hmm_state_diagram(
    const std::vector<std::vector<double>>& transition,
    const std::vector<std::string>&         names,
    const std::vector<std::string>&         emission,
    const std::vector<double>&              initial,
    double                                  min_probability) {
  const auto                        rows = graphics::detail::rows(transition);
  const graphics::detail::TextArray name_views(names), emission_views(emission);
  datamunge_plot_Diagram*           diagram = nullptr;
  base::check(datamunge_algorithms_hmm_state_diagram(
      rows.data(),
      rows.size(),
      {name_views.data(), name_views.size()},
      {emission_views.data(), emission_views.size()},
      datamunge_cvec_f64_of(initial.data(), initial.size()),
      min_probability,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RLayout plot_hmm_decoding(
    const std::vector<double>&              observations,
    const std::vector<std::vector<double>>& posterior,
    const std::vector<std::size_t>&         path,
    const std::vector<std::string>&         names,
    const std::vector<std::size_t>&         truth) {
  const auto                        rows = graphics::detail::rows(posterior);
  const graphics::detail::TextArray name_views(names);
  auto                              top    = graphics::RPlot::create();
  auto                              bottom = graphics::RPlot::create();
  graphics::detail::Builder         top_builder(top), bottom_builder(bottom);
  base::check(datamunge_algorithms_plot_hmm_decoding(
      datamunge_cvec_f64_of(observations.data(), observations.size()),
      rows.data(),
      rows.size(),
      datamunge_cvec_sz_of(path.data(), path.size()),
      {name_views.data(), name_views.size()},
      datamunge_cvec_sz_of(truth.data(), truth.size()),
      top_builder.c(),
      bottom_builder.c()));
  return graphics::RLayout::create(2, 1).add(top).add(bottom);
}

graphics::Diagram hmm_trellis_diagram(
    const std::vector<std::vector<double>>&      scores,
    const std::vector<std::vector<std::size_t>>& predecessor,
    const std::vector<std::size_t>&              path,
    const std::vector<std::string>&              names,
    const std::vector<std::string>&              observations,
    int                                          digits) {
  const auto                     rows = graphics::detail::rows(scores);
  std::vector<datamunge_cvec_sz> pred;
  pred.reserve(predecessor.size());
  for (const auto& row : predecessor)
    pred.push_back(datamunge_cvec_sz_of(row.data(), row.size()));
  const graphics::detail::TextArray name_views(names), observation_views(observations);
  datamunge_plot_Diagram*           diagram = nullptr;
  const auto                        status  = datamunge_algorithms_hmm_trellis_diagram(
      rows.data(),
      rows.size(),
      pred.data(),
      pred.size(),
      datamunge_cvec_sz_of(path.data(), path.size()),
      {name_views.data(), name_views.size()},
      {observation_views.data(), observation_views.size()},
      digits,
      &diagram);
  if (digits < 0 && status == DATAMUNGE_DOMAIN_ERROR)
    static_cast<void>(std::format("{:.{}f}", 0.0, digits)); // Keep the legacy format_error.
  base::check(status);
  return graphics::DiagramAccess::adopt(diagram);
}
} // namespace datamunge::algorithms
