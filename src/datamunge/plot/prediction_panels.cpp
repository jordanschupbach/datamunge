/// @file prediction_panels.cpp
/// @brief C++ row and image views for native prediction panels.
#include <datamunge/plot/prediction_panels.hpp>

#include <datamunge/plot/prediction_panels.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <algorithm>

namespace datamunge::graphics {
/// @brief Adapts the C++ selection enum to the native ranking rules.
namespace {

/// @brief Converts selection modes, retaining input order for unrecognized values.
datamunge_plot_PredictionSelection native_selection(PredictionSelection select) {
  switch (select) {
    case PredictionSelection::MostConfused: return DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED;
    case PredictionSelection::LeastConfident: return DATAMUNGE_PLOT_PREDICTION_LEAST_CONFIDENT;
    case PredictionSelection::First: return DATAMUNGE_PLOT_PREDICTION_FIRST;
  }
  return DATAMUNGE_PLOT_PREDICTION_FIRST;
}

} // namespace

std::vector<std::vector<double>> class_probabilities(const std::vector<std::vector<double>>& logits) {
  const auto inputs = detail::rows(logits);
  std::vector<std::vector<double>> probabilities;
  std::vector<datamunge_vec_f64> outputs;
  probabilities.reserve(logits.size());
  outputs.reserve(logits.size());
  for (const auto& row : logits) {
    auto& storage = probabilities.emplace_back(row.size());
    outputs.push_back(datamunge_vec_f64_of(storage.data(), storage.size()));
  }
  base::check(datamunge_plot_class_probabilities(inputs.data(), inputs.size(), outputs.data()));
  return probabilities;
}

std::vector<std::size_t> top_k_classes(const std::vector<double>& probabilities, std::size_t k) {
  std::vector<std::size_t> indices(std::min(k, probabilities.size()));
  base::check(datamunge_plot_top_k_classes(datamunge_cvec_f64_of(probabilities.data(), probabilities.size()), k, indices.data()));
  return indices;
}

std::vector<std::size_t> select_predictions(const std::vector<std::vector<double>>& probabilities, const std::vector<int>& labels,
                                            std::size_t count, PredictionSelection select) {
  const auto rows = detail::rows(probabilities);
  std::vector<std::size_t> indices(std::min(count, probabilities.size()));
  std::size_t selected = 0;
  base::check(datamunge_plot_select_predictions(rows.data(), rows.size(), labels.data(), labels.size(), count,
      native_selection(select), indices.data(), &selected));
  indices.resize(selected);
  return indices;
}

Diagram plot_top_k_predictions(const std::vector<SheetImage>& images, const std::vector<std::vector<double>>& probabilities,
                               const std::vector<int>& labels, const TopKPanelOptions& options) {
  const auto rows = detail::rows(probabilities);
  std::vector<datamunge_plot_SheetImage> native;
  native.reserve(images.size());
  for (const auto& image : images)
    native.push_back({image.height, image.width, image.channels, image.values.data(), image.values.size(), base::text(image.label)});
  const detail::TextArray names(options.class_names);
  const datamunge_plot_TopKPanelOptions spec{names.data(), names.size(), options.k, options.count, options.columns,
      native_selection(options.select), base::text(options.title), options.low, options.high, options.max_side};
  datamunge_plot_Diagram* out = nullptr;
  base::check(datamunge_plot_top_k_predictions(native.data(), native.size(), rows.data(), rows.size(), labels.data(),
      labels.size(), &spec, &out));
  return DiagramAccess::adopt(out);
}

} // namespace datamunge::graphics
