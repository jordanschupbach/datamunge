#pragma once
/// @file model_summary.hpp
/// @brief A Keras-style model summary (layer, type, output shape, parameters) from a traced
///        model graph, as rows and as a table figure.

#include <datamunge/nn/model_plot.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace datamunge::nn {

/// @brief One displayed layer of a model summary.
struct ModelSummaryRow {
  std::string name;          ///< Layer name ("Input"/"Output" for the graph ends).
  std::string kind;          ///< Layer description, e.g. "Dense / relu".
  Shape shape;               ///< Output shape for the traced example.
  std::int64_t parameters{}; ///< Learned scalars used by this layer.
};

/// @brief The layers of a traced model in graph order, excluding standalone parameter and
///        primitive operation nodes.
/// @param diagram Traced model (from plot_model() or Module::plot()).
/// @return One row per input, layer and output node.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// n::ParameterStore p(1);
/// const auto d = n::plot_model([&](const n::Tensor& x) { return n::dense(p, "linear", x, 3); }, n::zeros({1, 4}));
/// std::println("{}", n::model_summary(d)[1].parameters); // 15
/// @endcode
/// @see model_summary_table()
[[nodiscard]] std::vector<ModelSummaryRow> model_summary(const ModelDiagram& diagram);

/// @brief Draws the model summary as a table: index, layer, type, output shape (leading batch
///        dimension shown as "N"), parameters and their share of the total, with a total row.
///
/// Subtitle: "L layers; P parameters; largest: NAME (S%)". When parameters are shared between
/// layers the total is the deduplicated ModelDiagram::parameter_count() and the subtitle says so.
/// @param diagram Traced model.
/// @param title Table title.
/// @return The table figure (graphics::table_figure()).
/// @par Example
/// @code
/// namespace n = dm::nn;
/// n::ParameterStore p(1);
/// const auto d = n::plot_model([&](const n::Tensor& x) { return n::dense(p, "linear", x, 3); }, n::zeros({1, 4}));
/// std::println("{}", n::model_summary_table(d).subtitle_text()); // 1 layer; 15 parameters; largest: linear (100%)
/// @endcode
/// @par References
/// - F. Chollet et al. Keras: Model.summary(). https://keras.io/api/models/model/
/// @see model_summary(), plot_model(), graphics::table_figure()
[[nodiscard]] graphics::RPlot model_summary_table(const ModelDiagram& diagram, const std::string& title = "Model summary");

} // namespace datamunge::nn
