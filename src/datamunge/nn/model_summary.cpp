/// @file model_summary.cpp
/// @brief Model summary rows and table.

#include <datamunge/nn/model_summary.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/table_figure.hpp>

#include <format>

namespace datamunge::nn {

namespace {
// Thousands separators make parameter counts readable.
std::string grouped(std::int64_t v) {
  std::string s = std::to_string(v < 0 ? -v : v), out;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (i && (s.size() - i) % 3 == 0) out += ',';
    out += s[i];
  }
  return v < 0 ? "-" + out : out;
}
} // namespace

std::vector<ModelSummaryRow> model_summary(const ModelDiagram& diagram) {
  std::vector<ModelSummaryRow> rows;
  for (const auto& node : diagram.nodes())
    if (node.kind != "Parameter" && node.kind != "Operation") rows.push_back({node.label, node.kind, node.shape, node.parameters});
  return rows;
}

graphics::RPlot model_summary_table(const ModelDiagram& diagram, const std::string& title) {
  const auto rows = model_summary(diagram);
  std::int64_t sum = 0;
  std::size_t layers = 0, big = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    sum += rows[i].parameters;
    if (rows[i].kind != "Input" && rows[i].kind != "Output") ++layers;
    if (rows[i].parameters > rows[big].parameters) big = i;
  }
  const std::int64_t total = diagram.parameter_count();
  std::vector<std::vector<std::string>> body;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    std::string shape;
    for (std::size_t k = 0; k < rows[i].shape.size(); ++k) shape += (k ? " × " : "") + (k == 0 ? std::string("N") : std::to_string(rows[i].shape[k]));
    const auto& r = rows[i];
    body.push_back({std::to_string(i), r.name, r.kind, shape.empty() ? "scalar" : shape, grouped(r.parameters),
                    sum > 0 && r.parameters > 0 ? std::format("{:.1f}%", 100.0 * static_cast<double>(r.parameters) / static_cast<double>(sum)) : ""});
  }
  body.push_back({"", "total", "", "", grouped(total), sum > 0 ? "100.0%" : ""});
  std::string sub = std::format("{} layer{}; {} parameters", layers, layers == 1 ? "" : "s", grouped(total));
  if (sum > 0) sub += std::format("; largest: {} ({}%)", rows[big].name, graphics::format_value(100.0 * static_cast<double>(rows[big].parameters) / static_cast<double>(sum), 1));
  if (sum != total) sub += std::format(" (layers list {} because some parameters are shared)", grouped(sum));
  return graphics::table_figure({"#", "layer", "type", "output shape", "parameters", "share"}, body,
                                {.title = title, .subtitle = sub, .right_align = {1, 0, 0, 0, 1, 1}, .highlight_rows = {big}});
}

} // namespace datamunge::nn
