/// @file network_plots.cpp
/// @brief Discrete Bayesian network diagrams and marginal plots.

#include <datamunge/bayes/network_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <format>
#include <stdexcept>

namespace datamunge::bayes {

using graphics::RGBA;
using graphics::RPlot;
using namespace stats::plot_detail;

namespace {

std::string state_name(const std::vector<std::vector<std::string>>& state_names, std::size_t node, std::size_t s) {
  return state_names.empty() ? std::to_string(s) : state_names[node][s];
}

void check_states(const DiscreteBayesianNetwork& net, const std::vector<std::vector<std::string>>& state_names,
                  const char* who) {
  if (state_names.empty()) return;
  if (state_names.size() != net.cardinalities().size())
    throw std::invalid_argument(std::string(who) + ": one list of state names per node");
  for (std::size_t j = 0; j < state_names.size(); ++j)
    if (state_names[j].size() != net.cardinalities()[j])
      throw std::invalid_argument(std::string(who) + ": one name per state");
}

std::string assignment_text(const DiscreteAssignments& a, const std::vector<std::string>& names,
                            const std::vector<std::vector<std::string>>& state_names) {
  std::string out;
  for (const auto& [node, s] : a) {
    if (node >= names.size()) throw std::invalid_argument("plot_network_marginals: assignment to an unknown node");
    out += std::format("{}{} = {}", out.empty() ? "" : ", ", names[node], state_name(state_names, node, s));
  }
  return out;
}

} // namespace

graphics::Diagram network_diagram(const DiscreteBayesianNetwork& network, const std::vector<graphics::DiagramPoint>& positions,
                                  const std::vector<std::string>& names,
                                  const std::vector<std::vector<std::string>>& state_names, int digits) {
  const auto& card = network.cardinalities();
  const std::size_t n = card.size();
  if (positions.size() != n || names.size() != n) throw std::invalid_argument("network_diagram: one position and name per node");
  check_states(network, state_names, "network_diagram");
  if (digits < 0 || digits > 6) throw std::invalid_argument("network_diagram: digits must be in [0, 6]");
  const auto& graph = network.graph();
  graphics::Diagram d;
  for (std::size_t v = 0; v < n; ++v) {
    const auto parents = graph.parents(v);
    const auto& table = network.tables()[v];
    std::string header;
    for (std::size_t s = 0; s < card[v]; ++s) header += (s ? "  " : "") + std::format("P(={})", state_name(state_names, v, s));
    std::string text = names[v] + "\n" + header;
    const std::size_t rows = table.size() / card[v];
    for (std::size_t r = 0; r < rows; ++r) {
      // Decode the mixed-radix parent configuration of row r (last parent fastest).
      std::vector<std::size_t> st(parents.size());
      std::size_t rem = r;
      for (std::size_t k = parents.size(); k-- > 0;) st[k] = rem % card[parents[k]], rem /= card[parents[k]];
      std::string line;
      for (std::size_t k = 0; k < parents.size(); ++k)
        line += std::format("{}{}={}", k ? ", " : "", names[parents[k]], state_name(state_names, parents[k], st[k]));
      if (!line.empty()) line += ": ";
      for (std::size_t s = 0; s < card[v]; ++s) line += std::format("{}{:.{}f}", s ? "  " : "", table[r * card[v] + s], digits);
      text += "\n" + line;
    }
    graphics::DiagramNodeStyle style;
    style.width = 4.6;
    style.font_size = 15;
    if (parents.empty()) style.fill = {240, 253, 244};
    d.node(std::to_string(v), positions[v], text, style);
  }
  for (std::size_t v = 0; v < n; ++v)
    for (const auto p : graph.parents(v)) d.edge(std::to_string(p), std::to_string(v));
  return d;
}

RPlot plot_network_marginals(const DiscreteBayesianNetwork& network, const std::vector<std::string>& names,
                             const DiscreteAssignments& evidence, const DiscreteAssignments& intervention,
                             const std::vector<std::vector<std::string>>& state_names) {
  const auto& card = network.cardinalities();
  const std::size_t n = card.size();
  if (names.size() != n) throw std::invalid_argument("plot_network_marginals: one name per node");
  check_states(network, state_names, "plot_network_marginals");
  std::size_t total = 0;
  for (auto c : card) total += c;
  // Rows from the top: node 0's states first. Row index counts down from total - 1.
  std::vector<double> y0, y1, prior, post;
  std::vector<std::string> labels(total);
  std::size_t row = total;
  for (std::size_t v = 0; v < n; ++v) {
    const auto a = network.marginal(v);
    const auto b = network.marginal(v, evidence, intervention);
    for (std::size_t s = 0; s < card[v]; ++s) {
      --row;
      const double y = static_cast<double>(row);
      labels[row] = std::format("{} = {}", names[v], state_name(state_names, v, s));
      y0.push_back(y + 0.18), prior.push_back(a[s]);
      y1.push_back(y - 0.18), post.push_back(b[s]);
    }
  }
  auto p = RPlot::create();
  const std::vector<double> zero0(y0.size(), 0.0);
  p.segments(zero0, y0, prior, y0, RGBA{156, 163, 175}, 9.0).segments(zero0, y1, post, y1, kBlue, 9.0);
  for (std::size_t k = 0; k < post.size(); ++k)
    p.text(post[k] + 0.03, y1[k], std::format("{:.2f}", post[k]), kInk, 11);
  // Separators between nodes.
  row = total;
  for (std::size_t v = 0; v + 1 < n; ++v) {
    row -= card[v];
    p.abline_h(static_cast<double>(row) - 0.5, kLight, 1.0);
  }
  p.y_tick_labels(labels);
  std::string what;
  if (!evidence.empty()) what = "given " + assignment_text(evidence, names, state_names);
  if (!intervention.empty())
    what += (what.empty() ? "" : "; ") + std::string("setting ") + assignment_text(intervention, names, state_names);
  if (what.empty()) what = "no evidence";
  p.title("Marginal distributions")
      .subtitle(std::format("grey: no evidence; blue: {}", what))
      .x_label("Probability")
      .y_label("")
      .x_limits(0, 1.12)
      .y_limits(-0.7, static_cast<double>(total) + 0.2);
  return p;
}

} // namespace datamunge::bayes
