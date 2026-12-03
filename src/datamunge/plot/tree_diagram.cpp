/// @file tree_diagram.cpp
/// @brief Decision-tree diagrams: thin wrappers over the C API (tree_diagram.h).
#include <datamunge/plot/tree_diagram.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/plot/tree_diagram.h>

#include "detail/diagram.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

const std::vector<RGB>& tree_diagram_palette() {
  return class_palette();
}

std::string tree_diagram_number(double value, int significant) {
  char* text = nullptr;
  base::check(datamunge_plot_tree_diagram_number(value, significant, &text));
  return base::take_string(text);
}

Diagram tree_diagram(const std::vector<TreeDiagramNode>& nodes, const TreeDiagramOptions& options) {
  std::size_t labels = 0;
  for (const auto& node : nodes) labels += node.branch_labels.size();
  std::vector<datamunge_text> texts;
  texts.reserve(labels + options.legend.size());
  std::vector<datamunge_plot_TreeDiagramNode> c(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const auto& node   = nodes[i];
    auto&       cn     = c[i];
    cn.heading         = base::text(node.heading);
    cn.detail          = base::text(node.detail);
    cn.children        = node.children.data();
    cn.n_children      = node.children.size();
    cn.branch_labels   = texts.data() + texts.size();
    cn.n_branch_labels = node.branch_labels.size();
    for (const auto& label : node.branch_labels) texts.push_back(base::text(label));
    cn.shares   = node.shares.data();
    cn.n_shares = node.shares.size();
    cn.fill     = {node.fill.r, node.fill.g, node.fill.b, node.fill.alpha};
    cn.border   = {node.border.r, node.border.g, node.border.b, node.border.alpha};
  }
  datamunge_plot_TreeDiagramOptions o = datamunge_plot_TreeDiagramOptions_default();
  o.title    = base::text(options.title);
  o.subtitle = base::text(options.subtitle);
  o.legend   = texts.data() + texts.size();
  o.n_legend = options.legend.size();
  for (const auto& name : options.legend) texts.push_back(base::text(name));
  o.palette    = reinterpret_cast<const datamunge_plot_RGB*>(options.palette.data());
  o.n_palette  = options.palette.size();
  o.font_size  = options.font_size;
  o.node_width = options.node_width;
  o.max_width  = options.max_width;
  o.max_nodes  = options.max_nodes;
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_tree_diagram(c.data(), c.size(), &o, &d));
  return DiagramAccess::adopt(d);
}

} // namespace datamunge::graphics
