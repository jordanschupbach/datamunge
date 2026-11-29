/// @file tree_diagram.cpp
/// @brief Tidy top-down layout and rendering of decision-tree diagrams on graphics::Diagram.
#include <datamunge/plot/tree_diagram.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

/// @brief Layout constants and helpers for tree_diagram().
namespace {
/// @brief Pixels per diagram unit.
constexpr double unit = 60;
/// @brief Interior padding of a node box in pixels.
constexpr double padding = 11;
/// @brief Horizontal gap between neighbouring leaf slots, in diagram units.
constexpr double slot_gap = 0.45;
/// @brief Vertical room between levels for branches and their labels, in diagram units.
constexpr double level_gap = 1.35;

/// @brief Text of a node box: heading, detail and, for a bar, a trailing empty line.
/// @param node Node.
/// @param bar Whether a share bar is drawn.
/// @return Lines.
std::vector<std::string> box_lines(const TreeDiagramNode& node, bool bar) {
  std::vector<std::string> lines{node.heading};
  std::size_t              begin = 0;
  if (!node.detail.empty())
    while (true) {
      const auto end = node.detail.find('\n', begin);
      lines.push_back(node.detail.substr(begin, end - begin));
      if (end == std::string::npos)
        break;
      begin = end + 1;
    }
  if (bar)
    lines.emplace_back();
  return lines;
}

/// @brief Validates shares and reports whether a bar is drawn.
/// @param shares Shares.
/// @return True when nonempty with a positive total.
bool has_bar(const std::vector<double>& shares) {
  double total = 0;
  for (const double s : shares) {
    if (!std::isfinite(s) || s < 0)
      throw std::invalid_argument("tree_diagram: shares must be finite and nonnegative");
    total += s;
  }
  return total > 0;
}
} // namespace

const std::vector<RGB>& tree_diagram_palette() {
  return class_palette();
}

std::string tree_diagram_number(double value, int significant) {
  if (!std::isfinite(value))
    throw std::invalid_argument("tree_diagram_number: value must be finite");
  if (significant < 1)
    throw std::invalid_argument("tree_diagram_number: need at least one significant digit");
  char       buffer[64];
  const auto shortest = std::to_chars(buffer, buffer + sizeof buffer, value);
  std::string exact(buffer, shortest.ptr);
  int         digits = 0;
  bool        leading = true;
  for (const char c : exact) {
    if (c == 'e' || c == 'E')
      break;
    if (c < '0' || c > '9')
      continue;
    if (c != '0')
      leading = false;
    if (!leading)
      ++digits;
  }
  if (digits <= significant)
    return exact == "-0" ? "0" : exact;
  return std::format("{:.{}g}", value, significant);
}

Diagram tree_diagram(const std::vector<TreeDiagramNode>& nodes, const TreeDiagramOptions& options) {
  const std::size_t n = nodes.size();
  if (n == 0)
    throw std::invalid_argument("tree_diagram: no nodes");
  if (options.max_nodes && n > options.max_nodes)
    throw std::length_error("tree_diagram: more nodes than max_nodes");
  if (!(options.font_size > 0) || !std::isfinite(options.font_size) || !(options.node_width > 0) ||
      !std::isfinite(options.node_width) || !(options.max_width > 0))
    throw std::invalid_argument("tree_diagram: sizes must be finite and positive");

  // Structure: each non-root node has exactly one parent and everything is reachable from 0.
  std::vector<std::size_t> parents(n, n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& node = nodes[i];
    if (!node.branch_labels.empty() && node.branch_labels.size() != node.children.size())
      throw std::invalid_argument("tree_diagram: branch_labels must be empty or one per child");
    for (const std::size_t c : node.children) {
      if (c >= n || c == 0 || parents[c] != n)
        throw std::invalid_argument("tree_diagram: children must be distinct non-root nodes");
      parents[c] = i;
    }
  }
  std::vector<std::size_t> depth(n, 0), order;
  std::vector<double>      x(n, 0);
  double                   next_slot = 0;
  std::vector<std::pair<std::size_t, bool>> stack{{0, false}};
  while (!stack.empty()) {
    const auto [i, done] = stack.back();
    stack.pop_back();
    const auto& kids = nodes[i].children;
    if (kids.empty()) {
      x[i] = next_slot++;
      order.push_back(i);
    } else if (done) {
      x[i] = (x[kids.front()] + x[kids.back()]) / 2;
    } else {
      order.push_back(i);
      stack.push_back({i, true});
      for (auto c = kids.rbegin(); c != kids.rend(); ++c) {
        depth[*c] = depth[i] + 1;
        stack.push_back({*c, false});
      }
    }
  }
  if (order.size() != n)
    throw std::invalid_argument("tree_diagram: every node must be reachable from node 0");

  // Box sizes in pixels, chosen so the core never re-wraps the text.
  const double             fs = options.font_size, line_height = fs * 1.3;
  std::vector<bool>        bars(n);
  std::vector<double>      width(n), height(n);
  std::vector<std::string> labels(n);
  double                   widest = options.node_width * unit, tallest = 0;
  for (std::size_t i = 0; i < n; ++i) {
    bars[i]          = has_bar(nodes[i].shares);
    const auto lines = box_lines(nodes[i], bars[i]);
    double     text  = 0;
    for (const auto& line : lines)
      text = std::max(text, Diagram::measure_text(line, fs));
    width[i]  = std::max(options.node_width * unit, std::ceil(text + 2 * padding + 2));
    height[i] = static_cast<double>(lines.size()) * line_height + 2 * padding;
    widest    = std::max(widest, width[i]);
    tallest   = std::max(tallest, height[i]);
    // Joining keeps a final empty line as a trailing newline, which Diagram keeps as a row.
    for (std::size_t k = 0; k < lines.size(); ++k)
      labels[i] += (k ? "\n" : "") + lines[k];
  }
  const double slot  = widest / unit + slot_gap;
  const double level = tallest / unit + level_gap;
  const auto   cx    = [&](std::size_t i) { return x[i] * slot; };
  const auto   cy    = [&](std::size_t i) { return -static_cast<double>(depth[i]) * level; };

  Diagram    picture(unit, options.max_width);
  const auto palette = options.palette.empty() ? tree_diagram_palette() : options.palette;
  const RGB  ink{15, 23, 42}, branch{100, 116, 139};
  const DiagramStroke none{RGB{0, 0, 0, 0}, 1};

  // Title, subtitle and legend above the root.
  const double middle = (next_slot - 1) * slot / 2;
  double       top    = tallest / unit / 2 + 0.45;
  std::vector<std::pair<double, std::string>> header;
  if (!options.legend.empty()) {
    const double swatch = fs * 0.75 / unit, gap = fs * 0.4 / unit, spacing = fs * 1.2 / unit;
    double       total  = 0;
    for (const auto& name : options.legend)
      total += swatch + gap + Diagram::measure_text(name, fs * 0.9) / unit + spacing;
    total -= spacing;
    double pen = middle - total / 2;
    const double y = top + swatch / 2;
    for (std::size_t k = 0; k < options.legend.size(); ++k) {
      const auto& name = options.legend[k];
      picture.polygon({{pen, y - swatch / 2}, {pen + swatch, y - swatch / 2},
                       {pen + swatch, y + swatch / 2}, {pen, y + swatch / 2}},
                      palette[k % palette.size()], none);
      const double w = Diagram::measure_text(name, fs * 0.9) / unit;
      picture.text({pen + swatch + gap + w / 2, y}, name, fs * 0.9, ink);
      pen += swatch + gap + w + spacing;
    }
    top += swatch + 0.35;
  }
  if (!options.subtitle.empty()) {
    picture.text({middle, top + fs * 0.45 / unit}, options.subtitle, fs * 0.9, {71, 85, 105});
    top += fs * 1.25 / unit;
  }
  if (!options.title.empty())
    picture.text({middle, top + fs * 0.6 / unit}, options.title, fs * 1.25, ink);

  // Boxes in depth-first order, then bars on top of them.
  for (const std::size_t i : order) {
    DiagramNodeStyle style;
    style.width     = width[i] / unit;
    style.height    = height[i] / unit;
    style.font_size = fs;
    style.padding   = padding;
    style.fill      = nodes[i].fill;
    style.border    = nodes[i].border;
    style.ink       = ink;
    picture.node(std::to_string(i), {cx(i), cy(i)}, labels[i], style);
    if (!bars[i])
      continue;
    const auto&  shares = nodes[i].shares;
    const double total  = std::accumulate(shares.begin(), shares.end(), 0.0);
    const double lines  = std::round((height[i] - 2 * padding) / line_height);
    const double y      = cy(i) - (lines - 1) / 2 * line_height / unit;
    const double half_h = fs * 0.32 / unit;
    const double left = cx(i) - (width[i] / 2 - padding) / unit;
    const double span = (width[i] - 2 * padding) / unit;
    double       pen  = left;
    for (std::size_t k = 0; k < shares.size(); ++k) {
      if (shares[k] <= 0)
        continue;
      const double w = span * shares[k] / total;
      picture.polygon({{pen, y - half_h}, {pen + w, y - half_h}, {pen + w, y + half_h},
                       {pen, y + half_h}},
                      palette[k % palette.size()], none);
      pen += w;
    }
    picture.polygon({{left, y - half_h}, {left + span, y - half_h}, {left + span, y + half_h},
                     {left, y + half_h}},
                    RGB{0, 0, 0, 0}, {RGB{71, 85, 105}, 0.8});
  }

  // Branches, with labels where the branch crosses the middle of the gap between levels.
  for (const std::size_t i : order)
    for (std::size_t k = 0; k < nodes[i].children.size(); ++k) {
      const std::size_t c = nodes[i].children[k];
      picture.link(std::to_string(i), std::to_string(c), {}, {branch, 1.6});
      if (nodes[i].branch_labels.empty() || nodes[i].branch_labels[k].empty())
        continue;
      const double y0 = cy(i) - height[i] / unit / 2, y1 = cy(c) + height[c] / unit / 2;
      const double ym = (y0 + y1) / 2, t = (cy(i) - ym) / (cy(i) - cy(c));
      picture.label({cx(i) + t * (cx(c) - cx(i)), ym}, nodes[i].branch_labels[k], fs * 0.85,
                    {51, 65, 85});
    }
  return picture;
}

} // namespace datamunge::graphics
