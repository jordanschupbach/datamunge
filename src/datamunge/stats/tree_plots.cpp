/// @file tree_plots.cpp
/// @brief Tree partition plot.

#include <datamunge/stats/tree_plots.hpp>

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/table_figure.hpp>
#include <datamunge/plot/tree_diagram.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <tuple>
#include <cmath>
#include <format>
#include <functional>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

struct Box {
  double x0, x1, y0, y1;
  std::size_t leaf;
};

void check_tree(const std::vector<BinaryTreeNode>& nodes, std::size_t features) {
  if (nodes.empty()) throw std::invalid_argument("tree plot: empty tree");
  for (const auto& n : nodes)
    if (!n.leaf && (n.left >= nodes.size() || n.right >= nodes.size() || n.feature >= features))
      throw std::invalid_argument("tree plot: malformed node");
}

std::string short_number(double v) {
  const double a = std::abs(v);
  return a >= 100 ? std::format("{:.0f}", v) : a >= 10 ? std::format("{:.1f}", v) : std::format("{:.2f}", v);
}

} // namespace

RPlot plot_tree_partition(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names, const std::vector<double>& x,
                          const std::vector<double>& y, const std::vector<double>& response, const TreePartitionOptions& o) {
  check_tree(nodes, names.size());
  if (o.x_feature >= names.size() || o.y_feature >= names.size() || o.x_feature == o.y_feature)
    throw std::invalid_argument("plot_tree_partition: need two distinct plotted predictors");
  if (x.size() != y.size() || response.size() != x.size() || x.empty())
    throw std::invalid_argument("plot_tree_partition: x, y and response must have the same non-zero length");
  const bool cls = !o.classes.empty();
  if (cls)
    for (double r : response)
      if (!(r >= 0) || r >= static_cast<double>(o.classes.size()) || r != std::floor(r))
        throw std::invalid_argument("plot_tree_partition: class index out of range");
  double xl = *std::ranges::min_element(x), xh = *std::ranges::max_element(x);
  double yl = *std::ranges::min_element(y), yh = *std::ranges::max_element(y);
  const double px = 0.05 * std::max(xh - xl, 1e-9), py = 0.05 * std::max(yh - yl, 1e-9);
  xl -= px, xh += px, yl -= py, yh += py;
  // The partition is unbounded, so extend it upwards to leave room for the class legend above the data.
  if (cls) yh += 0.22 * (yh - yl);
  std::vector<Box> boxes;
  std::function<void(std::size_t, Box, std::size_t)> walk = [&](std::size_t i, Box b, std::size_t guard) {
    if (guard > nodes.size()) throw std::invalid_argument("plot_tree_partition: tree has a cycle");
    const auto& n = nodes[i];
    if (n.leaf) {
      b.leaf = i;
      boxes.push_back(b);
      return;
    }
    if (n.feature == o.x_feature || n.feature == o.y_feature) {
      const bool horiz = n.feature == o.x_feature;
      const double lo = horiz ? b.x0 : b.y0, hi = horiz ? b.x1 : b.y1;
      const double c = std::clamp(n.threshold, lo, hi);
      Box l = b, r = b;
      (horiz ? l.x1 : l.y1) = c;
      (horiz ? r.x0 : r.y0) = c;
      if (c > lo) walk(n.left, l, guard + 1);
      if (c < hi) walk(n.right, r, guard + 1);
      return;
    }
    if (n.feature >= o.fixed.size() || !std::isfinite(o.fixed[n.feature]))
      throw std::invalid_argument(std::format("plot_tree_partition: the tree splits on {}; give its value in options.fixed", names[n.feature]));
    walk(o.fixed[n.feature] <= n.threshold ? n.left : n.right, b, guard + 1);
  };
  walk(0, {xl, xh, yl, yh, 0}, 0);
  const auto& pal = graphics::tree_diagram_palette();
  double vlo = 1e300, vhi = -1e300;
  for (const auto& b : boxes) vlo = std::min(vlo, nodes[b.leaf].value), vhi = std::max(vhi, nodes[b.leaf].value);
  auto p = RPlot::create();
  for (const auto& b : boxes) {
    const double v = nodes[b.leaf].value;
    RGBA fill;
    if (cls) {
      fill = graphics::tint(pal[static_cast<std::size_t>(v) % pal.size()], 0.72);
    } else {
      const double t = vhi > vlo ? (v - vlo) / (vhi - vlo) : 0.5;
      fill = graphics::tint(kBlue, 0.92 - 0.62 * t);
    }
    p.polygon({b.x0, b.x1, b.x1, b.x0}, {b.y0, b.y0, b.y1, b.y1}, fill, true);
  }
  for (const auto& b : boxes) p.lines({b.x0, b.x1, b.x1, b.x0, b.x0}, {b.y0, b.y0, b.y1, b.y1, b.y0}, RGBA{71, 85, 105}, 1.0);
  if (cls) {
    for (std::size_t c = 0; c < o.classes.size(); ++c) {
      std::vector<double> cx, cy;
      for (std::size_t i = 0; i < x.size(); ++i)
        if (static_cast<std::size_t>(response[i]) == c) cx.push_back(x[i]), cy.push_back(y[i]);
      if (!cx.empty()) p.points(cx, cy, o.classes[c], pal[c % pal.size()], 4);
    }
  } else {
    p.points(x, y, RGBA{51, 65, 85, 0.55}, 3.2);
  }
  std::size_t wrong = 0;
  if (cls) {
    // Training points whose rectangle predicts another class.
    for (std::size_t i = 0; i < x.size(); ++i)
      for (const auto& b : boxes)
        if (x[i] >= b.x0 && x[i] <= b.x1 && y[i] >= b.y0 && y[i] <= b.y1) {
          wrong += static_cast<std::size_t>(nodes[b.leaf].value) != static_cast<std::size_t>(response[i]);
          break;
        }
  }
  for (const auto& b : boxes) {
    if ((b.x1 - b.x0) < 0.07 * (xh - xl) || (b.y1 - b.y0) < 0.06 * (yh - yl)) continue;
    const double v = nodes[b.leaf].value;
    const std::string label = cls ? o.classes[static_cast<std::size_t>(v) % o.classes.size()] : short_number(v);
    // Label at the candidate spot of the rectangle farthest from any data point (axis-scaled distance).
    double bx = 0.5 * (b.x0 + b.x1), by = 0.5 * (b.y0 + b.y1), best = -1;
    for (int i = 2; i <= 6; ++i)
      for (int j = 2; j <= 6; ++j) {
        const double cx = b.x0 + (b.x1 - b.x0) * i / 8.0, cy = b.y0 + (b.y1 - b.y0) * j / 8.0;
        if (cls && cx > xl + 0.7 * (xh - xl) && cy > yl + 0.78 * (yh - yl)) continue;  // under the legend
        double near = 1e300;
        for (std::size_t k = 0; k < x.size(); ++k)
          near = std::min(near, std::hypot((x[k] - cx) / (xh - xl), 1.6 * (y[k] - cy) / (yh - yl)));
        if (near > best + 1e-12) best = near, bx = cx, by = cy;
      }
    p.text(bx, by, label, kInk, 12);
  }
  p.title(o.title.empty() ? "Tree partition" : o.title)
      .subtitle(cls ? std::format("{} leaves; {} of {} points in a rectangle of another class", boxes.size(), wrong, x.size())
                    : std::format("{} leaves; {} from {} to {}; darker: larger", boxes.size(), o.response_label, short_number(vlo), short_number(vhi)))
      .x_label(names[o.x_feature])
      .y_label(names[o.y_feature])
      .x_limits(xl, xh)
      .y_limits(yl, yh);
  return p;
}

RPlot plot_tree_steps(const std::vector<std::vector<BinaryTreeNode>>& trees, const std::vector<std::string>& labels, std::size_t feature,
                      const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& fixed, const std::string& x_label,
                      const std::string& y_label) {
  if (trees.empty() || labels.size() != trees.size()) throw std::invalid_argument("plot_tree_steps: need one label per tree");
  if (x.empty() || x.size() != y.size()) throw std::invalid_argument("plot_tree_steps: x and y must have the same non-zero length");
  const double xl = *std::ranges::min_element(x), xh = *std::ranges::max_element(x), pad = 0.03 * std::max(xh - xl, 1e-9);
  const std::array<RGBA, 6> colors{kBlue, kRed, RGBA{22, 163, 74}, RGBA{217, 119, 6}, RGBA{124, 58, 237}, RGBA{8, 145, 178}};
  auto p = RPlot::create();
  p.points(x, y, RGBA{100, 116, 139, 0.55}, 3.2);
  std::string sub;
  for (std::size_t t = 0; t < trees.size(); ++t) {
    const auto& nodes = trees[t];
    if (nodes.empty()) throw std::invalid_argument("plot_tree_steps: empty tree");
    // Intervals of the predictor, one per reachable leaf.
    std::vector<std::tuple<double, double, double>> pieces;
    std::function<void(std::size_t, double, double, std::size_t)> walk = [&](std::size_t i, double a, double b, std::size_t guard) {
      if (guard > nodes.size() || i >= nodes.size()) throw std::invalid_argument("plot_tree_steps: malformed tree");
      const auto& n = nodes[i];
      if (n.leaf) {
        pieces.emplace_back(a, b, n.value);
        return;
      }
      if (n.feature == feature) {
        const double c = std::clamp(n.threshold, a, b);
        if (c > a) walk(n.left, a, c, guard + 1);
        if (c < b) walk(n.right, c, b, guard + 1);
        return;
      }
      if (n.feature >= fixed.size() || !std::isfinite(fixed[n.feature]))
        throw std::invalid_argument("plot_tree_steps: the tree splits on another predictor; give its value in fixed");
      walk(fixed[n.feature] <= n.threshold ? n.left : n.right, a, b, guard + 1);
    };
    walk(0, xl - pad, xh + pad, 0);
    std::ranges::sort(pieces);
    std::vector<double> sx, sy;
    std::vector<double> jumps;
    for (std::size_t k = 0; k < pieces.size(); ++k) {
      const auto [a, b, v] = pieces[k];
      sx.push_back(a), sy.push_back(v), sx.push_back(b), sy.push_back(v);
      if (k > 0) jumps.push_back(a);
    }
    p.lines(sx, sy, labels[t], colors[t % colors.size()], 2.4);
    std::string where;
    const bool detail = trees.size() == 1 && jumps.size() <= 3;
    if (detail)
      for (std::size_t k = 0; k < jumps.size(); ++k) where += std::format("{}{:.4g}", k ? ", " : "", jumps[k]);
    sub += std::format("{}{}: {} steps{}", t ? "; " : "", labels[t], pieces.size(),
                       !detail || jumps.empty() ? std::string() : std::format(", jump{} at {}", jumps.size() > 1 ? "s" : "", where));
  }
  p.title("Regression tree as a step function").subtitle(sub).x_label(x_label).y_label(y_label).x_limits(xl - pad, xh + pad);
  return p;
}

TreeDecisionPath tree_decision_path(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                    const std::vector<double>& observation, const std::vector<std::string>& classes) {
  check_tree(nodes, names.size());
  if (observation.size() != names.size()) throw std::invalid_argument("tree_decision_path: one value per predictor");
  TreeDecisionPath out;
  // Per-feature bounds in order of first use, for the merged rule.
  std::vector<std::size_t> order;
  std::vector<double> lo(names.size(), -std::numeric_limits<double>::infinity()), hi(names.size(), std::numeric_limits<double>::infinity());
  std::size_t i = 0;
  for (std::size_t guard = 0;; ++guard) {
    if (guard > nodes.size()) throw std::invalid_argument("tree_decision_path: tree has a cycle");
    out.nodes.push_back(i);
    const auto& n = nodes[i];
    if (n.leaf) break;
    const double v = observation[n.feature];
    if (!std::isfinite(v)) throw std::invalid_argument("tree_decision_path: missing value of " + names[n.feature]);
    const bool left = v <= n.threshold;
    const auto cut = graphics::tree_diagram_number(n.threshold);
    out.conditions.push_back(names[n.feature] + (left ? " ≤ " : " > ") + cut);
    if (std::ranges::find(order, n.feature) == order.end()) order.push_back(n.feature);
    if (left) hi[n.feature] = std::min(hi[n.feature], n.threshold);
    else lo[n.feature] = std::max(lo[n.feature], n.threshold);
    i = left ? n.left : n.right;
  }
  out.leaf = i;
  out.prediction = nodes[i].value;
  std::string rule;
  for (std::size_t f : order) {
    const bool a = std::isfinite(lo[f]), b = std::isfinite(hi[f]);
    std::string part = a && b ? graphics::tree_diagram_number(lo[f]) + " < " + names[f] + " ≤ " + graphics::tree_diagram_number(hi[f])
                       : a    ? names[f] + " > " + graphics::tree_diagram_number(lo[f])
                              : names[f] + " ≤ " + graphics::tree_diagram_number(hi[f]);
    rule += (rule.empty() ? "" : " and ") + part;
  }
  const std::string value = classes.empty() ? graphics::tree_diagram_number(out.prediction)
                                            : classes.at(static_cast<std::size_t>(out.prediction));
  out.rule = (rule.empty() ? std::string("always") : rule) + " → " + value;
  return out;
}

graphics::Diagram plot_tree_path(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                 const std::vector<double>& observation, const std::vector<std::string>& classes, const std::string& title) {
  const auto path = tree_decision_path(nodes, names, observation, classes);
  std::vector<char> on(nodes.size(), 0);
  for (std::size_t k : path.nodes) on[k] = 1;
  std::vector<graphics::TreeDiagramNode> picture(nodes.size());
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const auto& n = nodes[k];
    auto& out = picture[k];
    out.fill = on[k] ? graphics::RGB{255, 237, 213} : graphics::RGB{248, 250, 252};
    out.border = on[k] ? graphics::RGB{234, 88, 12} : graphics::RGB{203, 213, 225};
    const std::string value = classes.empty() ? graphics::tree_diagram_number(n.value)
                                              : classes.at(static_cast<std::size_t>(n.value) % classes.size());
    out.detail = std::format("n = {}", n.samples);
    if (n.leaf) {
      out.heading = (classes.empty() ? "predict " : "") + value;
    } else {
      const auto cut = graphics::tree_diagram_number(n.threshold);
      out.heading = on[k] ? names[n.feature] + " = " + graphics::tree_diagram_number(observation[n.feature]) : names[n.feature];
      out.children = {n.left, n.right};
      out.branch_labels = {"≤ " + cut, "> " + cut};
    }
  }
  return graphics::tree_diagram(picture, {.title = title.empty() ? "Decision path" : title, .subtitle = path.rule, .max_nodes = 0});
}

std::vector<TreeRule> tree_rules(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names,
                                 const std::vector<std::string>& classes) {
  check_tree(nodes, names.size());
  std::vector<TreeRule> out;
  const double inf = std::numeric_limits<double>::infinity();
  std::function<void(std::size_t, std::vector<std::size_t>, std::vector<double>, std::vector<double>, std::size_t)> walk =
      [&](std::size_t i, std::vector<std::size_t> order, std::vector<double> lo, std::vector<double> hi, std::size_t guard) {
        if (guard > nodes.size()) throw std::invalid_argument("tree_rules: tree has a cycle");
        const auto& n = nodes[i];
        if (n.leaf) {
          std::string rule;
          for (std::size_t f : order) {
            const bool a = std::isfinite(lo[f]), b = std::isfinite(hi[f]);
            const std::string part = a && b ? graphics::tree_diagram_number(lo[f]) + " < " + names[f] + " ≤ " + graphics::tree_diagram_number(hi[f])
                                     : a    ? names[f] + " > " + graphics::tree_diagram_number(lo[f])
                                            : names[f] + " ≤ " + graphics::tree_diagram_number(hi[f]);
            rule += (rule.empty() ? "" : " and ") + part;
          }
          TreeRule r{.leaf = i, .condition = rule.empty() ? "always" : rule, .prediction = n.value, .outcome = {}, .samples = n.samples, .spread = 0};
          if (classes.empty()) {
            r.outcome = graphics::tree_diagram_number(n.value);
            r.spread = std::sqrt(std::max(0.0, n.impurity));
          } else {
            r.outcome = classes.at(static_cast<std::size_t>(n.value));
            double total = 0;
            for (double c : n.class_counts) total += c;
            const auto k = static_cast<std::size_t>(n.value);
            r.spread = total > 0 && k < n.class_counts.size() ? n.class_counts[k] / total : kNaN;
          }
          out.push_back(std::move(r));
          return;
        }
        if (std::ranges::find(order, n.feature) == order.end()) order.push_back(n.feature);
        auto lh = hi, rl = lo;
        lh[n.feature] = std::min(lh[n.feature], n.threshold);
        rl[n.feature] = std::max(rl[n.feature], n.threshold);
        walk(n.left, order, lo, lh, guard + 1);
        walk(n.right, order, rl, hi, guard + 1);
      };
  walk(0, {}, std::vector<double>(names.size(), -inf), std::vector<double>(names.size(), inf), 0);
  return out;
}

RPlot plot_tree_rules(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names, const std::vector<std::string>& classes,
                      const std::string& title) {
  auto rules = tree_rules(nodes, names, classes);
  const bool cls = !classes.empty();
  std::ranges::stable_sort(rules, [&](const TreeRule& a, const TreeRule& b) {
    if (cls) return a.prediction != b.prediction ? a.prediction < b.prediction : a.samples > b.samples;
    return a.prediction > b.prediction;
  });
  std::vector<std::vector<std::string>> rows;
  std::size_t total = 0;
  for (const auto& r : rules) {
    rows.push_back({r.condition, r.outcome, std::format("{}", r.samples),
                    cls ? std::format("{:.0f}%", 100 * r.spread) : graphics::tree_diagram_number(r.spread, 3)});
    total += r.samples;
  }
  return graphics::table_figure({"Rule", cls ? "Class" : "Prediction", "n", cls ? "Purity" : "SD"}, rows,
                                {.title = title.empty() ? "Tree rules" : title,
                                 .subtitle = std::format("{} leaves covering {} training rows", rules.size(), total),
                                 .right_align = {0, static_cast<char>(cls ? 0 : 1), 1, 1}});
}

graphics::Diagram plot_tree_nodes(const std::vector<BinaryTreeNode>& nodes, const std::vector<std::string>& names, const TreeNodesPlotOptions& o) {
  check_tree(nodes, names.size());
  const bool cls = !o.classes.empty();
  double lo = 1e300, hi = -1e300;
  std::size_t leaves = 0, depth = 0;
  for (const auto& n : nodes)
    if (n.leaf) lo = std::min(lo, n.value), hi = std::max(hi, n.value), ++leaves, depth = std::max(depth, n.depth);
  const auto& pal = graphics::tree_diagram_palette();
  std::vector<graphics::TreeDiagramNode> picture(nodes.size());
  for (std::size_t k = 0; k < nodes.size(); ++k) {
    const auto& n = nodes[k];
    auto& out = picture[k];
    out.detail = n.samples > 0 ? std::format("n = {}", n.samples) : std::string();
    if (n.leaf) {
      if (cls) {
        const auto c = static_cast<std::size_t>(n.value) % o.classes.size();
        out.heading = o.classes[c];
        out.fill = graphics::tint(pal[c % pal.size()], 0.7);
      } else {
        out.heading = o.value_name + " " + graphics::tree_diagram_number(n.value);
        const double t = hi > lo ? (n.value - lo) / (hi - lo) : 0.5;
        out.fill = graphics::tint(graphics::RGB{37, 99, 235}, 0.92 - 0.6 * t);
      }
    } else {
      const auto cut = graphics::tree_diagram_number(n.threshold);
      out.heading = names[n.feature];
      if (o.show_gain) out.detail = "gain " + graphics::tree_diagram_number(n.impurity, 3) + (out.detail.empty() ? "" : "\n" + out.detail);
      out.children = {n.left, n.right};
      out.branch_labels = {"≤ " + cut, "> " + cut};
    }
  }
  return graphics::tree_diagram(picture, {.title = o.title,
                                          .subtitle = std::format("{} leaves, depth {}", leaves, depth),
                                          .max_nodes = o.max_nodes});
}

std::vector<BinaryTreeNode> stump_tree_nodes(const algorithms::DecisionStump& s) {
  const double left = s.polarity > 0 ? 1.0 : 0.0;
  std::vector<BinaryTreeNode> t(3);
  t[0] = {.leaf = false, .feature = s.feature, .threshold = s.threshold, .left = 1, .right = 2};
  t[1] = {.depth = 1, .value = left};
  t[2] = {.depth = 1, .value = 1.0 - left};
  return t;
}

} // namespace datamunge::stats
