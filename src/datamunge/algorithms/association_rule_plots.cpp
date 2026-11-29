/// @file association_rule_plots.cpp
/// @brief Association-rule scatter, grouped matrix and graph.

#include <datamunge/algorithms/association_rule_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>

namespace datamunge::algorithms {

namespace {
void check_labels(const std::vector<AssociationRule>& rules, const std::vector<std::string>& labels) {
  if (rules.empty()) throw std::invalid_argument("association rule plots: no rules");
  for (const auto& r : rules)
    for (const auto* side : {&r.antecedent, &r.consequent})
      for (auto id : *side)
        if (id >= labels.size()) throw std::invalid_argument("association rule plots: item id without a label");
}
std::vector<std::size_t> by_lift(const std::vector<AssociationRule>& rules) {
  std::vector<std::size_t> o(rules.size());
  std::iota(o.begin(), o.end(), std::size_t{0});
  std::ranges::stable_sort(o, [&](auto a, auto b) { return rules[a].lift > rules[b].lift; });
  return o;
}
std::string rule_text(const AssociationRule& r, const std::vector<std::string>& labels) {
  return itemset_label(r.antecedent, labels) + " => " + itemset_label(r.consequent, labels);
}
} // namespace

graphics::RPlot plot_rule_scatter(const std::vector<AssociationRule>& rules, std::size_t N, const std::vector<std::string>& labels, std::size_t top) {
  check_labels(rules, labels);
  if (N == 0) throw std::invalid_argument("plot_rule_scatter: need at least one transaction");
  double lo = 1e300, hi = -1e300;
  for (const auto& r : rules) lo = std::min(lo, r.lift), hi = std::max(hi, r.lift);
  const auto scale = graphics::ColorScale::sequential(lo, hi > lo ? hi : lo + 1);
  // Draw in increasing lift so the high-lift points sit on top.
  auto order = by_lift(rules);
  std::ranges::reverse(order);
  std::vector<double> x, y;
  std::vector<graphics::RGBA> col;
  for (auto i : order) {
    x.push_back(static_cast<double>(rules[i].support) / static_cast<double>(N)), y.push_back(rules[i].confidence);
    col.push_back(scale(rules[i].lift));
  }
  auto p = graphics::RPlot::create();
  p.points_colored(x, y, col, 5.0);
  const auto best = by_lift(rules);
  for (std::size_t q = 0; q < std::min(top, rules.size()); ++q) {
    const auto& r = rules[best[q]];
    p.text(static_cast<double>(r.support) / static_cast<double>(N), r.confidence, std::format("  {}", q + 1), graphics::RGBA{17, 24, 39}, 12.0, 0.0);
  }
  graphics::add_color_bar(p, scale, {.label = "lift"});
  p.title("Rules by support and confidence")
      .subtitle(std::format("{} rules; lift {} to {}; highest: {} ({})", rules.size(), graphics::format_value(lo, 3), graphics::format_value(hi, 3),
                            rule_text(rules[best[0]], labels), graphics::format_value(rules[best[0]].lift, 3)))
      .x_label("support (share of transactions)").y_label("confidence");
  return p;
}

graphics::RPlot plot_rule_matrix(const std::vector<AssociationRule>& rules, const std::vector<std::string>& labels, std::size_t max_items) {
  check_labels(rules, labels);
  if (max_items == 0) throw std::invalid_argument("plot_rule_matrix: max_items must be positive");
  std::map<std::vector<std::size_t>, std::size_t> cons;
  std::map<std::size_t, std::size_t> item_rules;
  for (const auto& r : rules) {
    cons.emplace(r.consequent, 0);
    for (auto i : r.antecedent) ++item_rules[i];
  }
  std::vector<std::pair<std::size_t, std::size_t>> items(item_rules.begin(), item_rules.end());
  std::ranges::stable_sort(items, [](const auto& a, const auto& b) { return a.second > b.second; });
  const std::size_t J = items.size();
  if (items.size() > max_items) items.resize(max_items);
  std::size_t row = 0;
  std::vector<std::string> row_labels, col_labels;
  for (auto& [c, idx] : cons) idx = row++, row_labels.push_back(itemset_label(c, labels));
  std::map<std::size_t, std::size_t> col_of;
  for (std::size_t j = 0; j < items.size(); ++j) col_of[items[j].first] = j, col_labels.push_back(labels[items[j].first]);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::vector<std::vector<double>> z(cons.size(), std::vector<double>(items.size(), nan));
  std::vector<std::vector<std::size_t>> count(cons.size(), std::vector<std::size_t>(items.size(), 0));
  for (const auto& r : rules) {
    const auto rr = cons.at(r.consequent);
    for (auto i : r.antecedent)
      if (auto it = col_of.find(i); it != col_of.end()) {
        auto& cell = z[rr][it->second];
        cell = std::isnan(cell) ? r.lift : std::max(cell, r.lift);
        ++count[rr][it->second];
      }
  }
  std::vector<std::vector<std::string>> text(z.size(), std::vector<std::string>(items.size()));
  for (std::size_t a = 0; a < z.size(); ++a)
    for (std::size_t b = 0; b < items.size(); ++b)
      if (count[a][b]) text[a][b] = std::to_string(count[a][b]);
  auto p = graphics::heatmap(z, {.row_labels = row_labels, .col_labels = col_labels, .cell_text = text, .font_size = 12, .color_bar_label = "max lift"});
  p.title("Grouped rule matrix")
      .subtitle(std::format("{} rules: {} consequents × {} antecedent items (of {}); colour = max lift, text = rules", rules.size(), cons.size(), items.size(), J))
      .x_label("antecedent item").y_label("consequent");
  return p;
}

graphics::Diagram rule_graph(const std::vector<AssociationRule>& rules, const std::vector<std::string>& labels, std::size_t max_rules) {
  check_labels(rules, labels);
  if (max_rules == 0) throw std::invalid_argument("rule_graph: max_rules must be positive");
  auto order = by_lift(rules);
  if (order.size() > max_rules) order.resize(max_rules);
  std::vector<std::size_t> left, right;
  for (auto q : order) {
    for (auto i : rules[q].antecedent)
      if (std::ranges::find(left, i) == left.end()) left.push_back(i);
    for (auto i : rules[q].consequent)
      if (std::ranges::find(right, i) == right.end()) right.push_back(i);
  }
  std::ranges::sort(left), std::ranges::sort(right);
  const double gap = 1.15, xl = 0.0, xm = 6.0, xr = 12.0;
  const auto ys = [&](std::size_t k, std::size_t n) { return gap * (static_cast<double>(n - 1) / 2.0 - static_cast<double>(k)); };
  double lo = 1e300, hi = -1e300;
  std::size_t smax = 0;
  for (auto q : order) lo = std::min(lo, rules[q].lift), hi = std::max(hi, rules[q].lift), smax = std::max(smax, rules[q].support);
  const auto scale = graphics::ColorScale::sequential(lo, hi > lo ? hi : lo + 1, {graphics::RGBA{254, 226, 226}, graphics::RGBA{185, 28, 28}});
  graphics::Diagram d(58, 1100);
  const double rule_gap = std::max(gap, gap * static_cast<double>(std::max(left.size(), right.size())) / static_cast<double>(order.size()));
  const auto pos_l = [&](std::size_t i) { return graphics::DiagramPoint{xl, ys(static_cast<std::size_t>(std::ranges::find(left, i) - left.begin()), left.size())}; };
  const auto pos_r = [&](std::size_t i) { return graphics::DiagramPoint{xr, ys(static_cast<std::size_t>(std::ranges::find(right, i) - right.begin()), right.size())}; };
  for (std::size_t k = 0; k < order.size(); ++k) {
    const auto& r = rules[order[k]];
    const graphics::DiagramPoint m{xm, rule_gap * (static_cast<double>(order.size() - 1) / 2.0 - static_cast<double>(k))};
    const double rad = 0.16 + 0.26 * std::sqrt(static_cast<double>(r.support) / static_cast<double>(smax));
    graphics::DiagramStroke in{graphics::RGB{148, 163, 184}, 1.3}, out{graphics::RGB{100, 116, 139}, 1.6};
    in.arrow = out.arrow = true;
    for (auto i : r.antecedent) {
      const auto a = pos_l(i);
      const double L = std::hypot(m.x - a.x, m.y - a.y);
      d.path({{a.x + 1.55, a.y + (m.y - a.y) * 1.55 / L}, {m.x - (rad + 0.05) * (m.x - a.x) / L, m.y - (rad + 0.05) * (m.y - a.y) / L}}, in);
    }
    for (auto i : r.consequent) {
      const auto b = pos_r(i);
      const double L = std::hypot(b.x - m.x, b.y - m.y);
      d.path({{m.x + rad * (b.x - m.x) / L, m.y + rad * (b.y - m.y) / L}, {b.x - 1.6, b.y - (b.y - m.y) * 1.6 / L}}, out);
    }
    const auto c = scale(r.lift);
    d.ellipse(m, rad, rad, graphics::RGB{c.r, c.g, c.b}, graphics::DiagramStroke{graphics::RGB{127, 29, 29}, 1.2});
    d.label({m.x, m.y + rad + 0.22}, std::format("lift {:.2f}", r.lift), 11, graphics::RGB{71, 85, 105});
  }
  for (std::size_t k = 0; k < left.size(); ++k) d.label({xl, ys(k, left.size())}, labels[left[k]], 14);
  for (std::size_t k = 0; k < right.size(); ++k) d.label({xr, ys(k, right.size())}, labels[right[k]], 14);
  const double top = std::max({ys(0, left.size()), ys(0, right.size()), rule_gap * static_cast<double>(order.size() - 1) / 2.0}) + 1.0;
  d.label({xl, top}, "antecedent items", 13, graphics::RGB{100, 116, 139})
      .label({xm, top}, std::format("{} rules by lift", order.size()), 13, graphics::RGB{100, 116, 139})
      .label({xr, top}, "consequent items", 13, graphics::RGB{100, 116, 139});
  return d;
}

} // namespace datamunge::algorithms
