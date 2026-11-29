/// @file rule_plots.cpp
/// @brief Rule tables for rule-based classifiers.

#include <datamunge/stats/rule_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/table_figure.hpp>

#include <algorithm>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

namespace {

struct Totals {
  std::size_t n = 0, ok = 0, tn = 0, tok = 0;
};

Totals totals(const std::vector<RuleRow>& rules) {
  if (rules.empty()) throw std::invalid_argument("plot_rule_list: no rules");
  Totals t;
  for (const auto& r : rules) {
    if (r.correct > r.covered || r.test_correct > r.test_covered) throw std::invalid_argument("plot_rule_list: correct exceeds covered");
    t.n += r.covered, t.ok += r.correct, t.tn += r.test_covered, t.tok += r.test_correct;
  }
  if (t.n == 0) throw std::invalid_argument("plot_rule_list: no training row is covered");
  return t;
}

std::string accuracy_text(const Totals& t, bool show_test) {
  std::string s = std::format("train {} ({} of {})", graphics::format_value(static_cast<double>(t.ok) / static_cast<double>(t.n), 4), t.ok, t.n);
  if (show_test && t.tn)
    s += std::format(", test {} ({} of {})", graphics::format_value(static_cast<double>(t.tok) / static_cast<double>(t.tn), 4), t.tok, t.tn);
  return s;
}

graphics::RPlot rule_table(const std::vector<std::pair<std::string, std::vector<RuleRow>>>& models, const RuleListOptions& o, bool model_column) {
  std::vector<std::string> header{"#", "IF", "THEN", "covered", "share", "correct", "accuracy", "cumulative share"};
  std::vector<char> right{1, 0, 0, 1, 1, 1, 1, 1};
  if (model_column) header.insert(header.begin(), "model"), right.insert(right.begin(), 0);
  if (o.show_test) {
    header.insert(header.end(), {"test covered", "test accuracy"});
    right.insert(right.end(), {1, 1});
  }
  std::vector<std::vector<std::string>> body;
  std::vector<std::size_t> low;
  std::vector<std::string> summaries;
  const auto acc = [](std::size_t c, std::size_t k) {
    return k ? std::format("{:.3f}", static_cast<double>(c) / static_cast<double>(k)) : std::string("–");
  };
  for (const auto& [name, rules] : models) {
    const auto t = totals(rules);
    const double overall = static_cast<double>(t.ok) / static_cast<double>(t.n);
    summaries.push_back(model_column ? std::format("{}: {}", name, accuracy_text(t, o.show_test)) : accuracy_text(t, o.show_test));
    std::size_t cum = 0;
    for (std::size_t i = 0; i < rules.size(); ++i) {
      const auto& r = rules[i];
      cum += r.covered;
      std::vector<std::string> row{std::to_string(i + 1), r.condition, r.prediction, std::to_string(r.covered),
                                   std::format("{:.3f}", static_cast<double>(r.covered) / static_cast<double>(t.n)), std::to_string(r.correct),
                                   acc(r.correct, r.covered), std::format("{:.3f}", static_cast<double>(cum) / static_cast<double>(t.n))};
      if (model_column) row.insert(row.begin(), i == 0 ? name : std::string());
      if (o.show_test) row.insert(row.end(), {std::to_string(r.test_covered), acc(r.test_correct, r.test_covered)});
      if (r.covered && static_cast<double>(r.correct) / static_cast<double>(r.covered) < overall - 1e-12) low.push_back(body.size());
      body.push_back(std::move(row));
    }
  }
  std::string sub;
  for (const auto& s : summaries) sub += (sub.empty() ? "" : " | ") + s;
  if (!low.empty()) sub += model_column ? " | orange: below the model's accuracy" : "; orange: below the overall accuracy";
  return graphics::table_figure(header, body, {.title = o.title, .subtitle = sub, .right_align = right, .highlight_rows = low});
}

} // namespace

graphics::RPlot plot_rule_list(const std::vector<RuleRow>& rules, const RuleListOptions& o) {
  return rule_table({{"", rules}}, o, false);
}

graphics::RPlot plot_rule_lists(const std::vector<std::pair<std::string, std::vector<RuleRow>>>& models, const RuleListOptions& o) {
  if (models.empty()) throw std::invalid_argument("plot_rule_lists: no models");
  return rule_table(models, o, true);
}

std::vector<RuleRow> one_r_rule_rows(const algorithms::OneRTrace& t, const std::vector<std::string>& names,
                                     const std::vector<std::vector<int>>& tx, const std::vector<int>& ty) {
  if (t.model.total == 0) throw std::invalid_argument("one_r_rule_rows: empty model");
  const std::size_t f = t.model.feature;
  if (f >= names.size()) throw std::invalid_argument("one_r_rule_rows: no name for the chosen feature");
  if (tx.size() != ty.size()) throw std::invalid_argument("one_r_rule_rows: one test label per test row");
  const algorithms::OneRFeature* chosen = nullptr;
  for (const auto& c : t.candidates)
    if (c.feature == f) chosen = &c;
  if (!chosen) throw std::invalid_argument("one_r_rule_rows: trace has no candidate for the chosen feature");
  std::vector<RuleRow> rows;
  for (const auto& b : chosen->buckets)
    rows.push_back({.condition = std::format("{} = {}", names[f], b.value), .prediction = std::to_string(b.prediction),
                    .covered = b.total, .correct = b.total - b.errors});
  rows.push_back({.condition = "otherwise", .prediction = std::to_string(t.model.default_class)});
  for (std::size_t i = 0; i < tx.size(); ++i) {
    if (f >= tx[i].size()) throw std::invalid_argument("one_r_rule_rows: test row lacks the chosen feature");
    const int v = tx[i][f];
    std::size_t k = rows.size() - 1;
    for (std::size_t b = 0; b < chosen->buckets.size(); ++b)
      if (chosen->buckets[b].value == v) k = b;
    const int pred = k + 1 == rows.size() ? t.model.default_class : chosen->buckets[k].prediction;
    ++rows[k].test_covered;
    rows[k].test_correct += pred == ty[i];
  }
  return rows;
}

} // namespace datamunge::stats
