/// @file rule_plots.cpp
/// @brief Rule tables for rule-based classifiers (wrapper over rule_plots.h).

#include <datamunge/stats/rule_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/rule_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {
/// @brief Borrowed C views of rule rows (valid while @p rules lives).
std::vector<datamunge_stats_RuleRow> views(const std::vector<RuleRow>& rules) {
  std::vector<datamunge_stats_RuleRow> out;
  out.reserve(rules.size());
  for (const auto& r : rules)
    out.push_back({base::text(r.condition), base::text(r.prediction), r.covered, r.correct, r.test_covered, r.test_correct});
  return out;
}

datamunge_stats_RuleListOptions options_of(const RuleListOptions& o) noexcept { return {base::text(o.title), o.show_test}; }
} // namespace

graphics::RPlot plot_rule_list(const std::vector<RuleRow>& rules, const RuleListOptions& o) {
  const auto rows = views(rules);
  const auto c = options_of(o);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_rule_list(b.c(), rows.data(), rows.size(), &c));
  return plot;
}

graphics::RPlot plot_rule_lists(const std::vector<std::pair<std::string, std::vector<RuleRow>>>& models, const RuleListOptions& o) {
  std::vector<std::vector<datamunge_stats_RuleRow>> rows;
  std::vector<datamunge_stats_RuleModelView> lists;
  rows.reserve(models.size());
  lists.reserve(models.size());
  for (const auto& [name, rules] : models) {
    rows.push_back(views(rules));
    lists.push_back({base::text(name), rows.back().data(), rows.back().size()});
  }
  const auto c = options_of(o);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_rule_lists(b.c(), lists.data(), lists.size(), &c));
  return plot;
}

std::vector<RuleRow> one_r_rule_rows(const algorithms::OneRTrace& t, const std::vector<std::string>& names,
                                     const std::vector<std::vector<int>>& tx, const std::vector<int>& ty) {
  // The C trace needs the candidates, their buckets and the model; the tallies are not read.
  std::vector<datamunge_algorithms_OneRFeature> candidates;
  std::vector<datamunge_algorithms_OneRBucket> buckets;
  candidates.reserve(t.candidates.size());
  for (const auto& c : t.candidates) {
    candidates.push_back({c.feature, c.errors, buckets.size(), c.buckets.size()});
    for (const auto& b : c.buckets) buckets.push_back({b.value, b.prediction, b.total, b.errors, 0, 0});
  }
  datamunge_algorithms_OneRTrace c{};
  c.candidates = candidates.data();
  c.candidate_count = candidates.size();
  c.buckets = buckets.data();
  c.bucket_count = buckets.size();
  c.model.feature = t.model.feature;
  c.model.default_class = t.model.default_class;
  c.model.errors = t.model.errors;
  c.model.total = t.model.total;
  const graphics::detail::TextArray n(names);
  std::vector<datamunge_cvec_i32> test;
  test.reserve(tx.size());
  for (const auto& r : tx) test.push_back(datamunge_cvec_i32_of(r.data(), r.size()));
  struct Owner {
    datamunge_stats_RuleRowList list{};
    ~Owner() { datamunge_stats_RuleRowList_free(&list); }
  } owner;
  base::check(datamunge_stats_one_r_rule_rows(&c, n.data(), n.size(), test.data(), test.size(), ty.data(), ty.size(), &owner.list));
  std::vector<RuleRow> rows;
  rows.reserve(owner.list.size);
  for (std::size_t i = 0; i < owner.list.size; ++i) {
    const auto& r = owner.list.rows[i];
    rows.push_back({.condition = std::string(r.condition.data, r.condition.size),
                    .prediction = std::string(r.prediction.data, r.prediction.size),
                    .covered = r.covered,
                    .correct = r.correct,
                    .test_covered = r.test_covered,
                    .test_correct = r.test_correct});
  }
  return rows;
}

} // namespace datamunge::stats
