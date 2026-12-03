/// @file tukey_hsd.cpp
/// @brief C++ API over the C implementation (datamunge/stats/tukey_hsd.h): level grouping,
///        formula parsing and the DataFrame table stay here.
#include <datamunge/stats/tukey_hsd.h>
#include <datamunge/stats/tukey_hsd.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/test_common.hpp>
#include <map>
#include <stdexcept>
#include <utility>

namespace datamunge::stats {

double studentized_range_cdf(double q, std::size_t nmeans, double df, bool lower_tail) {
  double out = 0;
  base::check(datamunge_stats_studentized_range_cdf(q, nmeans, df, lower_tail ? 1 : 0, &out));
  return out;
}

double studentized_range_quantile(double p, std::size_t nmeans, double df) {
  double out = 0;
  base::check(datamunge_stats_studentized_range_quantile(p, nmeans, df, &out));
  return out;
}

TukeyHSD::TukeyHSD(const std::vector<double>& values, const std::vector<std::string>& groups, double conf_level)
    : conf_level_(conf_level) {
  detail::check_confidence(conf_level);
  if (values.size() != groups.size())
    throw std::invalid_argument("TukeyHSD: values and groups must have the same length");
  // std::map orders the levels lexicographically, like R's factor().
  std::map<std::string, std::vector<double>> by;
  for (std::size_t i = 0; i < values.size(); ++i) by[groups[i]].push_back(values[i]);
  fit(by);
}

TukeyHSD::TukeyHSD(const dstruct::DataFrame& data, const std::string& value_column,
                   const std::string& group_column, double conf_level)
    : conf_level_(conf_level) {
  detail::check_confidence(conf_level);
  fit(data.split(value_column, group_column));
}

namespace {

/// @brief Trims ASCII whitespace from both ends of @p text.
/// @param text Input.
/// @return The trimmed copy.
std::string trim_spaces(const std::string& text) {
  const auto first = text.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) return {};
  return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

/// @brief The single grouping column named on the right of a one-way formula.
/// @param formula Formula `value ~ group`.
/// @return The trimmed group column name.
/// @throws std::invalid_argument A right-hand side that is not one plain column name.
std::string one_way_group(const Formula& formula) {
  const std::string& text  = formula.text();
  const std::string  group = trim_spaces(text.substr(text.find('~') + 1));
  if (group.find_first_of("+-*:/^()~ \t") != std::string::npos || group == "." || group == "1" || group == "0")
    throw std::invalid_argument("TukeyHSD: formula must be one-way, 'value ~ group', got \"" + text + "\"");
  return group;
}

/// @brief Throws a hint when the formula sides look swapped (string response, numeric group).
/// @param data Frame holding both columns.
/// @param value Response column name.
/// @param group Group column name.
/// @throws std::out_of_range A missing column.
/// @throws std::invalid_argument The sides look reversed.
void check_one_way_sides(const dstruct::DataFrame& data, const std::string& value, const std::string& group) {
  using Type = dstruct::DataFrame::ColumnType;
  if (data.column_type(value) == Type::String && data.column_type(group) == Type::Numeric)
    throw std::invalid_argument("TukeyHSD: response '" + value + "' is a string column and group '" + group +
                                "' is numeric; did you mean \"" + group + " ~ " + value + "\"?");
}

} // namespace

TukeyHSD::TukeyHSD(const dstruct::DataFrame& data, const Formula& formula, double conf_level)
    : conf_level_(conf_level) {
  detail::check_confidence(conf_level);
  const std::string group = one_way_group(formula);
  check_one_way_sides(data, formula.response_name(), group);
  fit(data.split(formula.response_name(), group));
}

void TukeyHSD::fit(const std::map<std::string, std::vector<double>>& by) {
  const std::size_t k = by.size();
  std::vector<datamunge_cvec_f64> groups;
  std::vector<std::string>        names;
  groups.reserve(k);
  names.reserve(k);
  for (const auto& [name, sample] : by) {
    groups.push_back(datamunge_cvec_f64_of(sample.data(), sample.size()));
    names.push_back(name);
  }
  std::vector<datamunge_stats_TukeyComparison> out(k < 2 ? 0 : k * (k - 1) / 2);
  std::vector<Comparison>                      comparisons;
  comparisons.reserve(out.size());
  double df = 0, mse = 0;
  base::check(datamunge_stats_tukey_hsd_fit(groups.data(), k, conf_level_, out.data(), &df, &mse));
  for (const auto& c : out)
    comparisons.push_back({names[c.group1], names[c.group2], c.diff, c.lower, c.upper, c.p_adjusted});
  df_          = df;
  mse_         = mse;
  comparisons_ = std::move(comparisons);
}

dstruct::DataFrame TukeyHSD::frame() const {
  std::vector<std::string> label, group1, group2;
  std::vector<double>      diff, lwr, upr, p_adj;
  for (const auto& c : comparisons_) {
    label.push_back(c.label());
    group1.push_back(c.group1);
    group2.push_back(c.group2);
    diff.push_back(c.diff);
    lwr.push_back(c.lower);
    upr.push_back(c.upper);
    p_adj.push_back(c.p_adjusted);
  }
  dstruct::DataFrame out;
  out.add_column("comparison", label);
  out.add_column("group1", group1);
  out.add_column("group2", group2);
  out.add_column("diff", diff);
  out.add_column("lwr", lwr);
  out.add_column("upr", upr);
  out.add_column("p_adj", p_adj);
  return out;
}

graphics::RPlot TukeyHSD::plot(graphics::RGBA significant, graphics::RGBA not_significant) const {
  std::vector<datamunge_stats_TukeyComparisonView> views;
  views.reserve(comparisons_.size());
  for (const auto& c : comparisons_)
    views.push_back({base::text(c.group1), base::text(c.group2), c.diff, c.lower, c.upper, c.p_adjusted});
  auto                     plt = graphics::RPlot::create();
  graphics::detail::Builder b(plt);
  base::check(datamunge_stats_tukey_hsd_plot(b.c(), views.data(), views.size(), conf_level_,
                                             graphics::detail::c(significant), graphics::detail::c(not_significant)));
  return plt;
}

} // namespace datamunge::stats
