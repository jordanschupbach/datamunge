/// @file hypothesis_diagnostics.cpp
/// @brief C++ API over the C implementation (datamunge/stats/hypothesis_diagnostics.h); the
///        DataFrames, label columns and hypothesis_test_table() are assembled here.
#include <datamunge/stats/hypothesis_diagnostics.h>
#include <datamunge/stats/hypothesis_diagnostics.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <optional>
#include <stdexcept>
namespace datamunge::stats {
namespace {
/// @brief Owns a library-allocated C table.
struct CTable {
  double* data = nullptr; ///< Column-major values.
  ~CTable() { datamunge_free(data); }
  /// @brief Column @p j of a table with @p rows rows.
  std::vector<double> column(std::size_t j, std::size_t rows) const {
    return std::vector<double>(data + j * rows, data + (j + 1) * rows);
  }
};
/// @brief The C spelling of an alternative.
datamunge_stats_Alternative c_alt(Alternative a) { return static_cast<datamunge_stats_Alternative>(a); }
} // namespace
dstruct::DataFrame rank_sum_table(const std::vector<double>& x, const std::vector<double>& y) {
  std::vector<double> values(x.size() + y.size()), ranks(values.size()), indices;
  base::check(datamunge_stats_rank_sum_table(x.data(), x.size(), y.data(), y.size(), values.data(), ranks.data()));
  std::vector<std::string> groups;
  for (std::size_t i = 0; i < x.size(); ++i) {
    groups.push_back("x");
    indices.push_back(i);
  }
  for (std::size_t i = 0; i < y.size(); ++i) {
    groups.push_back("y");
    indices.push_back(i);
  }
  dstruct::DataFrame out;
  out.add_column("group", groups);
  out.add_column("sample_row", indices);
  out.add_column("value", values);
  out.add_column("rank", ranks);
  return out;
}
dstruct::DataFrame hypothesis_test_table(
    const std::vector<HypothesisTestResult>& results,
    const std::vector<std::string>&          labels) {
  if (!labels.empty() && labels.size() != results.size())
    throw std::invalid_argument("hypothesis_test_table: label count mismatch");
  std::vector<std::string>           names, methods;
  std::vector<double>                statistic, df1, df2, p, e1, e2;
  std::vector<std::optional<double>> lower, upper;
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto& r = results[i];
    names.push_back(labels.empty() ? r.method : labels[i]);
    methods.push_back(r.method);
    statistic.push_back(r.statistic);
    df1.push_back(r.parameter1);
    df2.push_back(r.parameter2);
    p.push_back(r.p_value);
    e1.push_back(r.estimate1);
    e2.push_back(r.estimate2);
    lower.push_back(r.has_conf_int ? std::optional<double>(r.conf_int_lower) : std::nullopt);
    upper.push_back(r.has_conf_int ? std::optional<double>(r.conf_int_upper) : std::nullopt);
  }
  dstruct::DataFrame out;
  out.add_column("label", names);
  out.add_column("method", methods);
  out.add_column("statistic", statistic);
  out.add_column("parameter1", df1);
  out.add_column("parameter2", df2);
  out.add_column("p_value", p);
  out.add_column("estimate1", e1);
  out.add_column("estimate2", e2);
  out.add_column("ci_lower", lower);
  out.add_column("ci_upper", upper);
  return out;
}
dstruct::DataFrame binomial_rejection_table(
    std::size_t n,
    double      p,
    double      alpha,
    Alternative alternative,
    bool        correct) {
  CTable t;
  base::check(datamunge_stats_binomial_rejection_table(n, p, alpha, c_alt(alternative), correct ? 1 : 0, &t.data));
  static const char* const names[DATAMUNGE_STATS_BINOMIAL_REJECTION_COLUMNS] = {
      "successes", "null_probability", "exact_p", "score_p", "reject_exact", "reject_score"};
  dstruct::DataFrame out;
  for (std::size_t j = 0; j < DATAMUNGE_STATS_BINOMIAL_REJECTION_COLUMNS; ++j)
    out.add_column(names[j], t.column(j, n + 1));
  return out;
}
dstruct::DataFrame binomial_operating_characteristics(
    const std::vector<std::size_t>& sizes,
    double                          p_null,
    double                          p_true,
    double                          alpha,
    Alternative                     alternative,
    bool                            correct) {
  const std::size_t   m = sizes.size();
  std::vector<double> values(DATAMUNGE_STATS_BINOMIAL_OC_COLUMNS * m);
  base::check(datamunge_stats_binomial_operating_characteristics(sizes.data(), m, p_null, p_true, alpha,
                                                                 c_alt(alternative), correct ? 1 : 0,
                                                                 values.data()));
  static const char* const names[DATAMUNGE_STATS_BINOMIAL_OC_COLUMNS] = {"n", "exact_size", "score_size",
                                                                         "exact_power", "score_power"};
  dstruct::DataFrame out;
  for (std::size_t j = 0; j < DATAMUNGE_STATS_BINOMIAL_OC_COLUMNS; ++j)
    out.add_column(names[j], std::vector<double>(values.begin() + static_cast<std::ptrdiff_t>(j * m),
                                                 values.begin() + static_cast<std::ptrdiff_t>((j + 1) * m)));
  return out;
}
dstruct::DataFrame fisher_exact_support(
    std::size_t a,
    std::size_t b,
    std::size_t c,
    std::size_t d,
    Alternative alternative) {
  CTable      t;
  std::size_t rows = 0;
  base::check(datamunge_stats_fisher_exact_support(a, b, c, d, c_alt(alternative), &t.data, &rows));
  dstruct::DataFrame out;
  out.add_column("top_left", t.column(0, rows));
  out.add_column("probability", t.column(1, rows));
  out.add_column("selected", t.column(2, rows));
  return out;
}
graphics::RPlot t_test_reference_plot(const HypothesisTestResult& result) {
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_t_test_reference_plot(b.c(), result.statistic, result.parameter1,
                                                     c_alt(result.alternative)));
  return plot;
}
} // namespace datamunge::stats
