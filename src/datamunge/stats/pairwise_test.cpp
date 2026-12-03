/// @file pairwise_test.cpp
/// @brief C++ wrappers over the C pairwise t tests (datamunge/stats/pairwise_test.h); grouping
///        by label and the result DataFrame stay here.
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/pairwise_test.h>
#include <datamunge/stats/pairwise_test.hpp>
#include <map>
#include <stdexcept>

namespace datamunge::stats {

namespace {

/// @brief The comparisons for groups already split by label (see DataFrame::split()).
/// @param by Group label -> that group's values, in level order.
/// @param method p-value adjustment.
/// @param pool_sd Pool the standard deviation across all groups.
/// @param alternative Tail for group1 - group2.
/// @return The result frame documented on pairwise_t_test().
/// @throws std::invalid_argument As pairwise_t_test().
dstruct::DataFrame pairwise_t_test_groups(const std::map<std::string, std::vector<double>>& by,
                                          PAdjustMethod method, bool pool_sd, Alternative alternative) {
  std::vector<std::string>   names;
  std::vector<const double*> samples;
  std::vector<std::size_t>   sizes;
  for (const auto& [name, sample] : by) {
    names.push_back(name);
    samples.push_back(sample.data());
    sizes.push_back(sample.size());
  }
  const std::size_t k    = samples.size();
  const std::size_t rows = k < 2 ? 0 : k * (k - 1) / 2;
  std::vector<double> estimate(rows), statistic(rows), df(rows), p_value(rows), adjusted(rows);
  const datamunge_stats_PairwiseTTestColumns columns{estimate.data(), statistic.data(), df.data(), p_value.data(),
                                                     adjusted.data()};
  base::check(datamunge_stats_pairwise_t_test_groups(samples.data(), sizes.data(), k,
                                                     static_cast<datamunge_stats_PAdjustMethod>(method), pool_sd,
                                                     static_cast<datamunge_stats_Alternative>(alternative), &columns));
  // R's order and sign: for levels a < b < c the rows are b-a, c-a, c-b.
  std::vector<std::string> group1, group2;
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = i + 1; j < k; ++j) {
      group1.push_back(names[j]);
      group2.push_back(names[i]);
    }

  dstruct::DataFrame out;
  out.add_column("group1", group1);
  out.add_column("group2", group2);
  out.add_column("estimate", estimate);
  out.add_column("statistic", statistic);
  out.add_column("df", df);
  out.add_column("p_value", p_value);
  out.add_column("p_adjusted", adjusted);
  return out;
}

} // namespace

dstruct::DataFrame pairwise_t_test(
    const std::vector<double>&      values,
    const std::vector<std::string>& groups,
    PAdjustMethod                   method,
    bool                            pool_sd,
    Alternative                     alternative) {
  if (values.size() != groups.size())
    throw std::invalid_argument("pairwise_t_test: values and groups must have the same length");
  // std::map orders the levels lexicographically, like R's factor().
  std::map<std::string, std::vector<double>> by;
  for (std::size_t i = 0; i < values.size(); ++i) by[groups[i]].push_back(values[i]);
  return pairwise_t_test_groups(by, method, pool_sd, alternative);
}

dstruct::DataFrame pairwise_t_test(
    const dstruct::DataFrame& data,
    const std::string&        value_column,
    const std::string&        group_column,
    PAdjustMethod             method,
    bool                      pool_sd,
    Alternative               alternative) {
  return pairwise_t_test_groups(data.split(value_column, group_column), method, pool_sd, alternative);
}

} // namespace datamunge::stats
