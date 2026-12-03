/// @file logitboost.cpp
/// @brief C++ wrapper over the C LogitBoost producer (datamunge/algorithms/logitboost.h).
#include <datamunge/algorithms/logitboost.h>
#include <datamunge/algorithms/logitboost.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Row-major copy of the features.
struct Flat {
  std::vector<double> data;   ///< Values.
  std::size_t         dim{0}; ///< Columns.
};
/// @brief Flattens @p features; for a ragged matrix reproduces the original row-by-row error order.
Flat flatten(const std::vector<std::vector<double>>& features, const std::vector<int>& labels, double max_response) {
  Flat f;
  f.dim = features.empty() ? 0 : features.front().size();
  for (std::size_t i = 0; i < features.size(); ++i) {
    if (features[i].size() != f.dim) {
      datamunge_algorithms_LogitBoostModel m{};
      const bool same = features.size() == labels.size();
      base::check(datamunge_algorithms_logitboost_train(
          f.data.data(), same ? i : 0, f.dim, labels.data(), same ? i : 1, 0, max_response, &m));
      datamunge_algorithms_LogitBoostModel_free(&m);
      throw std::invalid_argument("logitboost: invalid matrix or labels");
    }
    f.data.insert(f.data.end(), features[i].begin(), features[i].end());
  }
  return f;
}
/// @brief Copies a C model.
LogitBoostModel from_c(const datamunge_algorithms_LogitBoostModel& m) {
  LogitBoostModel out;
  out.stumps.reserve(m.round_count);
  for (std::size_t k = 0; k < m.round_count; ++k) {
    const auto& s = m.stumps[k];
    out.stumps.push_back({s.feature, s.threshold, s.left_value, s.right_value});
  }
  if (m.round_count)
    out.log_likelihood.assign(m.log_likelihood, m.log_likelihood + m.round_count);
  return out;
}
} // namespace
LogitBoostModel logitboost_train(
    const std::vector<std::vector<double>>& features,
    const std::vector<int>&                 labels,
    std::size_t                             num_rounds,
    double                                  max_response) {
  const auto f = flatten(features, labels, max_response);
  struct Owner {
    datamunge_algorithms_LogitBoostModel m{};
    ~Owner() { datamunge_algorithms_LogitBoostModel_free(&m); }
  } o;
  base::check(datamunge_algorithms_logitboost_train(
      f.data.data(), features.size(), f.dim, labels.data(), labels.size(), num_rounds, max_response, &o.m));
  return from_c(o.m);
}
LogitBoostTrace logitboost_trace(
    const std::vector<std::vector<double>>& features,
    const std::vector<int>&                 labels,
    std::size_t                             num_rounds,
    double                                  max_response,
    std::size_t                             max_entries) {
  const auto f = flatten(features, labels, max_response);
  struct Owner {
    datamunge_algorithms_LogitBoostTrace t{};
    ~Owner() { datamunge_algorithms_LogitBoostTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_logitboost_trace(f.data.data(), features.size(), f.dim, labels.data(),
                                                    labels.size(), num_rounds, max_response, max_entries, &o.t));
  LogitBoostTrace t;
  t.model = from_c(o.t.model);
  t.rounds.reserve(o.t.round_count);
  for (std::size_t k = 0; k < o.t.round_count; ++k) {
    const auto& r = o.t.rounds[k];
    const auto  n = o.t.n;
    t.rounds.push_back({std::vector<double>(r.responses, r.responses + n),
                        std::vector<double>(r.weights, r.weights + n),
                        std::vector<double>(r.probabilities, r.probabilities + n),
                        {r.stump.feature, r.stump.threshold, r.stump.left_value, r.stump.right_value},
                        r.log_likelihood});
  }
  return t;
}
} // namespace datamunge::algorithms
