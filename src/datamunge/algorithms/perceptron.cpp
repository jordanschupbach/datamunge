/// @file perceptron.cpp
/// @brief C++ API over the C perceptron (datamunge/algorithms/perceptron.h).
#include <datamunge/algorithms/perceptron.h>
#include <datamunge/algorithms/perceptron.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of nested features (no copy).
struct Rows {
  std::vector<const double*> data;   ///< Row pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p x.
  /// @param x The rows.
  explicit Rows(const std::vector<std::vector<double>>& x) {
    data.reserve(x.size());
    widths.reserve(x.size());
    for (const auto& row : x) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};
/// @brief Copies a C model (not released here).
/// @param m The C model.
/// @return The C++ model.
PerceptronModel model(const datamunge_algorithms_PerceptronModel& m) {
  PerceptronModel r;
  r.weights.assign(m.weights, m.weights + m.dim);
  r.bias           = m.bias;
  r.epochs_run     = m.epochs_run;
  r.converged      = m.converged;
  r.total_mistakes = m.total_mistakes;
  return r;
}
} // namespace
PerceptronModel perceptron_train(
    const std::vector<std::vector<double>>& x,
    const std::vector<int>&                 y,
    std::size_t                             e,
    double                                  r) {
  const Rows rows(x);
  datamunge_algorithms_PerceptronModel m{};
  base::check(datamunge_algorithms_perceptron_train(rows.data.data(), rows.widths.data(), x.size(), y.data(), y.size(),
                                                    e, r, &m));
  struct Owner {
    datamunge_algorithms_PerceptronModel* p;
    ~Owner() { datamunge_algorithms_PerceptronModel_free(p); }
  } owner{&m};
  return model(m);
}
PerceptronTrace perceptron_trace(
    const std::vector<std::vector<double>>& x,
    const std::vector<int>&                 y,
    std::size_t                             e,
    double                                  r,
    std::size_t                             cap) {
  const Rows rows(x);
  datamunge_algorithms_PerceptronTrace t{};
  base::check(datamunge_algorithms_perceptron_trace(rows.data.data(), rows.widths.data(), x.size(), y.data(), y.size(),
                                                    e, r, cap, &t));
  struct Owner {
    datamunge_algorithms_PerceptronTrace* p;
    ~Owner() { datamunge_algorithms_PerceptronTrace_free(p); }
  } owner{&t};
  PerceptronTrace out;
  out.model    = model(t.model);
  const auto d = t.model.dim;
  out.visits.reserve(t.visit_count);
  for (std::size_t k = 0; k < t.visit_count; ++k) {
    const auto&         v = t.visits[k];
    std::vector<double> w(t.visit_weights + k * d, t.visit_weights + (k + 1) * d);
    out.visits.push_back({v.epoch, v.row, v.score, v.updated, std::move(w), v.bias});
  }
  return out;
}
int perceptron_predict(const PerceptronModel& m, const std::vector<double>& x) {
  int out = 0;
  base::check(datamunge_algorithms_perceptron_predict(m.weights.data(), m.weights.size(), m.bias, x.data(), x.size(),
                                                      &out));
  return out;
}
} // namespace datamunge::algorithms
