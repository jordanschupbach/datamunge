/// @file rbf_network.cpp
/// @brief C++ API over the C RBF network (datamunge/algorithms/rbf_network.h).
#include <datamunge/algorithms/rbf_network.h>
#include <datamunge/algorithms/rbf_network.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
/// @brief Canonical fixed-Gaussian regression implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of a nested matrix.
struct Rows {
  std::vector<const double*> ptr;   ///< Row data.
  std::vector<std::size_t>   width; ///< Row lengths.
  /// @brief Views @p m.
  /// @param m Rows.
  explicit Rows(const std::vector<std::vector<double>>& m) {
    ptr.reserve(m.size());
    width.reserve(m.size());
    for (const auto& r : m) {
      ptr.push_back(r.data());
      width.push_back(r.size());
    }
  }
};
/// @brief C view of the options.
/// @param o Options.
/// @return The C options.
datamunge_algorithms_RBFTrainingOptions c_options(const RBFTrainingOptions& o) {
  return {o.max_points,         o.max_centers,        o.max_dimensions,   o.max_iterations,
          o.max_distance_tests, o.max_matrix_entries, o.max_trace_entries};
}
/// @brief Splits a row-major block into rows.
/// @param p Data.
/// @param rows Row count.
/// @param cols Column count.
/// @return Nested rows.
template <class T>
std::vector<std::vector<T>> nest(const T* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<T>> out;
  out.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i)
    out.emplace_back(p + i * cols, p + (i + 1) * cols);
  return out;
}
/// @brief Converts a C network.
/// @param m C network.
/// @return The C++ network.
RBFNetwork convert(const datamunge_algorithms_RBFNetwork& m) {
  RBFNetwork out;
  out.centers = nest(m.centers, m.count, m.dimension);
  out.width   = m.width;
  out.weights.assign(m.weights, m.weights + m.count);
  out.bias = m.bias;
  return out;
}
/// @brief Checks the X/y shape the C API cannot see.
/// @param X Observations.
/// @param y Targets.
void check_shape(const std::vector<std::vector<double>>& X, const std::vector<double>& y) {
  if (X.size() != y.size())
    throw std::invalid_argument("RBF: shape/ridge/width");
}
/// @brief Runs the C trainer and converts its result.
/// @param X Observations.
/// @param y Targets.
/// @param k Requested centers.
/// @param ridge Ridge.
/// @param width Width selector.
/// @param iterations Lloyd passes.
/// @param seed Seed.
/// @param o Policies.
/// @param capture Record histories.
/// @return The run.
RBFTrainingRun train(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>&              y,
    std::size_t                             k,
    double                                  ridge,
    double                                  width,
    std::size_t                             iterations,
    std::uint64_t                           seed,
    const RBFTrainingOptions&               o,
    bool                                    capture) {
  check_shape(X, y);
  const Rows                          rows(X);
  const auto                          c = c_options(o);
  datamunge_algorithms_RBFTrainingRun r{};
  base::check(datamunge_algorithms_rbf_train(rows.ptr.data(), rows.width.data(), X.size(), y.data(), k, ridge,
                                             width, iterations, seed, &c, capture, &r));
  struct Owner {
    datamunge_algorithms_RBFTrainingRun* p;
    ~Owner() { datamunge_algorithms_RBFTrainingRun_free(p); }
  } owner{&r};
  const std::size_t K = r.model.count, d = r.model.dimension, n = r.observations, m = K + 1;
  RBFTrainingRun    out;
  out.model = convert(r.model);
  if (r.initial_centers)
    out.initial_centers = nest(r.initial_centers, K, d);
  out.passes.reserve(r.pass_count);
  for (std::size_t p = 0; p < r.pass_count; ++p) {
    RBFKmeansPass pass;
    pass.iteration = p;
    pass.before    = nest(r.pass_before + p * K * d, K, d);
    pass.assignments.assign(r.pass_assignments + p * n, r.pass_assignments + (p + 1) * n);
    pass.counts.assign(r.pass_counts + p * K, r.pass_counts + (p + 1) * K);
    pass.after = nest(r.pass_after + p * K * d, K, d);
    out.passes.push_back(std::move(pass));
  }
  if (r.design) {
    out.design        = nest(r.design, n, m);
    out.normal_matrix = nest(r.normal_matrix, m, m);
    out.rhs.assign(r.rhs, r.rhs + m);
  }
  out.distance_tests = r.distance_tests;
  return out;
}
} // namespace
RBFTrainingRun rbf_train_run(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>&              y,
    std::size_t                             k,
    double                                  ridge,
    double                                  width,
    std::size_t                             iterations,
    std::uint64_t                           seed,
    const RBFTrainingOptions&               o) {
  return train(X, y, k, ridge, width, iterations, seed, o, false);
}
RBFTrainingRun rbf_train_trace(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>&              y,
    std::size_t                             k,
    double                                  ridge,
    double                                  width,
    std::size_t                             iterations,
    std::uint64_t                           seed,
    const RBFTrainingOptions&               o) {
  return train(X, y, k, ridge, width, iterations, seed, o, true);
}
RBFNetwork rbf_train(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>&              y,
    std::size_t                             k,
    double                                  ridge,
    double                                  width,
    std::size_t                             iterations,
    std::uint64_t                           seed) {
  return rbf_train_run(X, y, k, ridge, width, iterations, seed).model;
}
RBFNetwork rbf_fit_output(
    const std::vector<std::vector<double>>& X,
    const std::vector<double>&              y,
    const std::vector<std::vector<double>>& centers,
    double                                  width,
    double                                  ridge,
    const RBFTrainingOptions&               options) {
  check_shape(X, y);
  const Rows                      rows(X), cs(centers);
  const auto                      c = c_options(options);
  datamunge_algorithms_RBFNetwork m{};
  base::check(datamunge_algorithms_rbf_fit_output(rows.ptr.data(), rows.width.data(), X.size(), y.data(),
                                                  cs.ptr.data(), cs.width.data(), centers.size(), width, ridge, &c,
                                                  &m));
  struct Owner {
    datamunge_algorithms_RBFNetwork* p;
    ~Owner() { datamunge_algorithms_RBFNetwork_free(p); }
  } owner{&m};
  return convert(m);
}
double rbf_predict(const RBFNetwork& net, const std::vector<double>& x) {
  const Rows cs(net.centers);
  double     out = 0;
  base::check(datamunge_algorithms_rbf_predict(cs.ptr.data(), cs.width.data(), net.centers.size(),
                                               net.weights.data(), net.weights.size(), net.width, net.bias,
                                               x.data(), x.size(), &out));
  return out;
}
RBFExampleData rbf_example_data(std::uint64_t seed) {
  std::vector<double> input(61), target(61), grid(201), truth(201);
  base::check(datamunge_algorithms_rbf_example_data(seed, input.data(), target.data(), grid.data(), truth.data()));
  RBFExampleData data;
  data.input.reserve(61);
  for (double x : input)
    data.input.push_back({x});
  data.target = std::move(target);
  data.grid   = std::move(grid);
  data.truth  = std::move(truth);
  return data;
}
} // namespace datamunge::algorithms
