/// @file power_iteration.cpp
/// @brief C++ API over the C power iteration (datamunge/algorithms/power_iteration.h).
#include <datamunge/algorithms/power_iteration.h>
#include <datamunge/algorithms/power_iteration.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of a nested matrix (no copy).
struct Rows {
  std::vector<const double*> data;   ///< Row pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p m.
  /// @param m The rows.
  explicit Rows(const std::vector<std::vector<double>>& m) {
    data.reserve(m.size());
    widths.reserve(m.size());
    for (const auto& row : m) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};
/// @brief Converts C options.
/// @param o The C++ options.
/// @return The C options.
datamunge_algorithms_PowerIterationOptions copts(const PowerIterationOptions& o) {
  return {o.max_iterations, o.max_trace_entries};
}
/// @brief Copies a C run (not released here).
/// @param c The C run.
/// @return The C++ run.
PowerIterationRun to_run(const datamunge_algorithms_PowerIterationRun& c) {
  PowerIterationRun r;
  r.pair.value = c.value;
  r.pair.vector.assign(c.vector, c.vector + c.n);
  r.residual_norm   = c.residual_norm;
  r.attempts        = c.attempts;
  r.accepted        = c.accepted;
  r.matvec_calls    = c.matvec_calls;
  r.scalar_products = c.scalar_products;
  r.tiny_product    = c.tiny_product;
  return r;
}
/// @brief Takes ownership of a C run and converts it.
/// @param c The C run (freed here).
/// @return The C++ run.
PowerIterationRun take(datamunge_algorithms_PowerIterationRun& c) {
  struct Owner {
    datamunge_algorithms_PowerIterationRun* p;
    ~Owner() { datamunge_algorithms_PowerIterationRun_free(p); }
  } owner{&c};
  return to_run(c);
}
} // namespace
EigenPair power_iteration(
    const std::vector<std::vector<double>>& matrix,
    int                                     iterations,
    std::uint64_t                           seed) {
  return power_iteration_run(matrix, iterations, seed, {}).pair;
}
PowerIterationRun power_iteration_run(
    const std::vector<std::vector<double>>& matrix,
    int                                     iterations,
    std::uint64_t                           seed,
    PowerIterationOptions                   options) {
  const Rows                             rows(matrix);
  datamunge_algorithms_PowerIterationRun c{};
  base::check(datamunge_algorithms_power_iteration_run(rows.data.data(), rows.widths.data(), matrix.size(), iterations,
                                                       seed, copts(options), &c));
  return take(c);
}
PowerIterationRun power_iteration_from(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<double>&              start,
    int                                     iterations,
    PowerIterationOptions                   options) {
  const Rows                             rows(matrix);
  datamunge_algorithms_PowerIterationRun c{};
  base::check(datamunge_algorithms_power_iteration_from(rows.data.data(), rows.widths.data(), matrix.size(),
                                                        start.data(), start.size(), iterations, copts(options), &c));
  return take(c);
}
PowerIterationTrace power_iteration_trace(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<double>&              start,
    int                                     iterations,
    PowerIterationOptions                   options) {
  const Rows                               rows(matrix);
  datamunge_algorithms_PowerIterationTrace c{};
  base::check(datamunge_algorithms_power_iteration_trace(rows.data.data(), rows.widths.data(), matrix.size(),
                                                         start.data(), start.size(), iterations, copts(options), &c));
  struct Owner {
    datamunge_algorithms_PowerIterationTrace* p;
    ~Owner() { datamunge_algorithms_PowerIterationTrace_free(p); }
  } owner{&c};
  PowerIterationTrace t;
  t.run        = to_run(c.run);
  const auto n = c.run.n;
  t.initial.assign(c.initial, c.initial + n);
  t.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto&   s = c.steps[k];
    const double* b = c.step_vectors + k * 3 * n;
    t.steps.push_back({s.iteration, std::vector<double>(b, b + n), std::vector<double>(b + n, b + 2 * n),
                       std::vector<double>(b + 2 * n, b + 3 * n), s.product_norm, s.rayleigh_before,
                       s.residual_before, s.sign_flipped, s.accepted});
  }
  return t;
}
} // namespace datamunge::algorithms
