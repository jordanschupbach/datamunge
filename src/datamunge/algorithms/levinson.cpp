/// @file levinson.cpp
/// @brief C++ API over the C Levinson recursion (datamunge/algorithms/levinson.h).
#include <datamunge/algorithms/levinson.h>
#include <datamunge/algorithms/levinson.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Requires matched lengths.
/// @param row First row.
/// @param rhs Right-hand side.
/// @throws std::invalid_argument On mismatch.
void shapes(const std::vector<double>& row, const std::vector<double>& rhs) {
  if (row.size() != rhs.size())
    throw std::invalid_argument("Levinson matched shapes required");
}
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
LevinsonAnalysis convert(const datamunge_algorithms_LevinsonAnalysis& a) {
  LevinsonAnalysis out;
  out.solution.assign(a.solution, a.solution + a.solution_size);
  out.solved          = a.solved;
  out.breakdown_order = a.breakdown_order;
  out.work            = {a.work.completed_orders, a.work.dot_products, a.work.vector_updates};
  return out;
}
} // namespace
std::vector<double> levinson_solve(const std::vector<double>& row, const std::vector<double>& rhs) {
  auto a = levinson_analyze(row, rhs);
  if (!a.solved)
    throw std::domain_error("Levinson exact-zero leading-block breakdown");
  return std::move(a.solution);
}
LevinsonAnalysis levinson_analyze(const std::vector<double>& row, const std::vector<double>& rhs) {
  shapes(row, rhs);
  datamunge_algorithms_LevinsonAnalysis a{};
  base::check(datamunge_algorithms_levinson_analyze(row.data(), rhs.data(), row.size(), &a));
  struct Owner {
    datamunge_algorithms_LevinsonAnalysis* p;
    ~Owner() { datamunge_algorithms_LevinsonAnalysis_free(p); }
  } owner{&a};
  return convert(a);
}
LevinsonTrace levinson_trace(
    const std::vector<double>& row,
    const std::vector<double>& rhs,
    std::size_t                max_entries) {
  shapes(row, rhs);
  datamunge_algorithms_LevinsonTrace t{};
  base::check(datamunge_algorithms_levinson_trace(row.data(), rhs.data(), row.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LevinsonTrace* p;
    ~Owner() { datamunge_algorithms_LevinsonTrace_free(p); }
  } owner{&t};
  LevinsonTrace out;
  out.first_row = row;
  out.rhs       = rhs;
  out.attempts.reserve(t.attempt_count);
  for (std::size_t i = 0; i < t.attempt_count; ++i) {
    const auto& a = t.attempts[i];
    out.attempts.push_back({a.order, a.forward_error, a.backward_error, a.solution_error, a.denominator});
  }
  out.states.reserve(t.state_count);
  for (std::size_t k = 1; k <= t.state_count; ++k) {
    const std::size_t off = (k - 1) * k / 2;
    out.states.push_back({k,
                          {t.forward + off, t.forward + off + k},
                          {t.backward + off, t.backward + off + k},
                          {t.solution + off, t.solution + off + k}});
  }
  out.analysis         = convert(t.analysis);
  out.captured_entries = t.captured_entries;
  return out;
}
std::vector<std::vector<double>> symmetric_toeplitz_matrix(const std::vector<double>& row) {
  double* m = nullptr;
  base::check(datamunge_algorithms_symmetric_toeplitz_matrix(row.data(), row.size(), &m));
  base::CBuffer<double>            owner(m);
  const auto                       n = row.size();
  std::vector<std::vector<double>> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(m + i * n, m + (i + 1) * n);
  return out;
}
LevinsonResidual levinson_residual(
    const std::vector<double>& row,
    const std::vector<double>& rhs,
    const std::vector<double>& x) {
  if (row.size() != rhs.size() || row.size() != x.size())
    throw std::invalid_argument("Toeplitz residual matched shapes");
  datamunge_algorithms_LevinsonResidual r{};
  base::check(datamunge_algorithms_levinson_residual(row.data(), rhs.data(), x.data(), row.size(), &r));
  return {r.infinity_norm, r.backward_error};
}
} // namespace datamunge::algorithms
