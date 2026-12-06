/// @file hungarian_analysis.cpp
/// @brief C++ matrix and diagram adapters for native assignment diagnostics.
#include <datamunge/algorithms/hungarian_analysis.h>

#include <datamunge/algorithms/hungarian_analysis.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

using Matrix = std::vector<std::vector<double>>;

/// @brief Borrow row lengths for the native square-matrix checks.
std::vector<datamunge_cvec_f64> rows(const Matrix& costs) {
  std::vector<datamunge_cvec_f64> out;
  out.reserve(costs.size());
  for (const auto& row : costs)
    out.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
  return out;
}

/// @brief Borrow the reported assignment and potentials independently.
datamunge_algorithms_AssignmentCandidate candidate(const AssignmentRun& run) {
  return {
      datamunge_cvec_sz_of(run.result.assignment.data(), run.result.assignment.size()),
      datamunge_cvec_f64_of(run.row_potentials.data(), run.row_potentials.size()),
      datamunge_cvec_f64_of(run.column_potentials.data(), run.column_potentials.size()),
      run.result.cost};
}

/// @brief Copy the native row-major fixture into independently owned C++ rows.
Matrix copy(const double* values, std::size_t n) {
  Matrix out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.emplace_back(values + i * n, values + (i + 1) * n);
  return out;
}

} // namespace

Matrix assignment_example_costs() {
  const auto native = datamunge_algorithms_assignment_example_costs();
  return copy(native.data, native.rows);
}

Matrix assignment_work_costs(std::size_t n, bool all_tied, std::size_t max_cells) {
  double* values = nullptr;
  base::check(datamunge_algorithms_assignment_work_costs(n, all_tied, max_cells, &values));
  const base::CBuffer<double> owner(values);
  return copy(values, n);
}

AssignmentDiagnostics assignment_diagnostics(const Matrix& costs, const AssignmentRun& run) {
  const auto                                 borrowed = rows(costs);
  datamunge_algorithms_AssignmentDiagnostics native{};
  base::check(datamunge_algorithms_assignment_diagnostics(
      borrowed.data(), borrowed.size(), candidate(run), &native));
  return {
      native.primal,
      native.dual,
      native.gap,
      native.minimum_slack,
      native.maximum_matched_residual};
}

graphics::Diagram
assignment_diagram(const Matrix& costs, const AssignmentRun& run, std::size_t max_rows) {
  const auto              borrowed = rows(costs);
  datamunge_plot_Diagram* diagram  = nullptr;
  base::check(datamunge_algorithms_assignment_diagram(
      borrowed.data(), borrowed.size(), candidate(run), max_rows, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
