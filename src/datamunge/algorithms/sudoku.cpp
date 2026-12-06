/// @file sudoku.cpp
/// @brief C++ ownership and scene adapters for native Sudoku operations.
#include <datamunge/algorithms/sudoku.h>

#include <array>
#include <datamunge/algorithms/sudoku.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::algorithms::sudoku {
namespace {

using Domains = std::vector<std::vector<int>>;

/// @brief Borrow each variable-length row for the native call.
std::vector<datamunge_algorithms_ExactCoverRow> views(const Domains& domains) {
  std::vector<datamunge_algorithms_ExactCoverRow> out;
  out.reserve(domains.size());
  for (const auto& row : domains)
    out.push_back({row.data(), row.size()});
  return out;
}

/// @brief Copy compressed native domains, preserving candidate order.
Domains own_domains(const int* values, const std::size_t* offsets, std::size_t size) {
  Domains out(size);
  for (std::size_t i = 0; i < size; ++i)
    if (offsets[i] != offsets[i + 1])
      out[i].assign(values + offsets[i], values + offsets[i + 1]);
  return out;
}

} // namespace

Domains domains(const std::string& puzzle) {
  std::array<int, 729>        values;
  std::array<std::size_t, 82> offsets;
  base::check(
      datamunge_algorithms_sudoku_domains(base::text(puzzle), values.data(), offsets.data()));
  return own_domains(values.data(), offsets.data(), 81);
}

std::vector<int> peers(int cell) {
  std::array<int, 20> out;
  base::check(datamunge_algorithms_sudoku_peers(cell, out.data()));
  return {out.begin(), out.end()};
}

std::vector<std::pair<int, int>> arcs() {
  std::array<datamunge_algorithms_Ac3Arc, 1620> native;
  datamunge_algorithms_sudoku_arcs(native.data());
  std::vector<std::pair<int, int>> out;
  out.reserve(native.size());
  for (const auto& a : native)
    out.emplace_back(a.i, a.j);
  return out;
}

bool compatible(int, int a, int, int b) {
  return datamunge_algorithms_sudoku_compatible(a, b);
}

Ac3Result propagate(const std::string& puzzle) {
  datamunge_algorithms_Ac3Result native{};
  base::check(datamunge_algorithms_sudoku_propagate(base::text(puzzle), &native));
  const base::Handle<datamunge_algorithms_Ac3Result, datamunge_algorithms_Ac3Result_free> owner(
      &native);
  Ac3Result out;
  out.domains    = own_domains(native.values, native.offsets, native.variable_count);
  out.consistent = native.consistent;
  out.revisions  = native.revisions;
  out.removals   = native.removals;
  out.checks     = native.checks;
  if (native.candidate_count)
    out.candidates.assign(native.candidates, native.candidates + native.candidate_count);
  return out;
}

std::string to_string(const Domains& domains) {
  const auto rows = views(domains);
  char       text[82];
  base::check(datamunge_algorithms_sudoku_to_string(rows.data(), rows.size(), text));
  return {text, 81};
}

long long candidates(const Domains& domains) {
  const auto rows = views(domains);
  long long  result{};
  base::check(
      datamunge_algorithms_sudoku_domain_counts(rows.data(), rows.size(), &result, nullptr));
  return result;
}

int solved_cells(const Domains& domains) {
  const auto rows = views(domains);
  int        result{};
  base::check(
      datamunge_algorithms_sudoku_domain_counts(rows.data(), rows.size(), nullptr, &result));
  return result;
}

bool is_solution(const std::string& puzzle, const std::string& grid) {
  bool result{};
  base::check(
      datamunge_algorithms_sudoku_is_solution(base::text(puzzle), base::text(grid), &result));
  return result;
}

std::optional<std::string> solve(const std::string& puzzle) {
  char solution[82];
  bool solved{};
  base::check(datamunge_algorithms_sudoku_solve(base::text(puzzle), &solved, solution));
  if (solved)
    return std::string(solution, 81);
  return std::nullopt;
}

graphics::RPlot board(
    const Domains&          domains,
    const std::string&      puzzle,
    const std::vector<int>& highlight,
    int                     pixels) {
  const auto                rows = views(domains);
  auto                      plot = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_sudoku_board(
      rows.data(),
      rows.size(),
      base::text(puzzle),
      highlight.data(),
      highlight.size(),
      pixels,
      builder.c()));
  return plot;
}

} // namespace datamunge::algorithms::sudoku
