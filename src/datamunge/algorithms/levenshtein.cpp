/// @file levenshtein.cpp
/// @brief C++ API over the C Levenshtein kernel (datamunge/algorithms/levenshtein.h).
#include <datamunge/algorithms/levenshtein.h>
#include <datamunge/algorithms/levenshtein.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis.
/// @param a The C analysis.
/// @return The C++ analysis.
LevenshteinAnalysis convert(const datamunge_algorithms_LevenshteinAnalysis& a) {
  return {a.distance, {a.work.rows, a.work.cells, a.work.equalities, a.work.traceback_moves}};
}
} // namespace
std::size_t levenshtein_distance(const std::string& a, const std::string& b) {
  return levenshtein_analyze(a, b).distance;
}
LevenshteinAnalysis levenshtein_analyze(const std::string& a, const std::string& b) {
  datamunge_algorithms_LevenshteinAnalysis r{};
  base::check(datamunge_algorithms_levenshtein_analyze(base::text(a), base::text(b), &r));
  return convert(r);
}
LevenshteinTrace
levenshtein_trace(const std::string& a, const std::string& b, std::size_t max_entries) {
  datamunge_algorithms_LevenshteinTrace t{};
  base::check(datamunge_algorithms_levenshtein_trace(base::text(a), base::text(b), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LevenshteinTrace* p;
    ~Owner() { datamunge_algorithms_LevenshteinTrace_free(p); }
  } owner{&t};
  LevenshteinTrace out;
  out.rows_are_a   = t.rows_are_a;
  out.row_bytes    = t.rows_are_a ? a : b;
  out.column_bytes = t.rows_are_a ? b : a;
  out.table.reserve(t.rows);
  for (std::size_t i = 0; i < t.rows; ++i)
    out.table.emplace_back(t.table + i * t.cols, t.table + (i + 1) * t.cols);
  out.path.reserve(t.path_length);
  for (std::size_t i = 0; i < t.path_length; ++i) {
    const auto& e = t.path[i];
    out.path.push_back({e.row, e.column, e.next_row, e.next_column, e.cost});
  }
  out.analysis         = convert(t.analysis);
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
