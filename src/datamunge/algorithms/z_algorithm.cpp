/// @file z_algorithm.cpp
/// @brief C++ wrappers over the C Z-algorithm API (datamunge/algorithms/z_algorithm.h).
#include <datamunge/algorithms/z_algorithm.h>
#include <datamunge/algorithms/z_algorithm.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Frees C Z-array stats on scope exit.
struct ZArrayGuard {
  datamunge_algorithms_ZArrayStats s{};
  ~ZArrayGuard() { datamunge_algorithms_ZArrayStats_free(&s); }
};
/// @brief Frees C search stats on scope exit.
struct ZSearchGuard {
  datamunge_algorithms_ZSearchStats s{};
  ~ZSearchGuard() { datamunge_algorithms_ZSearchStats_free(&s); }
};
} // namespace
ZArrayStats z_array_stats(const std::string& s) {
  ZArrayGuard g;
  base::check(datamunge_algorithms_z_array_stats(base::text(s), &g.s));
  ZArrayStats out;
  out.values.assign(g.s.values, g.s.values + g.s.size);
  out.comparisons            = g.s.comparisons;
  out.successful_comparisons = g.s.successful_comparisons;
  out.box_reuses             = g.s.box_reuses;
  return out;
}
std::vector<std::size_t> z_array(const std::string& s) {
  return z_array_stats(s).values;
}
dstruct::DataFrame z_array_trace(const std::string& s) {
  const std::size_t   n = s.size();
  std::vector<double> buf(DATAMUNGE_ALGORITHMS_Z_TRACE_COLUMNS * n);
  base::check(datamunge_algorithms_z_array_trace(base::text(s), buf.data()));
  static const char* names[] = {
      "position",
      "symbol_code",
      "z",
      "seed",
      "left_before",
      "right_before",
      "left_after",
      "right_after",
      "comparisons"};
  dstruct::DataFrame out;
  for (std::size_t k = 0; k < DATAMUNGE_ALGORITHMS_Z_TRACE_COLUMNS; ++k)
    out.add_column(
        names[k],
        std::vector<double>(
            buf.begin() + static_cast<std::ptrdiff_t>(k * n),
            buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * n)));
  return out;
}
ZSearchStats z_search_stats(const std::string& text, const std::string& pattern) {
  ZSearchGuard g;
  base::check(datamunge_algorithms_z_search_stats(base::text(text), base::text(pattern), &g.s));
  ZSearchStats out;
  out.positions.assign(g.s.positions, g.s.positions + g.s.count);
  out.comparisons       = g.s.comparisons;
  out.processed_symbols = g.s.processed_symbols;
  out.box_reuses        = g.s.box_reuses;
  return out;
}
std::vector<std::size_t> z_search(const std::string& text, const std::string& pattern) {
  return z_search_stats(text, pattern).positions;
}
dstruct::DataFrame z_search_summary(
    const dstruct::DataFrame&       frame,
    const std::string&              column,
    const std::vector<std::string>& patterns) {
  const auto&                 texts = frame.get_column<std::string>(column);
  const std::size_t           nrows = frame.nrows(), np = patterns.size();
  std::vector<datamunge_text> ctexts(nrows), cpatterns(np);
  for (std::size_t r = 0; r < nrows; ++r)
    ctexts[r] = base::text(texts.values()[r]);
  for (std::size_t p = 0; p < np; ++p)
    cpatterns[p] = base::text(patterns[p]);
  std::vector<double> buf(DATAMUNGE_ALGORITHMS_Z_SUMMARY_COLUMNS * np);
  base::check(datamunge_algorithms_z_search_summary(
      ctexts.data(), texts.validity().data(), nrows, cpatterns.data(), np, buf.data()));
  static const char* names[] = {
      "records",
      "text_bytes",
      "matches",
      "matched_records",
      "comparisons",
      "processed_symbols",
      "comparison_bound",
      "box_reuses"};
  dstruct::DataFrame out;
  out.add_column("pattern", patterns);
  for (std::size_t k = 0; k < DATAMUNGE_ALGORITHMS_Z_SUMMARY_COLUMNS; ++k)
    out.add_column(
        names[k],
        std::vector<double>(
            buf.begin() + static_cast<std::ptrdiff_t>(k * np),
            buf.begin() + static_cast<std::ptrdiff_t>((k + 1) * np)));
  return out;
}
} // namespace datamunge::algorithms
