/// @file wildcard.cpp
/// @brief Restricted-glob matching, traces, prefix DP, its plot and string-column filtering
///        (wrappers over the C API in wildcard.h; the DataFrame marshalling stays here).
#include <datamunge/algorithms/wildcard.hpp>

#include <datamunge/algorithms/wildcard.h>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::algorithms {

namespace {

struct Free {
  void operator()(void* p) const noexcept { datamunge_free(p); }
};

} // namespace

bool wildcard_match(const std::string& text, const std::string& pattern) {
  return datamunge_algorithms_wildcard_match(base::text(text), base::text(pattern));
}

WildcardMatchStats wildcard_match_stats(const std::string& text, const std::string& pattern) {
  datamunge_algorithms_WildcardMatchStats c{};
  datamunge_algorithms_wildcard_match_stats(base::text(text), base::text(pattern), &c);
  return {c.matched, c.steps, c.literal_tests, c.question_matches, c.star_steps, c.retries};
}

dstruct::DataFrame wildcard_match_trace(const std::string& text, const std::string& pattern,
                                        std::size_t max_events) {
  datamunge_algorithms_WildcardEvent* raw = nullptr;
  std::size_t count = 0;
  base::check(datamunge_algorithms_wildcard_match_trace(base::text(text), base::text(pattern), max_events, &raw,
                                                        &count));
  const std::unique_ptr<datamunge_algorithms_WildcardEvent, Free> events(raw);
  std::vector<std::string> action;
  std::vector<double> id, bi, bj, ai, aj, star, mark, comparisons;
  for (std::size_t k = 0; k < count; ++k) {
    const auto& event = raw[k];
    id.push_back(id.size());
    action.push_back(datamunge_algorithms_wildcard_action_name(event.action));
    bi.push_back(event.before_i);
    bj.push_back(event.before_j);
    ai.push_back(event.after_i);
    aj.push_back(event.after_j);
    star.push_back(event.star == std::string::npos ? -1.0 : double(event.star));
    mark.push_back(event.mark);
    comparisons.push_back(event.literal_tests);
  }
  dstruct::DataFrame out;
  out.add_column("event", id);
  out.add_column("action", action);
  out.add_column("text_before", bi);
  out.add_column("pattern_before", bj);
  out.add_column("text_after", ai);
  out.add_column("pattern_after", aj);
  out.add_column("star_after", star);
  out.add_column("mark_after", mark);
  out.add_column("literal_tests", comparisons);
  return out;
}

dstruct::DataFrame wildcard_dp_table(const std::string& text, const std::string& pattern, std::size_t max_cells) {
  unsigned char* raw = nullptr;
  std::size_t cells = 0;
  base::check(datamunge_algorithms_wildcard_dp_table(base::text(text), base::text(pattern), max_cells, &raw, &cells));
  const std::unique_ptr<unsigned char, Free> reachable(raw);
  const std::size_t stride = pattern.size() + 1;
  std::vector<double> i, j, state;
  i.reserve(cells);
  j.reserve(cells);
  state.reserve(cells);
  for (std::size_t r = 0; r <= text.size(); ++r)
    for (std::size_t c = 0; c <= pattern.size(); ++c) {
      i.push_back(r);
      j.push_back(c);
      state.push_back(raw[r * stride + c]);
    }
  dstruct::DataFrame out;
  out.add_column("text_prefix", i);
  out.add_column("pattern_prefix", j);
  out.add_column("reachable", state);
  return out;
}

graphics::RPlot wildcard_dp_plot(const std::string& text, const std::string& pattern, std::size_t max_cells) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_algorithms_wildcard_dp_plot(b.c(), base::text(text), base::text(pattern), max_cells));
  return plot;
}

dstruct::DataFrame wildcard_summary(const dstruct::DataFrame& data, const std::string& column,
                                    const std::vector<std::string>& patterns) {
  const auto& strings = data.get_column<std::string>(column);
  std::vector<datamunge_text> texts;
  for (std::size_t i = 0; i < data.nrows(); ++i)
    if (!strings.is_null(i)) texts.push_back(base::text(strings.at(i)));
  std::vector<double> evaluated, skipped, matches, bytes, steps, comparisons, retries;
  for (const auto& pattern : patterns) {
    datamunge_algorithms_WildcardSummary s{};
    datamunge_algorithms_wildcard_summary(texts.data(), texts.size(), base::text(pattern), &s);
    evaluated.push_back(s.evaluated);
    skipped.push_back(data.nrows() - s.evaluated);
    matches.push_back(s.matches);
    bytes.push_back(s.text_bytes);
    steps.push_back(s.steps);
    comparisons.push_back(s.literal_tests);
    retries.push_back(s.retries);
  }
  dstruct::DataFrame out;
  out.add_column("pattern", patterns);
  out.add_column("input_rows", std::vector<double>(patterns.size(), data.nrows()));
  out.add_column("evaluated_rows", evaluated);
  out.add_column("skipped_rows", skipped);
  out.add_column("matches", matches);
  out.add_column("text_bytes", bytes);
  out.add_column("steps", steps);
  out.add_column("literal_tests", comparisons);
  out.add_column("retries", retries);
  return out;
}

dstruct::DataFrame wildcard_filter(const dstruct::DataFrame& data, const std::string& column,
                                   const std::string& pattern) {
  const auto& strings = data.get_column<std::string>(column);
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < data.nrows(); ++i)
    if (!strings.is_null(i) && wildcard_match(strings.at(i), pattern)) rows.push_back(i);
  return data.take_rows(rows);
}

} // namespace datamunge::algorithms
