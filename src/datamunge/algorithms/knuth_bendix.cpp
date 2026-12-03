/// @file knuth_bendix.cpp
/// @brief C++ API over the C Knuth-Bendix kernels (datamunge/algorithms/knuth_bendix.h).
#include <datamunge/algorithms/knuth_bendix.h>
#include <datamunge/algorithms/knuth_bendix.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed C views of C++ rules.
/// @param rules The C++ rules.
/// @return The C rules (valid while @p rules lives).
std::vector<datamunge_algorithms_RewriteRule> to_c(const std::vector<RewriteRule>& rules) {
  std::vector<datamunge_algorithms_RewriteRule> out;
  out.reserve(rules.size());
  for (const auto& r : rules)
    out.push_back({base::text(r.lhs), base::text(r.rhs)});
  return out;
}
/// @brief Copies C text.
/// @param t The text.
/// @return The string.
std::string str(datamunge_text t) {
  return t.size ? std::string(t.data, t.size) : std::string();
}
} // namespace

KnuthBendixResult knuth_bendix(
    const std::vector<std::pair<std::string, std::string>>& equations,
    int                                                     max_rules) {
  std::vector<datamunge_algorithms_RewriteRule> eq;
  eq.reserve(equations.size());
  for (const auto& [l, r] : equations)
    eq.push_back({base::text(l), base::text(r)});
  datamunge_algorithms_KnuthBendixResult res{};
  base::check(datamunge_algorithms_knuth_bendix(eq.data(), eq.size(), max_rules, &res));
  struct Owner {
    datamunge_algorithms_KnuthBendixResult* p;
    ~Owner() { datamunge_algorithms_KnuthBendixResult_free(p); }
  } owner{&res};
  KnuthBendixResult out;
  out.rules.reserve(res.rule_count);
  for (std::size_t i = 0; i < res.rule_count; ++i)
    out.rules.push_back({str(res.rules[i].lhs), str(res.rules[i].rhs)});
  out.complete = res.complete;
  return out;
}

std::string kb_normal_form(const std::string& word, const std::vector<RewriteRule>& rules) {
  const auto  c   = to_c(rules);
  char*       out = nullptr;
  std::size_t n   = 0;
  base::check(datamunge_algorithms_kb_normal_form(base::text(word), c.data(), c.size(), &out, &n));
  base::CBuffer<char> owned(out);
  return std::string(out, n);
}

KBRewriteTrace kb_rewrite_trace(
    const std::string&              word,
    const std::vector<RewriteRule>& rules,
    std::size_t                     max_entries) {
  const auto                          c = to_c(rules);
  datamunge_algorithms_KBRewriteTrace t{};
  base::check(datamunge_algorithms_kb_rewrite_trace(base::text(word), c.data(), c.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_KBRewriteTrace* p;
    ~Owner() { datamunge_algorithms_KBRewriteTrace_free(p); }
  } owner{&t};
  KBRewriteTrace out;
  out.start = word;
  out.rules = rules;
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back({s.rule_index, s.position, str(s.before), str(s.after)});
  }
  out.normal_form      = str(t.normal_form);
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
