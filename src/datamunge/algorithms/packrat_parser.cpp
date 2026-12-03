/// @file packrat_parser.cpp
/// @brief C++ wrappers over the C validated PEG grammar and packrat recognizer (packrat_parser.h).
#include <datamunge/algorithms/packrat_parser.h>
#include <datamunge/algorithms/packrat_parser.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
PegExpr peg_lit(std::string s) {
  return {PegOp::Literal, std::move(s), {}};
}
PegExpr peg_ref(std::string name) {
  return {PegOp::Ref, std::move(name), {}};
}
PegExpr peg_seq(std::vector<PegExpr> es) {
  return {PegOp::Seq, "", std::move(es)};
}
PegExpr peg_choice(std::vector<PegExpr> es) {
  return {PegOp::Choice, "", std::move(es)};
}
PegExpr peg_star(PegExpr e) {
  return {PegOp::Star, "", {std::move(e)}};
}
PegExpr peg_plus(PegExpr e) {
  return {PegOp::Plus, "", {std::move(e)}};
}
PegExpr peg_opt(PegExpr e) {
  return {PegOp::Opt, "", {std::move(e)}};
}
PegExpr peg_and(PegExpr e) {
  return {PegOp::And, "", {std::move(e)}};
}
PegExpr peg_not(PegExpr e) {
  return {PegOp::Not, "", {std::move(e)}};
}
namespace {
/// @brief Lay out @p e at @p index with its children as a contiguous block.
void lay(const PegExpr& e, std::size_t index, std::vector<datamunge_algorithms_PegNode>& nodes) {
  const auto first = nodes.size();
  nodes[index]     = {static_cast<int>(e.op), base::text(e.text), first, e.children.size()};
  nodes.resize(first + e.children.size());
  for (std::size_t k = 0; k < e.children.size(); ++k)
    lay(e.children[k], first + k, nodes);
}
/// @brief Convert a C run.
PackratRun run_of(const datamunge_algorithms_PackratRun& r) {
  return {r.accepted,
          r.matched_prefix,
          r.end,
          r.completed,
          r.rule_evaluations,
          r.memo_hits,
          r.expression_evaluations,
          r.max_depth};
}
} // namespace
PackratParser::PackratParser(
    std::map<std::string, PegExpr> rules,
    std::string                    start,
    PackratOptions                 options) {
  std::vector<datamunge_algorithms_PegRule> c_rules;
  std::vector<datamunge_algorithms_PegNode> nodes;
  c_rules.reserve(rules.size());
  for (const auto& [name, root] : rules) {
    const auto index = nodes.size();
    nodes.emplace_back();
    lay(root, index, nodes);
    c_rules.push_back({base::text(name), index});
  }
  datamunge_algorithms_PackratGrammar* g = nullptr;
  base::check(datamunge_algorithms_PackratGrammar_create(
      c_rules.data(), c_rules.size(), nodes.data(), nodes.size(), base::text(start),
      {options.max_input_bytes, options.max_grammar_nodes, options.max_rule_evaluations,
       options.max_expression_evaluations, options.max_recursion_depth, options.max_trace_entries},
      &g));
  grammar_.reset(g, datamunge_algorithms_PackratGrammar_free);
}
bool PackratParser::parse(const std::string& input) {
  datamunge_algorithms_PackratRun r{};
  const auto st = datamunge_algorithms_packrat_parse(grammar_.get(), base::text(input), &r, nullptr);
  last_         = run_of(r);
  base::check(st);
  return last_.accepted;
}
PackratTrace PackratParser::parse_trace(const std::string& input) {
  datamunge_algorithms_PackratRun   r{};
  datamunge_algorithms_PackratTrace c{};
  const auto st = datamunge_algorithms_packrat_parse(grammar_.get(), base::text(input), &r, &c);
  last_         = run_of(r);
  base::check(st);
  struct Free {
    datamunge_algorithms_PackratTrace* t;
    ~Free() { datamunge_algorithms_PackratTrace_free(t); }
  } guard{&c};
  auto name = [&](std::size_t id) {
    const auto t = datamunge_algorithms_PackratGrammar_rule_name(grammar_.get(), id);
    return std::string(t.data, t.size);
  };
  PackratTrace t;
  t.input = input;
  t.run   = last_;
  t.events.reserve(c.events_size);
  for (std::size_t i = 0; i < c.events_size; ++i) {
    const auto& e = c.events[i];
    t.events.push_back(
        {static_cast<PackratEventKind>(e.kind),
         name(e.rule),
         static_cast<PegOp>(e.op),
         e.position,
         e.matched,
         e.end,
         e.alternative,
         e.expression,
         e.depth});
  }
  t.memo.reserve(c.memo_size);
  for (std::size_t i = 0; i < c.memo_size; ++i)
    t.memo.push_back({name(c.memo[i].rule), c.memo[i].position, c.memo[i].matched, c.memo[i].end});
  t.captured_entries = c.captured_entries;
  return t;
}
long PackratParser::rule_calls() const noexcept {
  return static_cast<long>(last_.rule_evaluations);
}
long PackratParser::memo_hits() const noexcept {
  return static_cast<long>(last_.memo_hits);
}
PackratRun PackratParser::last_run() const noexcept {
  return last_;
}
std::map<std::string, PegExpr> packrat_anbn_rules() {
  return {
      {"S",
       peg_choice(
           {peg_seq({peg_lit("a"), peg_ref("S"), peg_lit("b")}),
            peg_seq({peg_lit("a"), peg_lit("b")})})}};
}
std::map<std::string, PegExpr> packrat_negative_lookahead_rules() {
  return {{"Start", peg_seq({peg_plus(peg_lit("a")), peg_not(peg_lit("c"))})}};
}
std::map<std::string, PegExpr> packrat_reuse_rules() {
  return {
      {"S",
       peg_choice({peg_seq({peg_ref("A"), peg_lit("b")}), peg_seq({peg_ref("A"), peg_lit("c")})})},
      {"A", peg_plus(peg_lit("a"))}};
}
std::map<std::string, PegExpr> packrat_quadratic_rules() {
  return {
      {"S",
       peg_seq({peg_star(peg_seq({peg_and(peg_ref("A")), peg_lit("a")})), peg_not(peg_lit("a"))})},
      {"A", peg_star(peg_lit("a"))}};
}
std::string packrat_balanced_input(std::size_t n, std::size_t max_bytes) {
  char* out = nullptr;
  base::check(datamunge_algorithms_packrat_balanced_input(n, max_bytes, &out));
  return base::take_string(out);
}
} // namespace datamunge::algorithms
