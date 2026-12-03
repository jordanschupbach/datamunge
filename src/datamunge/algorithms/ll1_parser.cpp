/// @file ll1_parser.cpp
/// @brief LL(1) construction and parsing (wrapper over datamunge/algorithms/ll1_parser.h).
#include <datamunge/algorithms/ll1_parser.hpp>

#include <datamunge/algorithms/ll1_parser.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

static_assert(static_cast<int>(LL1ParseStatus::Accepted) == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_ACCEPTED);
static_assert(static_cast<int>(LL1ParseStatus::NoEntry) == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_NO_ENTRY);
static_assert(static_cast<int>(LL1ParseStatus::TerminalMismatch) ==
              DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_TERMINAL_MISMATCH);
static_assert(static_cast<int>(LL1ParseStatus::ExtraInput) == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_EXTRA_INPUT);
static_assert(static_cast<int>(LL1ParseStatus::StepLimit) == DATAMUNGE_ALGORITHMS_LL1PARSESTATUS_STEP_LIMIT);
static_assert(static_cast<int>(LL1ParseAction::Expand) == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_EXPAND);
static_assert(static_cast<int>(LL1ParseAction::Match) == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_MATCH);
static_assert(static_cast<int>(LL1ParseAction::Accept) == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_ACCEPT);
static_assert(static_cast<int>(LL1ParseAction::Reject) == DATAMUNGE_ALGORITHMS_LL1PARSEACTION_REJECT);

namespace {
/// @brief Owned copy of a C symbol view.
std::string str(datamunge_text t) { return std::string(t.data ? t.data : "", t.size); }
/// @brief Copies one CSR set of symbol ids into strings.
std::set<std::string> members(const datamunge_algorithms_LL1Build& b, const std::size_t* offsets,
                              const std::size_t* ids, std::size_t s) {
  std::set<std::string> out;
  for (std::size_t k = offsets[s]; k < offsets[s + 1]; ++k) out.emplace_hint(out.end(), str(b.symbols[ids[k]]));
  return out;
}
/// @brief Stack range of a C trace.
std::vector<std::string> stack(const datamunge_algorithms_LL1ParseTrace& t, std::size_t offset, std::size_t count) {
  std::vector<std::string> out;
  out.reserve(count);
  for (std::size_t k = 0; k < count; ++k) out.push_back(str(t.stacks[offset + k]));
  return out;
}
/// @brief Converts C parse counters.
LL1ParseAnalysis analysis(const datamunge_algorithms_LL1ParseAnalysis& a) {
  LL1ParseAnalysis o;
  o.accepted        = a.accepted;
  o.status          = static_cast<LL1ParseStatus>(a.status);
  o.steps           = a.steps;
  o.consumed        = a.consumed;
  o.maximum_stack   = a.maximum_stack;
  o.remaining_stack = a.remaining_stack;
  return o;
}
} // namespace

LL1Parser::LL1Parser(ContextFreeGrammar grammar) : g_(std::move(grammar)) {
  const cfg_detail::Views         v(g_.productions);
  datamunge_algorithms_LL1Build b{};
  base::check(datamunge_algorithms_ll1_build(v.productions.data(), v.productions.size(), base::text(g_.start), &b));
  struct Guard {
    datamunge_algorithms_LL1Build* p; ///< Owned build.
    ~Guard() { datamunge_algorithms_LL1Build_free(p); }
  } guard{&b};
  nonterminals_ = g_.nonterminals();
  for (std::size_t s = 0; s < b.symbol_count; ++s) {
    if (b.kinds[s] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_MARKER)
      continue;
    first_.emplace_hint(first_.end(), str(b.symbols[s]), members(b, b.first_offsets, b.first, s));
    if (b.kinds[s] == DATAMUNGE_ALGORITHMS_LL1SYMBOLKIND_NONTERMINAL)
      follow_.emplace_hint(follow_.end(), str(b.symbols[s]), members(b, b.follow_offsets, b.follow, s));
  }
  for (std::size_t k = 0; k < b.table_count; ++k) {
    const auto& e = b.table[k];
    table_.emplace_hint(table_.end(), std::make_pair(str(b.symbols[e.nonterminal]), str(b.symbols[e.lookahead])),
                        e.production);
  }
  conflicts_.reserve(b.conflict_count);
  for (std::size_t k = 0; k < b.conflict_count; ++k) {
    const auto& c = b.conflicts[k];
    conflicts_.push_back({str(b.symbols[c.nonterminal]), str(b.symbols[c.lookahead]), c.retained, c.incoming});
  }
  build_work_ = {b.work.first_passes,      b.work.follow_passes,  b.work.first_insertions,
                 b.work.follow_insertions, b.work.table_attempts, b.work.conflicts};
}

LL1ParseAnalysis LL1Parser::parse(
    const std::vector<std::string>& tokens,
    std::size_t                     max_steps,
    LL1ParseTrace*                  capture,
    std::size_t                     max_entries) const {
  const cfg_detail::Views     v(g_.productions);
  std::vector<datamunge_text> nts;
  nts.reserve(nonterminals_.size());
  for (const auto& s : nonterminals_) nts.push_back(base::text(s));
  std::vector<datamunge_algorithms_LL1TextEntry> cells;
  cells.reserve(table_.size());
  for (const auto& [key, production] : table_)
    cells.push_back({base::text(key.first), base::text(key.second), production});
  std::vector<datamunge_text> input;
  input.reserve(tokens.size());
  for (const auto& t : tokens) input.push_back(base::text(t));
  datamunge_algorithms_LL1ParseTrace c{};
  base::check(datamunge_algorithms_ll1_parse(v.productions.data(), v.productions.size(), base::text(g_.start),
                                             nts.data(), nts.size(), cells.data(), cells.size(), conflicts_.size(),
                                             input.data(), input.size(), max_steps, capture ? 1 : 0, max_entries,
                                             &c));
  struct Guard {
    datamunge_algorithms_LL1ParseTrace* p; ///< Owned result.
    ~Guard() { datamunge_algorithms_LL1ParseTrace_free(p); }
  } guard{&c};
  if (capture) {
    capture->tokens        = tokens;
    capture->initial_stack = {str(c.initial_stack[0]), str(c.initial_stack[1])};
    capture->events.reserve(c.event_count);
    for (std::size_t k = 0; k < c.event_count; ++k) {
      const auto&   e = c.events[k];
      LL1ParseEvent event;
      event.step         = e.step;
      event.input_offset = e.input_offset;
      event.top          = str(e.top);
      event.lookahead    = str(e.lookahead);
      event.action       = static_cast<LL1ParseAction>(e.action);
      event.production   = e.production;
      event.before       = stack(c, e.before_offset, e.before_count);
      event.after        = stack(c, e.after_offset, e.after_count);
      capture->events.push_back(std::move(event));
    }
    capture->captured_entries = c.captured_entries;
  }
  return analysis(c.analysis);
}

LL1ParseAnalysis LL1Parser::analyze(const std::vector<std::string>& tokens, std::size_t max_steps)
    const {
  return parse(tokens, max_steps, nullptr, 0);
}

bool LL1Parser::recognize(const std::vector<std::string>& tokens) const {
  auto out = analyze(tokens);
  if (out.status == LL1ParseStatus::StepLimit)
    throw std::length_error("LL1 recognition action budget exhausted");
  return out.accepted;
}

LL1ParseTrace LL1Parser::trace(
    const std::vector<std::string>& tokens,
    std::size_t                     max_steps,
    std::size_t                     max_entries) const {
  LL1ParseTrace out;
  out.analysis = parse(tokens, max_steps, &out, max_entries);
  return out;
}

ContextFreeGrammar ll1_expression_grammar(bool left_recursive) {
  ContextFreeGrammar g;
  g.start = "E";
  if (left_recursive)
    g.productions = {
        {"E", {"E", "+", "T"}},
        {"E", {"T"}},
        {"T", {"T", "*", "F"}},
        {"T", {"F"}},
        {"F", {"(", "E", ")"}},
        {"F", {"id"}}};
  else
    g.productions = {
        {"E", {"T", "E'"}},
        {"E'", {"+", "T", "E'"}},
        {"E'", {}},
        {"T", {"F", "T'"}},
        {"T'", {"*", "F", "T'"}},
        {"T'", {}},
        {"F", {"(", "E", ")"}},
        {"F", {"id"}}};
  return g;
}

} // namespace datamunge::algorithms
