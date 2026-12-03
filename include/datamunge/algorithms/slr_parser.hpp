#pragma once

/// \file slr_parser.hpp
/// \brief A Simple LR (SLR(1)) bottom-up shift-reduce parser.
///
/// LR parsers work *bottom-up*: instead of predicting productions from the top like LL, they
/// shift input onto a stack and *reduce* a matched right-hand side to its nonterminal once the
/// whole thing is on top. The engine is a DFA over *LR(0) items* -- productions with a dot,
/// \f$A\to\alpha\bullet\beta\f$ -- whose states are built by *closure* (a dot before a
/// nonterminal \f$B\f$ pulls in every \f$B\to\bullet\gamma\f$) and *goto* (advancing the dot
/// over a symbol). From this automaton we build an ACTION/GOTO table:
/// - a dot before a terminal \f$a\f$ with \f$\mathrm{goto}=j\f$ gives *shift j*;
/// - a completed item \f$A\to\alpha\bullet\f$ gives *reduce* \f$A\to\alpha\f$.
/// *SLR* resolves when to reduce with the simplest rule: reduce on lookahead \f$a\f$ only if
/// \f$a\in\mathrm{FOLLOW}(A)\f$. A grammar is *SLR(1)* exactly when the resulting table has no
/// shift/reduce or reduce/reduce conflicts. LR parsers accept a strictly larger class of
/// grammars than LL(1) -- including left-recursive ones, which top-down parsers cannot handle.
///
/// This implementation augments the grammar, builds the LR(0) automaton and SLR table, reports
/// whether the grammar is SLR(1), and recognises input strings.

#include <cstddef>
#include <datamunge/algorithms/context_free_grammar.hpp>
#include <datamunge/algorithms/slr_parser.h>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {

/// @brief Complete grammar/construction and actual parser limits; zero disables each policy.
/// @par Example
/// @code
/// const dm::algorithms::SLROptions value{};
/// std::print("{}\n",value.max_states); // 10000
/// @endcode
struct SLROptions {
  std::size_t max_grammar_bytes{1000000}; ///< Complete production/start byte geometry.
  std::size_t max_states{10000};          ///< Actual stored LR states.
  std::size_t max_items{
      100000}; ///< Actual items in a temporary closure and total stored states separately.
  std::size_t max_table_entries{1000000}; ///< Actual ACTION plus GOTO keys.
  std::size_t max_construction_work{
      10000000}; ///< Actual selected closure/rule/state visits, not every primitive string comparison.
  std::size_t max_input_tokens{100000}; ///< Complete token count.
  std::size_t max_actions{1000000}; ///< Actual parse ACTION lookups including final accept/reject.
  std::size_t max_history_values{
      1000000}; ///< Actual copied stack entries, string bytes and records.
};
/// @brief One actual LR state item as production index and dot offset.
/// @par Example
/// @code
/// const dm::algorithms::SLRItemRecord value{};
/// std::print("{}\n",value.production); // 0
/// @endcode
struct SLRItemRecord {
  int production{}; ///< Actual augmented production index; zero is synthetic start.
  int dot{};        ///< Actual recognized RHS prefix length.
};
/// @brief Actual constructed table action.
/// @par Example
/// @code
/// const dm::algorithms::SLRActionRecord value{};
/// std::print("{}\n",value.state); // 0
/// @endcode
struct SLRActionRecord {
  int         state{};  ///< Actual source state.
  std::string terminal; ///< Actual lookahead key.
  std::string action;   ///< Actual shift, reduce or accept kind.
  int         value{};  ///< Actual shift state or reduction production index; ignored for accept.
};
/// @brief Owned snapshot of actual completed LR construction.
/// @par Example
/// @code
/// const dm::algorithms::SLRConstruction value{};
/// std::print("{}\n",value.conflicts); // 0
/// @endcode
struct SLRConstruction {
  std::vector<Production> productions; ///< Actual augmented production order.
  std::map<std::string, std::set<std::string>>
      first; ///< Actual fixed-point FIRST sets; empty string denotes epsilon.
  std::map<std::string, std::set<std::string>>
      follow; ///< Actual fixed-point FOLLOW sets, including synthetic start.
  std::vector<std::vector<SLRItemRecord>>
      states; ///< Actual stored LR item sets in automaton order.
  std::vector<SLRActionRecord>
      actions; ///< Actual retained ACTION table; conflicted entries are not safe parsing decisions.
  std::size_t conflicts{}; ///< Actual attempts to install different actions into an existing key.
  std::size_t selected_work{}; ///< Actual selected construction visit count.
};
/// @brief One actual parser action with the real post-action state stack.
/// @par Example
/// @code
/// const dm::algorithms::SLRParseStep value{};
/// std::print("{}\n",value.input_offset); // 0
/// @endcode
struct SLRParseStep {
  std::size_t      input_offset{}; ///< Actual post-action consumed token count.
  std::string      lookahead;      ///< Actual token at the lookup before this action.
  std::string      action;         ///< Actual shift, reduce, accept or reject.
  int              value{};        ///< Actual shift-state/reduction index, otherwise zero.
  std::vector<int> states; ///< Actual state stack after the action (unchanged on accept/reject).
};
/// @brief Owned actual parser outcome, work and optional histories.
/// @par Example
/// @code
/// const dm::algorithms::SLRParseRun value{};
/// std::print("{}\n",value.accepted); // false
/// @endcode
struct SLRParseRun {
  bool        accepted{}; ///< Actual explicit accept action reached after all supplied tokens.
  std::size_t consumed{}; ///< Actual shifted input tokens.
  std::size_t actions{};  ///< Actual ACTION lookups including accept/reject.
  std::vector<int>
      depths; ///< Optional actual initial depth plus each shift/reduce post-depth; legacy trace convention.
  std::vector<SLRParseStep>
      steps; ///< Optional actual action/state snapshots, including accept/reject.
};
/// \brief A Simple LR (SLR(1)) parser: LR(0) automaton, SLR table, and recognition.
/// @par Example
/// @code
/// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
/// std::print("{}\n",dm::algorithms::SLRParser(g).is_slr()); // true
/// @endcode
class SLRParser {
 public:
  /// @brief Empty-string marker for nullable FIRST sets; not a supplied grammar symbol.
  static constexpr const char* kEpsilon = "";
  /// @brief Reserved appended end marker; forbidden as grammar/input token.
  static constexpr const char* kEndMarker = "$";
  /// @brief Reserved synthetic start nonterminal.
  static constexpr const char* kAugStart = "__START__";

  /// @brief Build a checked SLR(1) LR(0)/FOLLOW automaton from a complete CFG.
  /// Owns augmented productions and actual tables. Empty RHS denotes epsilon; empty symbol strings, reserved $ and __START__ symbols and undefined start are rejected. Nonterminals are exactly production LHS symbols. Conflicts are retained as diagnostic counts and is_slr becomes false; parsing such a grammar throws. Complete grammar bytes and actual states/items/table/work are bounded. Construction can be exponential in grammar size; this implementation uses explicit ordered sets and full fixed-point passes. Const completed-parser queries use no mutable shared state.
  /// @param grammar Complete borrowed original grammar.
  /// @param options Per-instance complete construction and actual parsing policies; defaults shown in SLROptions.
  /// @throws std::invalid_argument Malformed/reserved symbols or undefined start.
  /// @throws std::length_error Construction geometry, actual work or counter/container capacity exceeded.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// std::print("{}\n",dm::algorithms::SLRParser(g).is_slr()); // true
  /// @endcode
  /// @par References
  /// - F. L. DeRemer, Practical Translators for LR(k) Languages, MIT PhD thesis1969; SLR FOLLOW-based reduction tables.
  /// @see inspection(), parse_trace()
  explicit SLRParser(const ContextFreeGrammar& grammar, SLROptions options = {}) {
    const cfg_detail::Views                 v(grammar.productions);
    const datamunge_algorithms_SLROptions   c{options.max_grammar_bytes,     options.max_states,
                                            options.max_items,             options.max_table_entries,
                                            options.max_construction_work, options.max_input_tokens,
                                            options.max_actions,           options.max_history_values};
    datamunge_algorithms_SLRParser*         p = nullptr;
    base::check(datamunge_algorithms_SLRParser_create(
        v.productions.data(), v.productions.size(), base::text(grammar.start), &c, &p));
    handle_.reset(p);
  }
  /// @brief Copies the constructed parser (an independent instance with the same tables).
  /// @param other The parser to copy.
  SLRParser(const SLRParser& other) { handle_.reset(clone(other)); }
  /// @brief Replaces this parser with a copy of @p other.
  /// @param other The parser to copy.
  /// @return This parser.
  SLRParser& operator=(const SLRParser& other) {
    if (this != &other)
      handle_.reset(clone(other));
    return *this;
  }
  /// @brief Moves the parser out of @p other (left empty; only destruction and assignment remain valid).
  SLRParser(SLRParser&&) noexcept = default;
  /// @brief Moves the parser out of @p other.
  /// @return This parser.
  SLRParser& operator=(SLRParser&&) noexcept = default;

  /// \brief True if the grammar is SLR(1) (no table conflicts).
  /// @return Whether the completed table has no conflicting action attempts.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};dm::algorithms::SLRParser parser(g);
  /// std::print("{}\n",parser.is_slr()); // true
  /// @endcode
  bool is_slr() const { return datamunge_algorithms_SLRParser_is_slr(handle_.get()); }
  /// \brief Number of LR(0) states in the automaton.
  /// @return Actual number of stored LR item sets.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};dm::algorithms::SLRParser parser(g);
  /// std::print("{}\n",parser.state_count()); // 3
  /// @endcode
  std::size_t state_count() const { return datamunge_algorithms_SLRParser_state_count(handle_.get()); }

  /// @brief Recognize complete tokens through actual SLR ACTION/GOTO execution.
  /// Requires a conflict-free constructed table; ambiguous/non-SLR grammars throw instead of silently using the first conflicting action. Complete token bound checked first; reserved end marker in supplied tokens rejects. No caller token is mutated. Unknown terminals reject. Lookups/reductions are bounded to terminate nullable cycles or unproductive grammars explicitly. State stack is invocation-local and independent const calls share no mutable parse state. Captures are actual post-action states, not replay. Runtime is proportional to actual actions times ordered-map lookup cost, plus captured stack/string copies; no unconditional linear-time promise for arbitrary grammar reductions.
  /// @param tokens Complete borrowed terminal token sequence; omit synthetic end marker.
  /// @return Owned accepted flag, consumed count, actual lookup count and optional depths/states.
  /// @throws std::logic_error Grammar has conflicting table actions or internal stack invariant failed.
  /// @throws std::length_error Complete input, actual action/stack/capture or counter capacity exceeded.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// auto r=dm::algorithms::SLRParser(g).parse_run({"id"});
  /// std::print("{}\n",r.accepted); // true
  /// @endcode
  /// @see inspection()
  SLRParseRun parse_run(const std::vector<std::string>& tokens) const {
    return parse(tokens, false);
  }
  /// @brief Recognize complete tokens through actual SLR ACTION/GOTO execution with captured stacks.
  /// Requires a conflict-free constructed table; ambiguous/non-SLR grammars throw instead of silently using the first conflicting action. Complete token bound checked first; reserved end marker in supplied tokens rejects. No caller token is mutated. Unknown terminals reject. Lookups/reductions are bounded to terminate nullable cycles or unproductive grammars explicitly. State stack is invocation-local and independent const calls share no mutable parse state. Captures are actual post-action states, not replay. Runtime is proportional to actual actions times ordered-map lookup cost, plus captured stack/string copies; no unconditional linear-time promise for arbitrary grammar reductions.
  /// @param tokens Complete borrowed terminal token sequence; omit synthetic end marker.
  /// @return Owned accepted flag, consumed count, actual lookup count and optional depths/states.
  /// @throws std::logic_error Grammar has conflicting table actions or internal stack invariant failed.
  /// @throws std::length_error Complete input, actual action/stack/capture or counter capacity exceeded.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// auto r=dm::algorithms::SLRParser(g).parse_trace({"id"});
  /// std::print("{}\n",r.accepted); // true
  /// @endcode
  /// @see inspection()
  SLRParseRun parse_trace(const std::vector<std::string>& tokens) const {
    return parse(tokens, true);
  }
  /// @brief Recognize complete tokens through the same actual native parse producer.
  /// Uses default per-instance controls and does not retain optional states. Const independent calls use local parse storage.
  /// @param tokens Complete borrowed terminals, without synthetic end marker.
  /// @return Whether the complete token sequence was accepted.
  /// @throws std::logic_error Conflicted grammar or internal invariant failure.
  /// @throws std::length_error Input/actions/counter policies exceeded.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// std::print("{}\n",dm::algorithms::SLRParser(g).recognize({"id"})); // true
  /// @endcode
  /// @see parse_run()
  bool recognize(const std::vector<std::string>& tokens) const {
    return parse_run(tokens).accepted;
  }
  /// @brief Return actual accepted parse stack depths through the preserved API.
  /// Actual initial depth then post-shift/reduce depths; accept adds no extra depth. Returns empty on rejection. Uses the same actual capturing producer.
  /// @param tokens Complete borrowed terminals.
  /// @return Owned actual depths or empty on rejection.
  /// @throws std::logic_error Conflicted grammar/invariant failure.
  /// @throws std::length_error Input/actions/capture bound exceeded.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// std::print("{}\n",dm::algorithms::SLRParser(g).stack_depth_trace({"id"}).front()); // 1
  /// @endcode
  /// @see parse_trace()
  std::vector<int> stack_depth_trace(const std::vector<std::string>& tokens) const {
    auto r = parse_trace(tokens);
    return r.accepted ? std::move(r.depths) : std::vector<int>{};
  }
  /// @brief Copy the actual completed LR construction for inspection.
  /// Includes augmented productions, fixed-point sets, actual states and retained actions. Copies own all strings/items, so no parser lifetime dependency. O(construction size), no mutation/shared state.
  /// @return Owned snapshot of actual constructed structures.
  /// @par Example
  /// @code
  /// dm::algorithms::ContextFreeGrammar g{{{"S",{"id"}}},"S"};
  /// std::print("{}\n",dm::algorithms::SLRParser(g).inspection().productions.size()); // 2
  /// @endcode
  /// @see parse_trace()
  SLRConstruction inspection() const {
    datamunge_algorithms_SLRConstruction c{};
    base::check(datamunge_algorithms_SLRParser_inspection(handle_.get(), &c));
    struct Owner {
      datamunge_algorithms_SLRConstruction* p;
      ~Owner() { datamunge_algorithms_SLRConstruction_free(p); }
    } owner{&c};
    SLRConstruction r;
    r.productions.reserve(c.production_count);
    for (std::size_t i = 0; i < c.production_count; ++i) {
      const auto& p = c.productions[i];
      Production  q{str(p.lhs), {}};
      q.rhs.reserve(p.rhs_count);
      for (std::size_t k = 0; k < p.rhs_count; ++k)
        q.rhs.push_back(str(p.rhs[k]));
      r.productions.push_back(std::move(q));
    }
    sets(c.first, r.first);
    sets(c.follow, r.follow);
    r.states.reserve(c.state_count);
    for (std::size_t i = 0; i < c.state_count; ++i) {
      std::vector<SLRItemRecord> items;
      items.reserve(c.state_offsets[i + 1] - c.state_offsets[i]);
      for (std::size_t k = c.state_offsets[i]; k < c.state_offsets[i + 1]; ++k)
        items.push_back({c.items[k].production, c.items[k].dot});
      r.states.push_back(std::move(items));
    }
    r.actions.reserve(c.action_count);
    for (std::size_t i = 0; i < c.action_count; ++i) {
      const auto& a = c.actions[i];
      r.actions.push_back({a.state, str(a.terminal), kind(a.action), a.value});
    }
    r.conflicts     = c.conflicts;
    r.selected_work = c.selected_work;
    return r;
  }

 private:
  base::Handle<datamunge_algorithms_SLRParser, datamunge_algorithms_SLRParser_free>
      handle_; ///< Owned C parser (tables and construction record).

  /// @brief Owned copy of a C text view.
  static std::string str(datamunge_text t) { return t.size ? std::string(t.data, t.size) : std::string(); }
  /// @brief Name of an action kind ("shift", "reduce", "accept" or "reject").
  static const char* kind(datamunge_algorithms_SLRActionKind k) {
    return k == DATAMUNGE_ALGORITHMS_SLR_SHIFT    ? "shift"
           : k == DATAMUNGE_ALGORITHMS_SLR_REDUCE ? "reduce"
           : k == DATAMUNGE_ALGORITHMS_SLR_ACCEPT ? "accept"
                                                  : "reject";
  }
  /// @brief Converts C symbol sets into an ordered map.
  static void sets(const datamunge_algorithms_SLRSymbolSets& c, std::map<std::string, std::set<std::string>>& out) {
    for (std::size_t k = 0; k < c.count; ++k) {
      auto& set = out.emplace_hint(out.end(), str(c.keys[k]), std::set<std::string>{})->second;
      for (std::size_t m = c.offsets[k]; m < c.offsets[k + 1]; ++m)
        set.emplace_hint(set.end(), str(c.members[m]));
    }
  }
  /// @brief A C copy of @p other's parser.
  static datamunge_algorithms_SLRParser* clone(const SLRParser& other) {
    datamunge_algorithms_SLRParser* p = nullptr;
    base::check(datamunge_algorithms_SLRParser_clone(other.handle_.get(), &p));
    return p;
  }
  /// @brief Runs the C parser and converts its result.
  SLRParseRun parse(const std::vector<std::string>& tokens, bool capture) const {
    std::vector<datamunge_text> views;
    views.reserve(tokens.size());
    for (const auto& t : tokens)
      views.push_back(base::text(t));
    datamunge_algorithms_SLRParseRun c{};
    base::check(datamunge_algorithms_SLRParser_parse(handle_.get(), views.data(), views.size(), capture, &c));
    struct Owner {
      datamunge_algorithms_SLRParseRun* p;
      ~Owner() { datamunge_algorithms_SLRParseRun_free(p); }
    } owner{&c};
    SLRParseRun r;
    r.accepted = c.accepted;
    r.consumed = c.consumed;
    r.actions  = c.actions;
    r.depths.assign(c.depths, c.depths + c.depth_count);
    r.steps.reserve(c.step_count);
    for (std::size_t i = 0; i < c.step_count; ++i) {
      const auto& st = c.steps[i];
      r.steps.push_back({st.input_offset, str(st.lookahead), kind(st.action), st.value,
                         std::vector<int>(c.stacks + st.stack_offset, c.stacks + st.stack_offset + st.stack_size)});
    }
    return r;
  }
};

} // namespace datamunge::algorithms
