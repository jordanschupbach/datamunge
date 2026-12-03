#pragma once

/// \file dfa_minimization.hpp
/// \brief DFA minimization by the Moore, Hopcroft, and Brzozowski algorithms.
///
/// Every regular language has a minimal reachable complete DFA unique up to state
/// renaming. Three classic
/// algorithms compute it:
///
/// - **Moore** (partition refinement): start by separating accepting from non-accepting
///   states, then repeatedly split any block whose members disagree on which block a symbol
///   leads to, until stable. Ordered signature maps add key-comparison overhead.
/// - **Hopcroft** (worklist refinement): set-based splitter/predecessor refinement.
///   This implementation scans entire partitions; it does not promise the optimized
///   textbook time bound. Actual selected work and histories are available.
/// - **Brzozowski**: reverse the automaton, determinize, reverse, determinize. Two rounds of
///   reverse-then-subset-construct yield the minimal DFA directly. Simple but worst-case
///   exponential.
///
/// All three preserve the language and minimal reachable state count; internal
/// numbering can differ. This module implements them on the
/// shared automaton types.

#include <algorithm>
#include <cstddef>
#include <datamunge/algorithms/automaton.hpp>
#include <datamunge/algorithms/dfa_minimization.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/algorithms/automaton_operations.hpp>
#include <datamunge/algorithms/brzozowski.hpp>
#include <datamunge/algorithms/powerset_construction.hpp>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <vector>

namespace datamunge::algorithms {

/// @brief Internal conversions between the C++ and C machine representations.
namespace detail {
/// @brief Owned C++ copy of a C complete DFA.
/// @param c Borrowed C machine.
/// @return Owned C++ machine with complete rows.
/// @throws std::bad_alloc On allocation failure.
inline DFA dfa_of(const datamunge_algorithms_CompleteDfa& c) {
  DFA        m;
  const auto n = static_cast<std::size_t>(c.num_states), k = static_cast<std::size_t>(c.num_symbols);
  m.num_states  = c.num_states;
  m.num_symbols = c.num_symbols;
  m.start       = c.start;
  m.delta.resize(n);
  for (std::size_t s = 0; s < n; ++s)
    m.delta[s].assign(c.targets + s * k, c.targets + (s + 1) * k);
  m.accept.assign(c.accept, c.accept + n);
  return m;
}
/// @brief Owned C++ copy of a C state set.
/// @param s Borrowed C set.
/// @return Ascending states.
inline std::vector<int> states_of(const datamunge_algorithms_StateSet& s) {
  return s.count ? std::vector<int>(s.states, s.states + s.count) : std::vector<int>{};
}
} // namespace detail

/// @brief Complete projected-input and actual history policies for Moore refinement.
/// States/transitions include unreachable states and any materialized rejecting
/// sink. Zero disables each independent cap. Ordinary moore_minimize() disables
/// policies, preserving its legacy uncapped entry point.
/// @par Example
/// @code
/// dm::algorithms::MooreOptions o;std::print("{}\n",o.max_states); // 100000
/// @endcode
/// @see moore_minimize_trace()
struct MooreOptions {
  std::size_t max_states{100000};       ///< Complete projected-state cap before completion copies.
  std::size_t max_transitions{1000000}; ///< Complete projected states times alphabet cap.
  std::size_t max_trace_entries{1000000}; ///< Online whole-round signature/label capture cap.
};
/// @brief Actual Moore rounds, state/signature work and ordered-map comparisons.
/// Signature components count examined integer pairs, not individual less-than
/// instructions. Map counts depend on the standard-library tree implementation.
/// Completion, quotient construction, allocations and copying are excluded.
/// @par Example
/// @code
/// auto r=dm::algorithms::moore_minimize_run(dm::algorithms::moore_demo_dfa());
/// std::print("{} {}\n",r.work.rounds,r.work.transition_reads); // 2 24
/// @endcode
/// @see MooreRun
struct MooreWork {
  std::size_t rounds{0}; ///< Actual completed signature refinements, including final stable pass.
  std::size_t state_visits{0};     ///< Actual states for which a signature is constructed.
  std::size_t transition_reads{0}; ///< Actual symbol transitions inspected for those signatures.
  std::size_t map_comparisons{0};  ///< Actual ordered-map lexicographic comparator calls.
  std::size_t signature_components{0}; ///< Actual component pairs examined in map comparisons.
};
/// @brief Owned completed graph, final partition and reachable minimal quotient.
/// Completed graph/partition include unreachable states; result removes unreachable
/// quotient blocks in ascending-symbol BFS order. Acceptance bytes retain the
/// first state's original nonzero representation, rather than normalizing to one.
/// @par Example
/// @code
/// auto r=dm::algorithms::moore_minimize_run(dm::algorithms::moore_demo_dfa());
/// std::print("{} {}\n",r.completed.num_states,r.result.num_states); // 6 3
/// @endcode
/// @see moore_minimize_run()
struct MooreRun {
  DFA              completed; ///< Actual completed input, including materialized sink when needed.
  DFA              result;    ///< Actual reachable quotient, start0, complete transitions.
  std::vector<int> partition; ///< Actual final completed-state block IDs.
  std::vector<std::vector<int>>
            blocks; ///< Actual complete final classes, sorted member IDs, in partition-ID order.
  MooreWork work;   ///< Actual selected signature/refinement counts.
};
/// @brief Actual before/after labels and per-state signatures in one synchronous round.
/// Each signature begins with its state's old block, then destination old-block
/// IDs in symbol order. New IDs follow first state encounter, not map key order.
/// Stable means block count unchanged; numeric labels can still be renamed.
/// @par Example
/// @code
/// auto t=dm::algorithms::moore_minimize_trace(dm::algorithms::moore_demo_dfa());
/// std::print("{}\n",t.rounds.front().blocks_after); // 3
/// @endcode
/// @see MooreTrace
struct MooreRound {
  std::vector<int>              before;     ///< Actual previous state-to-block labels.
  std::vector<std::vector<int>> signatures; ///< Actual produced signature by ascending state ID.
  std::vector<int>              after;      ///< Actual new state-to-block labels.
  int                           blocks_before{0}; ///< Actual distinct block count at entry.
  int                           blocks_after{0};  ///< Actual map signature count after all states.
  bool                          stable{false};    ///< Actual equal-count termination decision.
};
/// @brief Owned actual initial labels, complete round histories and producing run.
/// Initial capture units count one label per completed state. Each full round
/// adds one record, before/after labels, signature row records and their integers:
/// 1+3n+n*(k+1). Working maps and ordinary run output are excluded from this
/// logical capture policy. Admission precedes complete history copies; no replay.
/// @par Example
/// @code
/// auto t=dm::algorithms::moore_minimize_trace(dm::algorithms::DFA{});
/// std::print("{}\n",t.captured_entries); // 6
/// @endcode
/// @see moore_minimize_trace()
struct MooreTrace {
  MooreRun run; ///< Owned actual completed graph, partition, quotient and selected work.
  std::vector<int>
      initial_partition; ///< Actual acceptance-based labels0/1, even if only label1 exists.
  std::vector<MooreRound> rounds; ///< Actual synchronous passes, including terminal stable pass.
  std::size_t             captured_entries{0}; ///< Actual logical retained history units.
};
/// @brief Canonical Moore producer over the C kernel.
namespace moore_detail {
/// @brief Execute the preserved synchronous signature loop and optional actual capture.
/// @param input Borrowed possibly partial validated-in-body DFA.
/// @param options Complete projected graph and actual history policies.
/// @param trace Optional actual history sink.
/// @return Owned actual complete graph, partition, reachable quotient and work.
/// @throws std::invalid_argument If input is malformed before policy checks.
/// @throws std::overflow_error If a needed sink exceeds int state counts.
/// @throws std::length_error If geometry/count/policies exceed limits.
inline MooreRun execute(const DFA& input, MooreOptions options, MooreTrace* trace) {
  const detail::DfaView                   view(input);
  const datamunge_algorithms_MooreOptions o{options.max_states, options.max_transitions, options.max_trace_entries};
  datamunge_algorithms_MooreTrace         c{};
  if (trace)
    base::check(datamunge_algorithms_moore_minimize_trace(&view.c, &o, &c));
  else
    base::check(datamunge_algorithms_moore_minimize_run(&view.c, &o, &c.run));
  struct Guard {
    datamunge_algorithms_MooreTrace* t;
    ~Guard() { datamunge_algorithms_MooreTrace_free(t); }
  } guard{&c};
  const auto& r = c.run;
  const auto  n = static_cast<std::size_t>(r.completed.num_states);
  const auto  w = static_cast<std::size_t>(r.completed.num_symbols) + 1;
  MooreRun    run;
  run.completed = detail::dfa_of(r.completed);
  run.result    = detail::dfa_of(r.result);
  run.partition.assign(r.partition, r.partition + n);
  run.blocks.resize(static_cast<std::size_t>(r.block_count));
  for (int b = 0; b < r.block_count; ++b)
    run.blocks[b].assign(r.block_states + r.block_offsets[b], r.block_states + r.block_offsets[b + 1]);
  run.work = {r.work.rounds, r.work.state_visits, r.work.transition_reads, r.work.map_comparisons,
              r.work.signature_components};
  if (trace) {
    trace->captured_entries = c.captured_entries;
    trace->initial_partition.assign(c.initial_partition, c.initial_partition + n);
    trace->rounds.reserve(c.round_count);
    for (std::size_t i = 0; i < c.round_count; ++i) {
      const auto& k = c.rounds[i];
      MooreRound  round;
      round.before.assign(k.before, k.before + n);
      round.signatures.reserve(n);
      for (std::size_t s = 0; s < n; ++s)
        round.signatures.emplace_back(k.signatures + s * w, k.signatures + (s + 1) * w);
      round.after.assign(k.after, k.after + n);
      round.blocks_before = k.blocks_before;
      round.blocks_after  = k.blocks_after;
      round.stable        = k.stable;
      trace->rounds.push_back(std::move(round));
    }
  }
  return run;
}
} // namespace moore_detail
/// @brief Minimize a possibly partial DFA by actual ordered-map Moore signature refinement.
/// Complete rejecting moves/start with a sink, refine all states synchronously,
/// then return reachable quotient blocks in symbol-order BFS numbering. No
/// input mutation/references retained. Empty-language zero-state input yields
/// one rejecting state; zero alphabet allows epsilon only. Ordinary call disables
/// optional policies. At most n rounds; vector-key maps give a conservative
/// O((k+1)*n^2*log(n+1)) work bound and O(n*(k+1)) driver/output storage.
/// @param din Borrowed valid possibly partial DFA, including−1 implicit rejecting targets/start.
/// @return Owned reachable minimal complete quotient, start0.
/// @throws std::invalid_argument If input is malformed.
/// @throws std::overflow_error If sink state creation exceeds int.
/// @throws std::length_error If represented counts/container geometry overflow.
/// @throws std::bad_alloc If allocation fails.
/// @par Example
/// @code
/// const dm::algorithms::DFA d{2,1,{{1},{1}},0,{0,0}};
/// std::print("{}\n",dm::algorithms::moore_minimize(d).num_states); // 1
/// @endcode
/// @par References
/// - E. F. Moore (1956), Gedanken-experiments on sequential machines, Automata Studies,129–153. Ordered vector-key map implementation here.
/// @see moore_minimize_run(), moore_minimize_trace(), dfa_equivalence()
inline DFA moore_minimize(const DFA& din) {
  return moore_detail::execute(din, {0, 0, 0}, nullptr).result;
}
/// @brief Return actual completed graph, final partition and selected Moore work.
/// Same producer/ordinary numbering; complete projected caps precede graph copies.
/// Capture cap is ignored. No input/shared-state mutation. Ordinary complexity
/// applies; completed and quotient outputs are owned independently.
/// @param din Borrowed valid possibly partial DFA.
/// @param options Complete projected caps, defaults100k states/1m transitions; zero disables each.
/// @return Owned actual run, with no reconstructed history.
/// @throws std::invalid_argument If input is malformed.
/// @throws std::overflow_error If sink count exceeds int.
/// @throws std::length_error If geometry/work/projected caps exceed limits.
/// @throws std::bad_alloc If allocation fails.
/// @par Example
/// @code
/// auto r=dm::algorithms::moore_minimize_run(dm::algorithms::DFA{});std::print("{}\n",r.result.num_states); // 1
/// @endcode
/// @see MooreRun
inline MooreRun moore_minimize_run(const DFA& din, MooreOptions options = {}) {
  return moore_detail::execute(din, options, nullptr);
}
/// @brief Capture actual old/new partitions and every produced signature per round.
/// Same producer and complete caps as moore_minimize_run(). Admit initial labels
/// then each whole known round before history copies; no replay/truncation or
/// partial result. Storage adds the actual retained units described by MooreTrace.
/// @param din Borrowed original possibly partial DFA.
/// @param options Projected graph and online capture policies, zero disables each cap.
/// @return Owned actual initial partition, rounds, completed graph, quotient and work.
/// @throws std::invalid_argument If input is malformed before policy checks.
/// @throws std::overflow_error If completion exceeds int state counts.
/// @throws std::length_error If geometry/work/capture/projected limits are exceeded.
/// @throws std::bad_alloc If allocation fails.
/// @par Example
/// @code
/// auto t=dm::algorithms::moore_minimize_trace(dm::algorithms::moore_demo_dfa());
/// std::print("{}\n",t.rounds.size()); // 2
/// @endcode
/// @see MooreTrace, MooreOptions
inline MooreTrace moore_minimize_trace(const DFA& din, MooreOptions options = {}) {
  MooreTrace t;
  t.run = moore_detail::execute(din, options, &t);
  return t;
}
/// @brief Return the original reachable six-state, two-symbol demonstration DFA.
/// Rows(1,2),(0,3),(4,5),(4,5),(4,5),(5,5); start0, accepting2,3,4.
/// @return Owned original DFA, whose minimal reachable quotient has three states.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::moore_demo_dfa().num_states); // 6
/// @endcode
/// @see moore_minimize_trace()
inline DFA moore_demo_dfa() {
  datamunge_algorithms_CompleteDfa c{};
  base::check(datamunge_algorithms_moore_demo_dfa(&c));
  struct Guard {
    datamunge_algorithms_CompleteDfa* d;
    ~Guard() { datamunge_algorithms_CompleteDfa_free(d); }
  } guard{&c};
  return detail::dfa_of(c);
}
/// @brief Construct a unary acceptance-distance chain for refinement scaling.
/// State i moves to min(i+1,n−1); only the final state accepts. All states are
/// reachable from0 and pairwise distinguishable by distance to acceptance.
/// @param states Positive count, at most100000.
/// @return Owned complete unary DFA, with minimal state count equal to states.
/// @throws std::invalid_argument If states is below one.
/// @throws std::length_error If states exceeds100000.
/// @par Example
/// @code
/// std::print("{}\n",dm::algorithms::moore_chain_dfa(3).num_states); // 3
/// @endcode
/// @see moore_minimize_run()
inline DFA moore_chain_dfa(int states) {
  datamunge_algorithms_CompleteDfa c{};
  base::check(datamunge_algorithms_moore_chain_dfa(states, &c));
  struct Guard {
    datamunge_algorithms_CompleteDfa* d;
    ~Guard() { datamunge_algorithms_CompleteDfa_free(d); }
  } guard{&c};
  return detail::dfa_of(c);
}

/// @brief Complete projected graph and online logical history policies, each zero disabling its cap.
/// Counts include a materialized sink and unreachable states. Trace units count
/// records and retained state IDs, not bytes/capacity/peak memory. Input validation
/// precedes caps and completed graph/predecessor allocations.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftOptions o;std::print("{}\n",o.max_trace_entries); // 1000000
/// @endcode
struct HopcroftOptions {
  std::size_t max_states{100000};       ///< Complete projected state cap, including any added sink.
  std::size_t max_transitions{1000000}; ///< Complete projected states times alphabet-size cap.
  std::size_t max_trace_entries{
      1000000}; ///< Online retained record/state-ID cap, ignored without tracing.
};
/// @brief Selected producing visits of the ordered-set worklist implementation.
/// These exclude validation, completion, set insertion/comparison internals,
/// copying, allocation, quotient construction and history; not timing or FLOPs.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftWork w;std::print("{}\n",w.splits); // 0
/// @endcode
struct HopcroftWork {
  std::size_t prepared_transitions{
      0};                       ///< Actual completed transitions inserted into inverse lists.
  std::size_t splitter_pops{0}; ///< Actual last-in-first-out splitter removals.
  std::size_t symbol_passes{
      0}; ///< Actual symbols examined for popped splitters, including empty preimages.
  std::size_t predecessor_targets{
      0};                           ///< Actual splitter states visited while reading inverse lists.
  std::size_t predecessor_edges{0}; ///< Actual inverse-list edges visited, before set insertion.
  std::size_t partition_blocks{0};  ///< Actual blocks examined for nonempty preimages.
  std::size_t partition_states{0};  ///< Actual state-membership tests across those blocks.
  std::size_t worklist_candidates{
      0};                ///< Actual pending-set equality candidates examined after splits.
  std::size_t splits{0}; ///< Actual proper partition splits.
};
/// @brief Owned reachable quotient, completed-state partition labels and selected producing work.
/// blocks index completed states, including any sink and unreachable input states.
/// Their IDs describe the final internal partition, not the quotient's reachable
/// BFS numbering. result starts at0 and retains only reachable quotient blocks.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftRun r;std::print("{}\n",r.blocks.size()); // 0
/// @endcode
struct HopcroftRun {
  DFA result; ///< Actual reachable complete minimized DFA, numbered by symbol-order BFS.
  std::vector<int> blocks;              ///< Final internal block ID for every completed state.
  std::size_t      completed_states{0}; ///< Input states plus a rejecting sink exactly when needed.
  HopcroftWork     work;                ///< Selected actual producing visits.
};
/// @brief Actual worklist action for a proper split of one current block.
/// @par Example
/// @code
/// std::print("{}\n",int(dm::algorithms::HopcroftSchedule::Both)); // 0
/// @endcode
/// @see HopcroftSplit
enum class HopcroftSchedule {
  Both,   ///< Pending parent slot replaced by inside, with outside appended.
  Inside, ///< Nonpending parent: append inside, the smaller half or the tied first half.
  Outside ///< Nonpending parent: append strictly smaller outside half.
};
/// @brief Owned actual block split and its producing worklist branch.
/// Every vector is ascending in original completed-state labels. inside and
/// outside partition parent exactly. Both means an existing pending parent was
/// replaced; it does not mean two additional pushes.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftSplit s;std::print("{}\n",s.parent.size()); // 0
/// @endcode
/// @see HopcroftPass, HopcroftSchedule
struct HopcroftSplit {
  std::vector<int> parent;  ///< Actual current partition block before this split.
  std::vector<int> inside;  ///< Actual parent intersection with current preimage.
  std::vector<int> outside; ///< Actual parent minus current preimage.
  HopcroftSchedule schedule{HopcroftSchedule::Both}; ///< Actual pending-or-smaller-half branch.
};
/// @brief Owned actual preimage and splits from one producing splitter/symbol pass.
/// Empty preimages retain an empty split list; a zero-symbol machine has no
/// passes despite actual splitter pops. Splitter labels refer to the copied set
/// popped at this pop index, even if later passes refine its original block.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftPass p;std::print("{}\n",p.splits.size()); // 0
/// @endcode
/// @see HopcroftTrace
struct HopcroftPass {
  std::size_t pop_index{0};  ///< One-based actual splitter pop index shared by its symbol passes.
  int         symbol{0};     ///< Actual symbol processed in ascending order.
  std::vector<int> splitter; ///< Actual copied popped state set, ascending.
  std::vector<int> predecessors; ///< Actual union of inverse transitions into that splitter.
  std::vector<HopcroftSplit>
      splits; ///< Actual proper splits, in current partition traversal order.
};
/// @brief Owned actual initial partition, chronological producing passes and final run.
/// Initial units are one per block plus one per retained state ID. Each pass
/// adds 1+|splitter|+|predecessors|; each proper split adds 1+|parent|+|inside|+|outside|.
/// Counts are admitted before history copies, after their triggering sets are
/// known. Working sets and ordinary output are outside this capture policy.
/// No truncation, replay, partial result or retained input references.
/// @par Example
/// @code
/// const dm::algorithms::HopcroftTrace t;std::print("{}\n",t.captured_entries); // 0
/// @endcode
/// @see HopcroftOptions, hopcroft_minimize_trace()
struct HopcroftTrace {
  HopcroftRun run; ///< Actual producing quotient, final partition and work.
  std::vector<std::vector<int>>
      initial_blocks;               ///< Accepting block first, rejecting block second when present.
  std::vector<HopcroftPass> passes; ///< Actual pop/symbol order; no post-hoc reconstruction.
  std::size_t captured_entries{0};  ///< Retained logical record/state-ID units, not bytes.
};

/// @brief Internal checked counts, projected-input admission and shared producing refinement.
namespace hopcroft_detail {
/// @brief Add selected logical counts without wraparound.
/// @param a Existing units.
/// @param b Additional units.
/// @return Exact sum.
/// @throws std::length_error On unrepresentable sum.
inline std::size_t add(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max() - a)
    throw std::length_error("Hopcroft count overflow");
  return a + b;
}
/// @brief Admit a complete projected or retained logical count.
/// @param value Complete required units.
/// @param cap Maximum units, zero disabling policy.
/// @throws std::length_error On a positive cap excess.
inline void admit(std::size_t value, std::size_t cap) {
  if (cap && value > cap)
    throw std::length_error("Hopcroft policy limit");
}
/// @brief Execute preserved set-based refinement and optional actual capture without replay.
/// @param input Borrowed possibly partial DFA, never modified or retained.
/// @param options Complete projected graph and online history policies.
/// @param trace Optional owned capture destination.
/// @return Actual reachable quotient, completed partition and selected work.
/// @throws std::invalid_argument On malformed input before policy checks.
/// @throws std::overflow_error If completion would exceed int state counts.
/// @throws std::length_error On graph/history/container/count limits.
/// @throws std::bad_alloc On allocation failure.
inline HopcroftRun execute(const DFA& input, HopcroftOptions options, HopcroftTrace* trace) {
  const detail::DfaView                      view(input);
  const datamunge_algorithms_HopcroftOptions o{options.max_states, options.max_transitions,
                                               options.max_trace_entries};
  datamunge_algorithms_HopcroftTrace         c{};
  if (trace)
    base::check(datamunge_algorithms_hopcroft_minimize_trace(&view.c, &o, &c));
  else
    base::check(datamunge_algorithms_hopcroft_minimize_run(&view.c, &o, &c.run));
  struct Guard {
    datamunge_algorithms_HopcroftTrace* t;
    ~Guard() { datamunge_algorithms_HopcroftTrace_free(t); }
  } guard{&c};
  const auto& r = c.run;
  HopcroftRun run;
  run.result           = detail::dfa_of(r.result);
  run.completed_states = r.completed_states;
  run.blocks.assign(r.blocks, r.blocks + r.completed_states);
  const auto& w = r.work;
  run.work      = {w.prepared_transitions, w.splitter_pops,    w.symbol_passes,
                   w.predecessor_targets,  w.predecessor_edges, w.partition_blocks,
                   w.partition_states,     w.worklist_candidates, w.splits};
  if (trace) {
    trace->captured_entries = c.captured_entries;
    for (std::size_t i = 0; i < c.initial_block_count; ++i)
      trace->initial_blocks.push_back(detail::states_of(c.initial_blocks[i]));
    trace->passes.reserve(c.pass_count);
    for (std::size_t i = 0; i < c.pass_count; ++i) {
      const auto&  p = c.passes[i];
      HopcroftPass pass;
      pass.pop_index    = p.pop_index;
      pass.symbol       = p.symbol;
      pass.splitter     = detail::states_of(p.splitter);
      pass.predecessors = detail::states_of(p.predecessors);
      for (std::size_t j = 0; j < p.split_count; ++j) {
        const auto& s = p.splits[j];
        pass.splits.push_back({detail::states_of(s.parent), detail::states_of(s.inside),
                               detail::states_of(s.outside), static_cast<HopcroftSchedule>(s.schedule)});
      }
      trace->passes.push_back(std::move(pass));
    }
  }
  return run;
}
} // namespace hopcroft_detail

/// @brief Minimize a possibly partial DFA using preserved ordered-set worklist refinement.
/// Validates the entire input, materializes an implicit rejecting sink if needed,
/// then refines accepting/rejecting blocks. Splitters use LIFO order, symbols
/// ascend, and nonpending ties append the intersection half. Pending parents
/// become both halves. The reachable quotient uses symbol-order BFS numbering
/// and retains representative acceptance bytes. Empty language yields one rejecting
/// state, including zero input states; zero symbols permits only epsilon.
/// The set-based implementation scans every partition state for every nonempty
/// preimage and linearly searches pending sets. It does not claim the optimized
/// textbook O(k*n*log(n)) implementation bound. A conservative bound is
/// O((k+1)*n*n*log(n+1)) time and O(n*(k+1)) ordinary working/output storage for
/// completed n and alphabet k, excluding borrowed input and optional history.
/// Legacy has no optional graph/capture policies; all inputs/outputs own their
/// storage and no references/shared mutable state are retained.
/// @param din Borrowed possibly partial DFA; -1 means implicit rejecting sink.
/// @return Owned reachable minimal complete DFA, preserving legacy quotient numbering.
/// @throws std::invalid_argument On invalid complete input shape/indices.
/// @throws std::overflow_error If completion would exceed int state counts.
/// @throws std::length_error On count/container representation limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const dm::algorithms::DFA d{2,1,{{1},{1}},0,{0,0}};
/// std::print("{}\n",dm::algorithms::hopcroft_minimize(d).num_states); // 1
/// @endcode
/// @par References
/// - J. Hopcroft (1971), An n log n Algorithm for Minimizing States in a Finite Automaton,
///   doi:10.1016/B978-0-12-417750-5.50022-1 . This set-scanning implementation
///   preserves the worklist rule but not the optimized representation/time bound.
/// @see hopcroft_minimize_run(), hopcroft_minimize_trace(), dfa_equivalence()
inline DFA hopcroft_minimize(const DFA& din) {
  return hopcroft_detail::execute(din, {0, 0, 0}, nullptr).result;
}
/// @brief Execute the shared refinement with complete projected-input caps and selected work.
/// Same algorithm/order/domains as hopcroft_minimize(). Caps include unreachable
/// states and any added sink before graph copies/predecessor allocation. Capture
/// cap ignored. Selected counters exclude set internals, copying and quotient work.
/// @param din Borrowed possibly partial DFA.
/// @param options Complete projected states/transitions caps, defaults 100k/1m; zero disables each.
/// @return Owned quotient, final completed-state partition IDs and selected work.
/// @throws std::invalid_argument On malformed input before policy checks.
/// @throws std::overflow_error If sink creation exceeds int state counts.
/// @throws std::length_error On projected graph or count/container limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto r=dm::algorithms::hopcroft_minimize_run(dm::algorithms::DFA{});
/// std::print("{} {}\n",r.completed_states,r.result.num_states); // 1 1
/// @endcode
/// @see HopcroftRun, HopcroftOptions
inline HopcroftRun hopcroft_minimize_run(const DFA& din, HopcroftOptions options = {}) {
  return hopcroft_detail::execute(din, options, nullptr);
}
/// @brief Capture actual initial blocks, preimages and proper splits during producing refinement.
/// Same contracts as hopcroft_minimize_run(). Whole known capture records are
/// admitted before history copies after computing their triggering sets. No
/// truncation/replay/partial history. Capture units count records/state IDs,
/// excluding ordinary working sets, output, metadata and capacity; not peak RAM.
/// @param din Borrowed possibly partial DFA.
/// @param options Projected graph and online history caps; zero disables each policy.
/// @return Owned complete producing trace and actual final run.
/// @throws std::invalid_argument On malformed input before policy checks.
/// @throws std::overflow_error If sink creation exceeds int state counts.
/// @throws std::length_error On graph/history/count/container limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::hopcroft_minimize_trace(dm::algorithms::DFA{});
/// std::print("{} {}\n",t.initial_blocks.size(),t.passes.size()); // 1 0
/// @endcode
/// @see HopcroftTrace, HopcroftOptions
inline HopcroftTrace hopcroft_minimize_trace(const DFA& din, HopcroftOptions options = {}) {
  HopcroftTrace t;
  t.run = hopcroft_detail::execute(din, options, &t);
  return t;
}

} // namespace datamunge::algorithms
