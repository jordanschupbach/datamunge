#pragma once
/// @file bully_election.hpp
/// @brief Checked static bully-election models: legacy highest-responder shortcut and full responder fanout.

#include <datamunge/algorithms/bully_election.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::algorithms {

/// @brief Leader and attempted-message counts for one explicitly chosen election model.
/// Field order/types retain the original aggregate layout. Attempts to failed
/// destinations count as ELECTION/COORDINATOR messages; only live responders send
/// ANSWER. These are logical sends, not bytes, timings or network rounds.
/// @par Example
/// @code
/// const auto r=dm::algorithms::bully_elect(6,{1,1,1,1,0,0},1);
/// std::print("{} {} {} {}\n",r.leader,r.election_messages,r.answer_messages,r.coordinator_messages); // 3 6 2 3
/// @endcode
/// @see bully_elect(), bully_elect_fanout()
struct BullyResult {
  int leader{-1}; ///< Highest live id after an active election, or -1 if no process is up.
  std::size_t election_messages{0}; ///< Attempts from candidates to every higher id, including failed destinations.
  std::size_t answer_messages{0}; ///< Successful higher-to-lower replies to delivered ELECTION messages.
  std::size_t coordinator_messages{0}; ///< Announcement attempts from the winner to every lower id, including failed ones.
};

/// @brief Logical message categories in the static three-message teaching model.
/// This abstraction does not reproduce the original paper's halt/reorganization/
/// ready phases or simulate crash recovery and communication failures.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_fanout_trace(2,{1,1},0);
/// std::print("{}\n",t.messages[0].kind==dm::algorithms::BullyMessageKind::Election); // true
/// @endcode
/// @par References
/// - P. Krzyzanowski, Distributed Mutual Exclusion and Leader Election,
///   https://people.cs.rutgers.edu/~pxk/classes/417/notes/mutex.html (three-message teaching model).
/// @see BullyMessage
enum class BullyMessageKind {
  Election, ///< Candidate contacts a known higher id, whether up or down.
  Answer, ///< Live recipient acknowledges a lower candidate's ELECTION.
  Coordinator ///< Winner announces itself to a known lower id, whether up or down.
};

/// @brief One actual logical send in deterministic kernel order.
/// ELECTION sends visit higher ids in ascending order; a live recipient's ANSWER
/// follows immediately. Candidate phases use FIFO activation order. Announcements
/// are sent in ascending lower-id order after all candidate phases. phase indexes
/// candidate processing, not physical time; announcements use the number of phases.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_fanout_trace(2,{1,1},0);
/// std::print("{} {} {}\n",t.messages[0].sender,t.messages[0].receiver,t.messages[0].delivered); // 0 1 true
/// @endcode
/// @see BullyTrace
struct BullyMessage {
  BullyMessageKind kind{BullyMessageKind::Election}; ///< ELECTION, ANSWER or COORDINATOR send.
  int sender{-1}; ///< Live sending process id.
  int receiver{-1}; ///< Destination id, possibly down.
  bool delivered{false}; ///< Whether the fixed liveness snapshot permits delivery.
  std::size_t phase{0}; ///< Zero-based candidate phase, or final announcement phase.
};

/// @brief Actual work and highest responder for one processed candidate.
/// A phase sends to all higher ids and gathers their immediate logical answers.
/// Fanout activates every previously inactive live responder once; the shortcut
/// instead activates only the highest responder after completing this phase.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_fanout_trace(6,{1,1,1,1,0,0},1);
/// std::print("{} {} {}\n",t.rounds[0].process,t.rounds[0].highest_responder,t.rounds[0].candidates_started); // 1 3 2
/// @endcode
/// @see BullyTrace
struct BullyRound {
  int process{-1}; ///< Live process whose election is processed in this phase.
  int highest_responder{-1}; ///< Highest live higher id answering, or -1 if none.
  std::size_t election_messages{0}; ///< Higher-id contact attempts in this phase.
  std::size_t answer_messages{0}; ///< Live replies to this phase's contacts.
  std::size_t candidates_started{0}; ///< New candidates actually activated by this phase.
};

/// @brief Message-recording and complete-call budget options for either trace model.
/// max_messages=0 means unlimited; a positive cap counts every attempted logical
/// send, including undelivered ones, and throws before the next send would exceed
/// the cap. No partial trace or leader is returned. record_messages=false omits the
/// O(M) message vector while retaining actual O(n) phase/learned-state records and
/// all counters. Input flags are borrowed only during the call.
/// @par Example
/// @code
/// dm::algorithms::BullyTraceOptions o;o.record_messages=false;
/// const auto t=dm::algorithms::bully_elect_fanout_trace(2,{1,1},0,o);
/// std::print("{} {}\n",t.total_messages,t.messages.size()); // 3 0
/// @endcode
/// @see bully_elect_trace(), bully_elect_fanout_trace()
struct BullyTraceOptions {
  std::size_t max_messages{0}; ///< Complete-call logical-send limit, zero for unlimited.
  bool record_messages{true}; ///< Whether to own individual send records, default true.
};

/// @brief Owned actual candidate phases, logical sends and final learned leaders.
/// fanout distinguishes the full responder model from the legacy shortcut.
/// result and counters come from the same kernel as the corresponding ordinary
/// function; no election is replayed. learned_leader has one entry per process:
/// live nodes learn the winner, down nodes remain -1. An all-down/empty system
/// has no phases or messages and no leader. Records own their storage and inputs
/// are unchanged; calls share no mutable state. See BullyTraceOptions for storage.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_fanout_trace(6,{1,1,1,1,0,0},1);
/// std::print("{} {}\n",t.total_messages,t.learned_leader); // 15 [3, 3, 3, 3, -1, -1]
/// @endcode
/// @see BullyMessage, BullyRound, bully_elect_fanout_trace()
struct BullyTrace {
  BullyResult result; ///< Elected leader and category counts for this model.
  int initiator{-1}; ///< Requested starting process, or -1 for an inactive system.
  bool fanout{false}; ///< Whether every live responder can start an election once.
  std::size_t total_messages{0}; ///< All ELECTION+ANSWER+COORDINATOR attempts.
  std::size_t delivered_messages{0}; ///< Logical sends reaching live destinations.
  std::vector<BullyRound> rounds; ///< Actual FIFO candidate-processing sequence.
  std::vector<BullyMessage> messages; ///< Actual send sequence, or empty in lean mode.
  std::vector<int> learned_leader; ///< Final per-process coordinator knowledge; -1 for down nodes.
};

/// @brief Private conversion from the C election records.
namespace bully_detail {
/// @brief Owns a C trace until it has been copied.
struct Owner {
  datamunge_algorithms_BullyTrace t{}; ///< The C trace.
  ~Owner() {datamunge_algorithms_BullyTrace_free(&t);}
};

/// @brief Copy a C result.
/// @param r C result.
/// @return Owned result.
inline BullyResult convert(const datamunge_algorithms_BullyResult& r) {
  return {r.leader,r.election_messages,r.answer_messages,r.coordinator_messages};
}

/// @brief Copy a C trace.
/// @param t C trace.
/// @return Owned trace.
inline BullyTrace convert(const datamunge_algorithms_BullyTrace& t) {
  BullyTrace trace;
  trace.result=convert(t.result);trace.initiator=t.initiator;trace.fanout=t.fanout;
  trace.total_messages=t.total_messages;trace.delivered_messages=t.delivered_messages;
  trace.rounds.reserve(t.round_count);
  for (std::size_t i=0;i<t.round_count;++i) {
    const auto& r=t.rounds[i];
    trace.rounds.push_back({r.process,r.highest_responder,r.election_messages,r.answer_messages,r.candidates_started});
  }
  trace.messages.reserve(t.message_count);
  for (std::size_t i=0;i<t.message_count;++i) {
    const auto& m=t.messages[i];
    trace.messages.push_back({static_cast<BullyMessageKind>(m.kind),m.sender,m.receiver,m.delivered,m.phase});
  }
  trace.learned_leader.assign(t.learned_leader,t.learned_leader+t.process_count);
  return trace;
}

/// @brief C options from C++ options.
/// @param options Caller options.
/// @return C options.
inline datamunge_algorithms_BullyTraceOptions options_of(BullyTraceOptions options) {
  return {options.max_messages,options.record_messages};
}
} // namespace bully_detail

/// @brief Preserve the original highest-responder shortcut and its valid-input message counts.
/// Each candidate contacts every higher id and receives live replies; only the
/// highest responder runs the next election. Thus at most two candidates run.
/// Winner announcements target every lower id, including failed destinations.
/// This O(n) shortcut is not the quadratic all-responder teaching model. O(n)
/// local work storage; no trace records are allocated. Flags are not mutated.
/// @param num_processes Number of ids, at most INT_MAX; zero is supported with initiator=-1.
/// @param alive At least num_processes flags; nonzero means up, extras ignored.
/// @param initiator Live in-range id, or -1 only if all used processes are down.
/// @return Original-layout result, with leader=-1 and zero sends for an inactive system.
/// @throws std::invalid_argument If flags/initiator are invalid.
/// @throws std::length_error If ids/vector sizes cannot be represented.
/// @throws std::overflow_error If a size_t send count cannot be represented.
/// @throws std::bad_alloc If local work storage cannot be allocated.
/// @par Example
/// @code
/// const auto r=dm::algorithms::bully_elect(6,{1,1,1,1,0,0},1);
/// std::print("{} {}\n",r.election_messages,r.answer_messages); // 6 2
/// @endcode
/// @par References
/// - H. Garcia-Molina (1982), Elections in a Distributed Computing System,
///   IEEE Transactions on Computers C-31(1), 48-59,
///   https://homepage.divms.uiowa.edu/~ghosh/Bully.pdf.
///   This function is a highest-responder shortcut, not that paper's full protocol.
/// @see bully_elect_trace(), bully_elect_fanout()
inline BullyResult bully_elect(std::size_t num_processes,const std::vector<char>& alive,int initiator) {
  datamunge_algorithms_BullyResult r{};
  base::check(datamunge_algorithms_bully_elect(num_processes,alive.data(),alive.size(),initiator,&r));
  return bully_detail::convert(r);
}

/// @brief Trace the actual legacy highest-responder cascade without replay.
/// Shares the bully_elect() kernel and preserves its result fields. See that
/// function for input and attempted-send conventions, and BullyTraceOptions for
/// lean records and a positive complete-call message budget. O(n+M) time/storage
/// with messages retained, O(n) trace storage in lean mode; here M=O(n).
/// @param num_processes Number of ids, at most INT_MAX.
/// @param alive Borrowed liveness prefix; extras ignored and nonzero means up.
/// @param initiator Live id, or -1 only for an inactive prefix.
/// @param options Recording/budget choices, default full records and no cap.
/// @return Owned actual shortcut phases, counters, sends and learned leaders.
/// @throws std::invalid_argument If flags/initiator are invalid.
/// @throws std::length_error If ids or vector capacity cannot be represented.
/// @throws std::runtime_error Before a positive complete-call send cap is exceeded.
/// @throws std::overflow_error Before a size_t message count could wrap.
/// @throws std::bad_alloc If local work/trace storage cannot be allocated.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_trace(6,{1,1,1,1,0,0},1);
/// std::print("{} {}\n",t.rounds.size(),t.total_messages); // 2 11
/// @endcode
/// @see bully_elect(), bully_elect_fanout_trace()
inline BullyTrace bully_elect_trace(std::size_t num_processes,const std::vector<char>& alive,int initiator,
                                   BullyTraceOptions options={}) {
  bully_detail::Owner owner;
  base::check(datamunge_algorithms_bully_elect_trace(num_processes,alive.data(),alive.size(),initiator,
                                                     bully_detail::options_of(options),&owner.t));
  return bully_detail::convert(owner.t);
}

/// @brief Run the static three-message model where every live higher responder activates once.
/// A delivered ELECTION elicits ANSWER and schedules the live recipient if not
/// already active in this epoch. Candidates execute in FIFO order; higher targets
/// are visited in ascending id order. The no-higher-responder candidate wins and
/// announces to every lower known id. Liveness never changes; no delays, restarts,
/// partitions or recovery are simulated. The original paper's reorganization
/// phases are omitted. O(n+M) time and O(n) work storage for M logical sends;
/// worst-case M=n*n-1 for all-up nodes initiated by zero. No trace storage.
/// @param num_processes Number of process ids, at most INT_MAX.
/// @param alive Borrowed prefix with at least num_processes flags; extras ignored.
/// @param initiator Live in-range id, or -1 only for an all-down/empty prefix.
/// @return Leader and actual attempted-send counts in the original result layout.
/// @throws std::invalid_argument If flags/initiator are invalid.
/// @throws std::length_error If ids/vector capacity cannot be represented.
/// @throws std::overflow_error Before a size_t message count could wrap.
/// @throws std::bad_alloc If local work storage cannot be allocated.
/// @par Example
/// @code
/// const auto r=dm::algorithms::bully_elect_fanout(6,{1,1,1,1,0,0},1);
/// std::print("{} {} {} {}\n",r.leader,r.election_messages,r.answer_messages,r.coordinator_messages); // 3 9 3 3
/// @endcode
/// @par References
/// - P. Krzyzanowski, Distributed Mutual Exclusion and Leader Election,
///   https://people.cs.rutgers.edu/~pxk/classes/417/notes/mutex.html.
/// - H. Garcia-Molina (1982), Elections in a Distributed Computing System,
///   https://homepage.divms.uiowa.edu/~ghosh/Bully.pdf (origin and broader failure assumptions).
/// @see bully_elect_fanout_trace(), bully_elect()
inline BullyResult bully_elect_fanout(std::size_t num_processes,const std::vector<char>& alive,int initiator) {
  datamunge_algorithms_BullyResult r{};
  base::check(datamunge_algorithms_bully_elect_fanout(num_processes,alive.data(),alive.size(),initiator,&r));
  return bully_detail::convert(r);
}

/// @brief Record actual full-responder candidate phases and messages in one static epoch.
/// Shares the bully_elect_fanout() kernel without replay. Full recording needs
/// O(n+M) storage, lean recording O(n), while both still process every logical
/// send and enforce the same complete-call budget. phase ids do not measure time.
/// @param num_processes Number of process ids, at most INT_MAX.
/// @param alive Borrowed liveness prefix; any nonzero char is up, extras ignored.
/// @param initiator Live in-range id, or -1 only when every used node is down.
/// @param options Record individual sends by default; zero budget means unlimited.
/// @return Owned actual fanout trace, including final learned leaders for all nodes.
/// @throws std::invalid_argument If flags/initiator are invalid.
/// @throws std::length_error If ids or vector capacity cannot be represented.
/// @throws std::runtime_error Before a positive complete-call message cap is exceeded.
/// @throws std::overflow_error Before a size_t message count could wrap.
/// @throws std::bad_alloc If local work/trace storage cannot be allocated.
/// @par Example
/// @code
/// const auto t=dm::algorithms::bully_elect_fanout_trace(6,{1,1,1,1,0,0},1);
/// std::print("{} {}\n",t.rounds.size(),t.delivered_messages); // 3 9
/// @endcode
/// @par References
/// - P. Krzyzanowski, Distributed Mutual Exclusion and Leader Election,
///   https://people.cs.rutgers.edu/~pxk/classes/417/notes/mutex.html.
/// @see bully_elect_fanout(), BullyTraceOptions
inline BullyTrace bully_elect_fanout_trace(std::size_t num_processes,const std::vector<char>& alive,int initiator,
                                          BullyTraceOptions options={}) {
  bully_detail::Owner owner;
  base::check(datamunge_algorithms_bully_elect_fanout_trace(num_processes,alive.data(),alive.size(),initiator,
                                                            bully_detail::options_of(options),&owner.t));
  return bully_detail::convert(owner.t);
}

} // namespace datamunge::algorithms
