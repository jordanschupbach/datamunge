/** @file bully_election.h
 *  @brief Garcia-Molina's bully leader election over a fixed liveness snapshot (sequential and
 *         fan-out variants), with optional round and message records.
 *
 *  C++: datamunge/algorithms/bully_election.hpp wraps this API (datamunge::algorithms::bully_elect,
 *  bully_elect_trace, bully_elect_fanout, bully_elect_fanout_trace).
 *
 *  Reference: H. Garcia-Molina (1982), Elections in a distributed computing system,
 *  doi:10.1109/TC.1982.1675885.
 */
#ifndef DATAMUNGE_ALGORITHMS_BULLY_ELECTION_H
#define DATAMUNGE_ALGORITHMS_BULLY_ELECTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Leader and per-category message counts. */
typedef struct datamunge_algorithms_BullyResult {
  int leader;                  /**< Elected leader, or -1 if no process is up. */
  size_t election_messages;    /**< ELECTION attempts. */
  size_t answer_messages;      /**< ANSWER replies. */
  size_t coordinator_messages; /**< COORDINATOR attempts. */
} datamunge_algorithms_BullyResult;

/** @brief Message categories. */
typedef enum datamunge_algorithms_BullyMessageKind {
  DATAMUNGE_ALGORITHMS_BULLY_ELECTION = 0,   /**< Candidate contacts a higher id. */
  DATAMUNGE_ALGORITHMS_BULLY_ANSWER = 1,     /**< Live higher id replies. */
  DATAMUNGE_ALGORITHMS_BULLY_COORDINATOR = 2 /**< Winner announces itself to a lower id. */
} datamunge_algorithms_BullyMessageKind;

/** @brief One logical send. */
typedef struct datamunge_algorithms_BullyMessage {
  datamunge_algorithms_BullyMessageKind kind; /**< Category. */
  int sender;      /**< Sender id. */
  int receiver;    /**< Receiver id (possibly down). */
  bool delivered;  /**< Whether the receiver is up. */
  size_t phase;    /**< Candidate phase, or the final announcement phase. */
} datamunge_algorithms_BullyMessage;

/** @brief One candidate phase. */
typedef struct datamunge_algorithms_BullyRound {
  int process;               /**< Candidate. */
  int highest_responder;     /**< Highest live higher id, or -1. */
  size_t election_messages;  /**< ELECTION attempts in this phase. */
  size_t answer_messages;    /**< ANSWER replies in this phase. */
  size_t candidates_started; /**< New candidates activated. */
} datamunge_algorithms_BullyRound;

/** @brief Trace options. */
typedef struct datamunge_algorithms_BullyTraceOptions {
  size_t max_messages;  /**< Send limit, 0 for none. */
  bool record_messages; /**< Whether to record individual messages. */
} datamunge_algorithms_BullyTraceOptions;

/** @brief Result, phases, messages and final knowledge. Release with datamunge_algorithms_BullyTrace_free(). */
typedef struct datamunge_algorithms_BullyTrace {
  datamunge_algorithms_BullyResult result; /**< Leader and counts. */
  int initiator;             /**< Starting process, or -1. */
  bool fanout;               /**< Fan-out variant. */
  size_t total_messages;     /**< All sends. */
  size_t delivered_messages; /**< Sends to live processes. */
  datamunge_algorithms_BullyRound* rounds;     /**< Phases in order. */
  size_t round_count;        /**< Number of phases. */
  datamunge_algorithms_BullyMessage* messages; /**< Sends in order (empty unless recorded). */
  size_t message_count;      /**< Number of recorded sends. */
  int* learned_leader;       /**< Per-process known leader (-1 for down or uninformed). */
  size_t process_count;      /**< Entries in learned_leader. */
} datamunge_algorithms_BullyTrace;

/** @brief Sequential bully election: each phase hands over to the highest responder.
 *  @param num_processes Number of processes.
 *  @param alive Liveness flags (at least num_processes entries; nonzero means up).
 *  @param alive_count Number of flags.
 *  @param initiator Live starting process, or -1 when every process is down.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("bully process ids do not fit int");
 *          DATAMUNGE_INVALID_ARGUMENT for a short liveness vector or an invalid initiator;
 *          DATAMUNGE_OVERFLOW ("bully message count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bully_elect(size_t num_processes, const char* alive, size_t alive_count,
                                                                  int initiator, datamunge_algorithms_BullyResult* out);

/** @brief Fan-out bully election: every live responder starts its own election once.
 *  @param num_processes Number of processes.
 *  @param alive Liveness flags.
 *  @param alive_count Number of flags.
 *  @param initiator Live starting process, or -1.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_bully_elect(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bully_elect_fanout(size_t num_processes, const char* alive,
                                                                         size_t alive_count, int initiator,
                                                                         datamunge_algorithms_BullyResult* out);

/** @brief Sequential election with phase and message records.
 *  @param num_processes Number of processes.
 *  @param alive Liveness flags.
 *  @param alive_count Number of flags.
 *  @param initiator Live starting process, or -1.
 *  @param options Message limit and recording switch.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_bully_elect(), plus DATAMUNGE_RUNTIME_ERROR ("bully message budget
 *          exceeded") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bully_elect_trace(size_t num_processes, const char* alive,
                                                                        size_t alive_count, int initiator,
                                                                        datamunge_algorithms_BullyTraceOptions options,
                                                                        datamunge_algorithms_BullyTrace* out);

/** @brief Fan-out election with phase and message records.
 *  @param num_processes Number of processes.
 *  @param alive Liveness flags.
 *  @param alive_count Number of flags.
 *  @param initiator Live starting process, or -1.
 *  @param options Message limit and recording switch.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_bully_elect_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bully_elect_fanout_trace(size_t num_processes, const char* alive,
                                                                               size_t alive_count, int initiator,
                                                                               datamunge_algorithms_BullyTraceOptions options,
                                                                               datamunge_algorithms_BullyTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BullyTrace_free(datamunge_algorithms_BullyTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BULLY_ELECTION_H */
