/** @file dfa_minimization.h
 *  @brief DFA minimization by Moore partition refinement and by Hopcroft's splitter algorithm,
 *         both on the completed machine (a rejecting sink is added when a transition or the
 *         start is missing), with work counters and optional round/pass traces.
 *
 *  Minimized machines number their states by breadth-first search from the start with symbols
 *  in ascending order. Owned machines use datamunge_algorithms_CompleteDfa (row-major targets).
 *
 *  Moore's signature classes are looked up in a hash table keyed by the full signature;
 *  map_comparisons and signature_components count the signature comparisons made by that table
 *  (the original counted std::map comparator calls, so these two counters differ).
 *
 *  C++: datamunge/algorithms/dfa_minimization.hpp wraps this API (moore_minimize*,
 *  moore_demo_dfa, moore_chain_dfa, hopcroft_minimize*).
 *
 *  References: E. F. Moore (1956), Gedanken-experiments on sequential machines, Automata Studies,
 *  129-153; J. E. Hopcroft (1971), An n log n algorithm for minimizing states in a finite
 *  automaton, Theory of Machines and Computations, 189-196.
 */
#ifndef DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_H
#define DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_H

#include <datamunge/algorithms/automaton.h>
#include <datamunge/algorithms/automaton_operations.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ Moore */

/** @brief Moore caps (zero disables each). */
typedef struct datamunge_algorithms_MooreOptions {
  size_t max_states;        /**< Completed states (default 100000). */
  size_t max_transitions;   /**< Completed states times alphabet (default 1000000). */
  size_t max_trace_entries; /**< Captured history units (default 1000000). */
} datamunge_algorithms_MooreOptions;

/** @brief The C++ defaults. @return Default options. */
DATAMUNGE_C_API datamunge_algorithms_MooreOptions datamunge_algorithms_MooreOptions_default(void);

/** @brief Moore work counters. */
typedef struct datamunge_algorithms_MooreWork {
  size_t rounds;               /**< Refinement rounds including the final stable one. */
  size_t state_visits;         /**< Signatures built. */
  size_t transition_reads;     /**< Transitions read for signatures. */
  size_t map_comparisons;      /**< Signature comparisons in the class table. */
  size_t signature_components; /**< Component pairs examined by those comparisons. */
} datamunge_algorithms_MooreWork;

/** @brief Moore result. Release with datamunge_algorithms_MooreRun_free(). */
typedef struct datamunge_algorithms_MooreRun {
  datamunge_algorithms_CompleteDfa completed; /**< Completed input. */
  datamunge_algorithms_CompleteDfa result;    /**< Minimized machine (start 0). */
  int* partition;                             /**< Final block of each completed state. */
  size_t* block_offsets;                      /**< block_count + 1 offsets into block_states. */
  int* block_states;                          /**< Members of each block, ascending. */
  int block_count;                            /**< Number of blocks. */
  datamunge_algorithms_MooreWork work;        /**< Work counters. */
} datamunge_algorithms_MooreRun;

/** @brief One Moore round (arrays are n or n (K + 1) long; n completed states, K symbols). */
typedef struct datamunge_algorithms_MooreRound {
  int* before;       /**< Labels at entry. */
  int* signatures;   /**< Signature of each state (own label, then target labels), row-major. */
  int* after;        /**< New labels. */
  int blocks_before; /**< Distinct labels at entry. */
  int blocks_after;  /**< Distinct signatures. */
  bool stable;       /**< Whether the count did not change. */
} datamunge_algorithms_MooreRound;

/** @brief Moore run with its history. Release with datamunge_algorithms_MooreTrace_free(). */
typedef struct datamunge_algorithms_MooreTrace {
  datamunge_algorithms_MooreRun run;       /**< The run. */
  int* initial_partition;                  /**< Acceptance labels 0/1. */
  datamunge_algorithms_MooreRound* rounds; /**< Rounds in order. */
  size_t round_count;                      /**< Their number. */
  size_t captured_entries;                 /**< History units admitted. */
} datamunge_algorithms_MooreTrace;

/** @brief Releases a run and zeroes it (NULL is ignored). @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_MooreRun_free(datamunge_algorithms_MooreRun* r);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MooreTrace_free(datamunge_algorithms_MooreTrace* t);

/** @brief Moore minimization.
 *  @param dfa The machine.  @param options Caps (NULL for defaults).  @param out Receives the run (zeroed on failure).
 *  @return Statuses of datamunge_algorithms_validate_dfa(); DATAMUNGE_OVERFLOW "Moore: sink state count
 *          overflow"; DATAMUNGE_LENGTH_ERROR ("Moore: policy limit exceeded", "Moore: geometry overflow",
 *          "Moore: count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_moore_minimize_run(const datamunge_algorithms_DFA* dfa,
                                                                        const datamunge_algorithms_MooreOptions* options,
                                                                        datamunge_algorithms_MooreRun* out);

/** @brief Moore minimization keeping every round.
 *  @param dfa The machine.  @param options Caps (NULL for defaults).  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_moore_minimize_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_moore_minimize_trace(
    const datamunge_algorithms_DFA* dfa, const datamunge_algorithms_MooreOptions* options,
    datamunge_algorithms_MooreTrace* out);

/** @brief The six-state, two-symbol demo machine of the C++ moore_demo_dfa().
 *  @param out Receives it.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_moore_demo_dfa(datamunge_algorithms_CompleteDfa* out);

/** @brief A one-symbol chain 0 -> 1 -> ... -> states - 1 (self loop) accepting only its last state.
 *  @param states 1..100000.  @param out Receives it.
 *  @return DATAMUNGE_INVALID_ARGUMENT "Moore chain: positive state count required";
 *          DATAMUNGE_LENGTH_ERROR "Moore chain: state cap exceeded"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_moore_chain_dfa(int states, datamunge_algorithms_CompleteDfa* out);

/* ------------------------------------------------------------------ Hopcroft */

/** @brief Hopcroft caps (zero disables each). */
typedef struct datamunge_algorithms_HopcroftOptions {
  size_t max_states;        /**< Completed states (default 100000). */
  size_t max_transitions;   /**< Completed states times alphabet (default 1000000). */
  size_t max_trace_entries; /**< Captured history units (default 1000000). */
} datamunge_algorithms_HopcroftOptions;

/** @brief The C++ defaults. @return Default options. */
DATAMUNGE_C_API datamunge_algorithms_HopcroftOptions datamunge_algorithms_HopcroftOptions_default(void);

/** @brief Hopcroft work counters. */
typedef struct datamunge_algorithms_HopcroftWork {
  size_t prepared_transitions; /**< Inverse-list insertions. */
  size_t splitter_pops;        /**< Worklist removals (last in, first out). */
  size_t symbol_passes;        /**< Symbols examined per popped splitter. */
  size_t predecessor_targets;  /**< Splitter states visited. */
  size_t predecessor_edges;    /**< Inverse edges visited. */
  size_t partition_blocks;     /**< Blocks examined against a preimage. */
  size_t partition_states;     /**< Membership tests. */
  size_t worklist_candidates;  /**< Pending-block equality candidates. */
  size_t splits;               /**< Proper splits. */
} datamunge_algorithms_HopcroftWork;

/** @brief Hopcroft result. Release with datamunge_algorithms_HopcroftRun_free(). */
typedef struct datamunge_algorithms_HopcroftRun {
  datamunge_algorithms_CompleteDfa result; /**< Minimized machine. */
  int* blocks;                             /**< Final block of each completed state. */
  size_t completed_states;                 /**< Completed state count. */
  datamunge_algorithms_HopcroftWork work;  /**< Work counters. */
} datamunge_algorithms_HopcroftRun;

/** @brief Split scheduling (values match C++ HopcroftSchedule). */
typedef enum datamunge_algorithms_HopcroftSchedule {
  DATAMUNGE_ALGORITHMS_HOPCROFT_BOTH = 0,   /**< Pending parent replaced by inside, outside appended. */
  DATAMUNGE_ALGORITHMS_HOPCROFT_INSIDE = 1, /**< Inside appended (smaller or tied). */
  DATAMUNGE_ALGORITHMS_HOPCROFT_OUTSIDE = 2 /**< Strictly smaller outside appended. */
} datamunge_algorithms_HopcroftSchedule;

/** @brief Sorted state set. */
typedef struct datamunge_algorithms_StateSet {
  int* states;  /**< Ascending states. */
  size_t count; /**< Their number. */
} datamunge_algorithms_StateSet;

/** @brief One proper split. */
typedef struct datamunge_algorithms_HopcroftSplit {
  datamunge_algorithms_StateSet parent;           /**< Block before the split. */
  datamunge_algorithms_StateSet inside;           /**< Part inside the preimage. */
  datamunge_algorithms_StateSet outside;          /**< Part outside it. */
  datamunge_algorithms_HopcroftSchedule schedule; /**< Worklist branch. */
} datamunge_algorithms_HopcroftSplit;

/** @brief One splitter/symbol pass. */
typedef struct datamunge_algorithms_HopcroftPass {
  size_t pop_index;                          /**< One-based pop index. */
  int symbol;                                /**< Symbol. */
  datamunge_algorithms_StateSet splitter;    /**< Popped splitter. */
  datamunge_algorithms_StateSet predecessors; /**< Preimage under the symbol. */
  datamunge_algorithms_HopcroftSplit* splits; /**< Proper splits in partition order. */
  size_t split_count;                         /**< Their number. */
} datamunge_algorithms_HopcroftPass;

/** @brief Hopcroft run with its history. Release with datamunge_algorithms_HopcroftTrace_free(). */
typedef struct datamunge_algorithms_HopcroftTrace {
  datamunge_algorithms_HopcroftRun run;          /**< The run. */
  datamunge_algorithms_StateSet* initial_blocks; /**< Accepting block first, then rejecting. */
  size_t initial_block_count;                    /**< Their number (1 or 2). */
  datamunge_algorithms_HopcroftPass* passes;     /**< Passes in order. */
  size_t pass_count;                             /**< Their number. */
  size_t captured_entries;                       /**< History units admitted. */
} datamunge_algorithms_HopcroftTrace;

/** @brief Releases a run and zeroes it (NULL is ignored). @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_HopcroftRun_free(datamunge_algorithms_HopcroftRun* r);
/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HopcroftTrace_free(datamunge_algorithms_HopcroftTrace* t);

/** @brief Hopcroft minimization.
 *  @param dfa The machine.  @param options Caps (NULL for defaults).  @param out Receives the run (zeroed on failure).
 *  @return Statuses of datamunge_algorithms_validate_dfa(); DATAMUNGE_OVERFLOW "Hopcroft sink count";
 *          DATAMUNGE_LENGTH_ERROR ("Hopcroft transition count", "Hopcroft policy limit", "Hopcroft
 *          count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_minimize_run(
    const datamunge_algorithms_DFA* dfa, const datamunge_algorithms_HopcroftOptions* options,
    datamunge_algorithms_HopcroftRun* out);

/** @brief Hopcroft minimization keeping every pass.
 *  @param dfa The machine.  @param options Caps (NULL for defaults).  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_hopcroft_minimize_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopcroft_minimize_trace(
    const datamunge_algorithms_DFA* dfa, const datamunge_algorithms_HopcroftOptions* options,
    datamunge_algorithms_HopcroftTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DFA_MINIMIZATION_H */
