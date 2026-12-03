/** @file stable_matching.h
 *  @brief Gale-Shapley deferred acceptance (FIFO proposer queue) on complete strict preferences,
 *         with work counters, a full proposal history, stability diagnostics, rank summaries,
 *         bounded exhaustive enumeration of stable matchings and preference generators.
 *
 *  Preferences are flat row-major n x n arrays: row a lists the IDs on the other side, favorite
 *  first, and every row must be a permutation of 0..n-1.
 *
 *  C++: datamunge/algorithms/stable_matching.hpp wraps this API (datamunge::algorithms::gale_shapley
 *  and friends).
 *
 *  Reference: Gale and Shapley (1962), College Admissions and the Stability of Marriage,
 *  American Mathematical Monthly 69(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_STABLE_MATCHING_H
#define DATAMUNGE_ALGORITHMS_STABLE_MATCHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Sentinel for an unmatched agent. */
#define DATAMUNGE_ALGORITHMS_UNMATCHED ((size_t)-1)

/** @brief Mutual partner maps. Library-built results are released with
 *         datamunge_algorithms_StableMatchingResult_free(). */
typedef struct datamunge_algorithms_StableMatchingResult {
  size_t* proposer_match; /**< Reviewer of each proposer, or DATAMUNGE_ALGORITHMS_UNMATCHED. */
  size_t proposer_size;   /**< Length of proposer_match. */
  size_t* reviewer_match; /**< Proposer of each reviewer, or DATAMUNGE_ALGORITHMS_UNMATCHED. */
  size_t reviewer_size;   /**< Length of reviewer_match. */
  size_t proposals;       /**< Proposals made by the matcher (0 for candidates). */
} datamunge_algorithms_StableMatchingResult;

/** @brief Two complete preference tables of one side size. Release with
 *         datamunge_algorithms_StableMatchingProfile_free(). */
typedef struct datamunge_algorithms_StableMatchingProfile {
  size_t n;                     /**< Side size. */
  size_t* proposer_preferences; /**< n x n row-major proposer rows. */
  size_t* reviewer_preferences; /**< n x n row-major reviewer rows. */
} datamunge_algorithms_StableMatchingProfile;

/** @brief Rank-table and FIFO decision counts of one run. */
typedef struct datamunge_algorithms_GaleShapleyWork {
  size_t rank_entries;         /**< Reviewer inverse-rank entries written. */
  size_t proposals;            /**< Proposals made. */
  size_t accepted_free;        /**< Proposals held by free reviewers. */
  size_t replacements;         /**< Proposals replacing an incumbent. */
  size_t rejections;           /**< Proposals rejected immediately. */
  size_t queue_pushes;         /**< FIFO appends. */
  size_t queue_pops;           /**< FIFO removals. */
  size_t peak_free;            /**< Largest queue length. */
  size_t next_choice_advances; /**< Next-choice increments. */
} datamunge_algorithms_GaleShapleyWork;

/** @brief One proposal decision with before/after state (arrays owned by the trace). */
typedef struct datamunge_algorithms_GaleShapleyEvent {
  size_t number;          /**< One-based proposal number. */
  size_t proposer;        /**< Proposer popped from the queue. */
  size_t reviewer;        /**< Reviewer proposed to. */
  size_t held;            /**< Incumbent before the proposal, or UNMATCHED. */
  size_t newly_free;      /**< Displaced or rejected proposer, or UNMATCHED. */
  const char* decision;   /**< "accept-free", "replace" or "reject" (static string). */
  size_t* next_choice;    /**< n next-choice indices after the proposal. */
  size_t* proposer_match; /**< n proposer partners after the decision. */
  size_t* reviewer_match; /**< n reviewer partners after the decision. */
  size_t* queue_before;   /**< Queue contents before the pop. */
  size_t queue_before_size; /**< Length of queue_before. */
  size_t* queue_after;    /**< Queue contents after the decision. */
  size_t queue_after_size;  /**< Length of queue_after. */
} datamunge_algorithms_GaleShapleyEvent;

/** @brief Result, work, inputs, reviewer rank table and every proposal. Release with
 *         datamunge_algorithms_GaleShapleyTrace_free(). */
typedef struct datamunge_algorithms_GaleShapleyTrace {
  datamunge_algorithms_StableMatchingResult result; /**< Proposer-optimal matching. */
  datamunge_algorithms_GaleShapleyWork work;        /**< Work counters. */
  size_t n;                                         /**< Side size. */
  size_t* proposer_preferences;                     /**< n x n copy of the proposer rows. */
  size_t* reviewer_preferences;                     /**< n x n copy of the reviewer rows. */
  size_t* reviewer_rank;                            /**< n x n zero-based reviewer inverse ranks. */
  datamunge_algorithms_GaleShapleyEvent* events;    /**< Proposals in order. */
  size_t event_count;                               /**< Number of events. */
  size_t captured_entries;                          /**< Rows, cells and event elements retained. */
} datamunge_algorithms_GaleShapleyTrace;

/** @brief A mutually preferred pair (ranks are one-based; n+1 means unmatched). */
typedef struct datamunge_algorithms_StableBlockingPair {
  size_t proposer;              /**< Proposer ID. */
  size_t reviewer;              /**< Reviewer ID. */
  size_t proposer_rank;         /**< Reviewer's rank in the proposer's row. */
  size_t reviewer_rank;         /**< Proposer's rank in the reviewer's row. */
  size_t proposer_partner_rank; /**< Proposer's current partner rank. */
  size_t reviewer_partner_rank; /**< Reviewer's current partner rank. */
} datamunge_algorithms_StableBlockingPair;

/** @brief Feasibility and all blocking pairs of a candidate. Release with
 *         datamunge_algorithms_StabilityDiagnostics_free(). */
typedef struct datamunge_algorithms_StabilityDiagnostics {
  bool feasible;          /**< Correct sizes, ranges and mutual inverse maps. */
  bool complete;          /**< Feasible and everyone matched. */
  bool stable;            /**< Feasible with no blocking pair. */
  size_t pairs_examined;  /**< Pairs examined (0 when infeasible). */
  datamunge_algorithms_StableBlockingPair* blocking_pairs; /**< Witnesses, proposer-major. */
  size_t blocking_pair_count; /**< Number of witnesses. */
} datamunge_algorithms_StabilityDiagnostics;

/** @brief One-based partner ranks of a perfect matching. Release with
 *         datamunge_algorithms_StableMatchingRanks_free(). */
typedef struct datamunge_algorithms_StableMatchingRanks {
  size_t n;                      /**< Side size. */
  size_t* proposer_ranks;        /**< Rank of each proposer's partner. */
  size_t* reviewer_ranks;        /**< Rank of each reviewer's partner. */
  size_t proposer_first_choices; /**< Proposers with rank 1. */
  size_t reviewer_first_choices; /**< Reviewers with rank 1. */
  bool has_agents;               /**< n > 0. */
  double proposer_mean;          /**< Mean proposer rank (0 when empty). */
  double reviewer_mean;          /**< Mean reviewer rank (0 when empty). */
} datamunge_algorithms_StableMatchingRanks;

/** @brief Stable perfect matchings found by exhaustive search. Release with
 *         datamunge_algorithms_StableMatchingEnumeration_free(). */
typedef struct datamunge_algorithms_StableMatchingEnumeration {
  size_t candidates_tested; /**< Permutations tested (n!). */
  size_t pairs_examined;    /**< Pair tests, stopping at the first block. */
  size_t n;                 /**< Side size. */
  size_t matching_count;    /**< Stable matchings found, in lexicographic order. */
  size_t* proposer_matches; /**< matching_count x n proposer maps. */
  size_t* reviewer_matches; /**< matching_count x n reviewer maps. */
} datamunge_algorithms_StableMatchingEnumeration;

/** @brief Runs FIFO deferred acceptance.
 *  @param proposer_preferences n x n proposer rows.
 *  @param reviewer_preferences n x n reviewer rows.
 *  @param n Side size.
 *  @param out Receives the matching (zeroed on failure).
 *  @param work Receives the counters (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gale_shapley: preference ID out of range",
 *          "gale_shapley: preference row is not a permutation"); DATAMUNGE_LENGTH_ERROR
 *          ("stable matching count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gale_shapley(const size_t* proposer_preferences,
                                                                   const size_t* reviewer_preferences, size_t n,
                                                                   datamunge_algorithms_StableMatchingResult* out,
                                                                   datamunge_algorithms_GaleShapleyWork* work);

/** @brief Worst-case proposals n(n-1)+1 (0 for n = 0).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("stable matching count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gale_shapley_proposal_bound(size_t n, size_t* out);

/** @brief Worst-case trace entry count 3(n + n^2) + bound * (1 + 5n).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("stable matching count overflow",
 *          "gale_shapley trace vector capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gale_shapley_trace_entries(size_t n, size_t* out);

/** @brief Runs deferred acceptance and records every proposal.
 *  @param max_entries Quota on datamunge_algorithms_gale_shapley_trace_entries(n) (0 disables).
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_gale_shapley(), plus DATAMUNGE_LENGTH_ERROR
 *          ("gale_shapley: trace admission quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gale_shapley_trace(const size_t* proposer_preferences,
                                                                         const size_t* reviewer_preferences, size_t n,
                                                                         size_t max_entries,
                                                                         datamunge_algorithms_GaleShapleyTrace* out);

/** @brief Whether a candidate is feasible and has no blocking pair.
 *  @param proposer_match Candidate proposer map.
 *  @param proposer_size Its length.
 *  @param reviewer_match Candidate reviewer map.
 *  @param reviewer_size Its length.
 *  @param proposer_preferences n x n proposer rows.
 *  @param reviewer_preferences n x n reviewer rows.
 *  @param n Side size.
 *  @param out Receives the verdict.
 *  @return As datamunge_algorithms_gale_shapley() for the preference checks. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_is_stable(const size_t* proposer_match, size_t proposer_size,
                                                                const size_t* reviewer_match, size_t reviewer_size,
                                                                const size_t* proposer_preferences,
                                                                const size_t* reviewer_preferences, size_t n,
                                                                bool* out);

/** @brief Feasibility and every blocking pair (all zero/false for an infeasible candidate).
 *  @param max_pairs Quota on n*n witnesses (0 disables).
 *  @return As datamunge_algorithms_is_stable(), plus DATAMUNGE_LENGTH_ERROR
 *          ("stable blocking pair admission quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_diagnostics(
    const size_t* proposer_match, size_t proposer_size, const size_t* reviewer_match, size_t reviewer_size,
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n, size_t max_pairs,
    datamunge_algorithms_StabilityDiagnostics* out);

/** @brief Swaps the roles of a feasible candidate (n = proposer_size).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cannot reverse malformed matching"); NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_reverse_stable_matching(
    const size_t* proposer_match, size_t proposer_size, const size_t* reviewer_match, size_t reviewer_size,
    size_t proposals, datamunge_algorithms_StableMatchingResult* out);

/** @brief One-based partner ranks of a perfect feasible matching.
 *  @return As datamunge_algorithms_is_stable(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("rank summary requires perfect mutual maps") and DATAMUNGE_LENGTH_ERROR on overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_ranks(
    const size_t* proposer_match, size_t proposer_size, const size_t* reviewer_match, size_t reviewer_size,
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n,
    datamunge_algorithms_StableMatchingRanks* out);

/** @brief n! with overflow checking.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("stable matching count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_permutations(size_t n, size_t* out);

/** @brief Tests every perfect matching in lexicographic order and keeps the stable ones.
 *  @param max_permutations Quota on n! (0 disables).
 *  @return As datamunge_algorithms_gale_shapley(), plus DATAMUNGE_LENGTH_ERROR
 *          ("stable matching enumeration admission quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_enumerate_stable_matchings(
    const size_t* proposer_preferences, const size_t* reviewer_preferences, size_t n, size_t max_permutations,
    datamunge_algorithms_StableMatchingEnumeration* out);

/** @brief A 5 x 5 profile: identity rows shuffled (Fisher-Yates with the library's bounded
 *         sampler over MT19937-64 seeded 20240927), proposer rows first.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_example_preferences(
    datamunge_algorithms_StableMatchingProfile* out);

/** @brief Every agent ranks its same-index counterpart first, then the rest ascending.
 *  @param max_entries Quota on 2(n + n^2) (0 disables).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("stable matching count overflow",
 *          "stable preference generation quota"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_mutual_first_preferences(
    size_t n, size_t max_entries, datamunge_algorithms_StableMatchingProfile* out);

/** @brief Every row is 0, 1, ..., n-1.
 *  @return As datamunge_algorithms_stable_matching_mutual_first_preferences(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_stable_matching_common_preferences(
    size_t n, size_t max_entries, datamunge_algorithms_StableMatchingProfile* out);

/** @brief Releases the maps of a result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StableMatchingResult_free(datamunge_algorithms_StableMatchingResult* result);
/** @brief Releases a profile and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StableMatchingProfile_free(datamunge_algorithms_StableMatchingProfile* profile);
/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_GaleShapleyTrace_free(datamunge_algorithms_GaleShapleyTrace* trace);
/** @brief Releases diagnostics and zeroes them (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StabilityDiagnostics_free(datamunge_algorithms_StabilityDiagnostics* diagnostics);
/** @brief Releases a rank summary and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StableMatchingRanks_free(datamunge_algorithms_StableMatchingRanks* ranks);
/** @brief Releases an enumeration and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_StableMatchingEnumeration_free(
    datamunge_algorithms_StableMatchingEnumeration* enumeration);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STABLE_MATCHING_H */
