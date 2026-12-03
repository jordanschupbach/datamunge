/** @file petrick.h
 *  @brief Exact minimum-cardinality set covering (Petrick's method) by distributive expansion
 *         and absorption, with per-clause history.
 *
 *  The clause chart is given as clause pointers with per-clause sizes. Term lists are
 *  compressed: term k is ids[offsets[k] .. offsets[k+1]), each sorted ascending.
 *
 *  C++: datamunge/algorithms/petrick.hpp wraps this API (datamunge::algorithms::petrick,
 *  petrick_trace).
 *
 *  Reference: Petrick (1956), A direct determination of the irredundant forms of a Boolean
 *  function from the set of prime implicants, AFCRC-TR-56-110.
 */
#ifndef DATAMUNGE_ALGORITHMS_PETRICK_H
#define DATAMUNGE_ALGORITHMS_PETRICK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A list of sorted id sets in compressed form. */
typedef struct datamunge_algorithms_PetrickTerms {
  int* ids;        /**< Concatenated term ids. */
  size_t* offsets; /**< count + 1 offsets into ids (NULL when count is 0). */
  size_t count;    /**< Number of terms. */
} datamunge_algorithms_PetrickTerms;

/** @brief Expansion and absorption outcome of one clause; its surviving terms are
 *         trace->stage_terms terms [term_begin, term_begin + term_count). */
typedef struct datamunge_algorithms_PetrickStage {
  size_t clause;     /**< Zero-based clause index. */
  size_t generated;  /**< Candidate products, including duplicates. */
  size_t absorbed;   /**< Candidates discarded by subset/duplicate absorption. */
  size_t term_begin; /**< First surviving term in stage_terms. */
  size_t term_count; /**< Number of surviving terms. */
} datamunge_algorithms_PetrickStage;

/** @brief Expansion and history caps; zero disables each (C++ defaults: 1000000, 1000000). */
typedef struct datamunge_algorithms_PetrickOptions {
  size_t max_candidates;    /**< Cumulative generated-product cap. */
  size_t max_trace_entries; /**< Stage and term records plus retained ids. */
} datamunge_algorithms_PetrickOptions;

/** @brief Minimum covers, work counter and optional stages. Release with
 *         datamunge_algorithms_PetrickTrace_free(). */
typedef struct datamunge_algorithms_PetrickTrace {
  datamunge_algorithms_PetrickTerms minimal_covers; /**< All minimum-size covers. */
  size_t generated;                                 /**< Cumulative generated candidates. */
  datamunge_algorithms_PetrickStage* stages;        /**< Completed clauses (trace only). */
  size_t stage_count;                               /**< Number of stages. */
  datamunge_algorithms_PetrickTerms stage_terms;    /**< Surviving terms of all stages. */
} datamunge_algorithms_PetrickTrace;

/** @brief Enumerates all minimum-cardinality covers (no stage history; default caps).
 *  @param clauses Clause pointers; each clause lists alternative covering ids.
 *  @param sizes Clause sizes.
 *  @param count Number of clauses.
 *  @param out Receives the result (zeroed on failure). An empty clause gives no covers; no
 *         clauses gives one empty cover.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Petrick ids must be nonnegative");
 *          DATAMUNGE_LENGTH_ERROR ("Petrick work/history policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_petrick(const int* const* clauses, const size_t* sizes,
                                                              size_t count, datamunge_algorithms_PetrickTrace* out);

/** @brief As datamunge_algorithms_petrick(), recording every completed clause.
 *  @param clauses Clause pointers.
 *  @param sizes Clause sizes.
 *  @param count Number of clauses.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_petrick(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_petrick_trace(const int* const* clauses, const size_t* sizes,
                                                                    size_t count,
                                                                    datamunge_algorithms_PetrickOptions options,
                                                                    datamunge_algorithms_PetrickTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_PetrickTrace_free(datamunge_algorithms_PetrickTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_PETRICK_H */
