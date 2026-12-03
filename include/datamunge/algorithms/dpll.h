/** @file dpll.h
 *  @brief Deterministic DPLL satisfiability search (unit propagation, pure literals, branching on
 *         the first unassigned variable) with complete event traces and work counts, a model
 *         checker and the reproducible random 3-CNF generator.
 *
 *  Clause lists are compressed: clause k holds literals[offsets[k] .. offsets[k+1]).
 *  Assignments are dense: entry v in {-1, 0, +1} for variables 1..num_vars, entry 0 unused.
 *
 *  C++: datamunge/algorithms/dpll.hpp wraps this API (datamunge::algorithms::dpll_sat, dpll_sat_work,
 *  dpll_sat_trace, cnf_assignment_satisfies, random_3sat_formula).
 *
 *  References: M. Davis, G. Logemann and D. Loveland (1962), A machine program for theorem-proving,
 *  CACM 5(7), 394-397; D. Mitchell, B. Selman and H. Levesque (1992), Hard and Easy Distributions of
 *  SAT Problems, AAAI-92, 459-465.
 */
#ifndef DATAMUNGE_ALGORITHMS_DPLL_H
#define DATAMUNGE_ALGORITHMS_DPLL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A CNF as compressed clauses. Library-built clause lists are released with
 *  datamunge_algorithms_CnfClauses_free(). */
typedef struct datamunge_algorithms_CnfClauses {
  size_t clause_count; /**< Number of clauses. */
  size_t* offsets;     /**< clause_count+1 offsets. */
  int* literals;       /**< Signed literals. */
} datamunge_algorithms_CnfClauses;

/** @brief Verdict and total model. Release with datamunge_algorithms_SatResult_free(). */
typedef struct datamunge_algorithms_SatResult {
  bool satisfiable;    /**< Verdict. */
  int* assignment;     /**< num_vars+1 entries of +/-1 (index 0 unused) on SAT; NULL on UNSAT. */
  size_t assignment_size; /**< num_vars+1 on SAT, 0 on UNSAT. */
} datamunge_algorithms_SatResult;

/** @brief Search event kind. */
typedef enum datamunge_algorithms_DpllEventKind {
  DATAMUNGE_ALGORITHMS_DPLL_ENTER = 0,     /**< Enter a node. */
  DATAMUNGE_ALGORITHMS_DPLL_UNIT = 1,      /**< Unit assignment. */
  DATAMUNGE_ALGORITHMS_DPLL_PURE = 2,      /**< Pure-literal assignment. */
  DATAMUNGE_ALGORITHMS_DPLL_CONFLICT = 3,  /**< A clause is false. */
  DATAMUNGE_ALGORITHMS_DPLL_BACKTRACK = 4, /**< Return from a failed child. */
  DATAMUNGE_ALGORITHMS_DPLL_EXHAUSTED = 5, /**< Both branches failed. */
  DATAMUNGE_ALGORITHMS_DPLL_SATISFIED = 6  /**< Every clause is true. */
} datamunge_algorithms_DpllEventKind;

/** @brief Logical work. */
typedef struct datamunge_algorithms_DpllWork {
  size_t nodes;          /**< Entered nodes, including the root. */
  size_t decisions;      /**< Branching nodes. */
  size_t branches;       /**< Child attempts. */
  size_t unit_steps;     /**< Unit assignments. */
  size_t pure_steps;     /**< Pure assignments. */
  size_t conflicts;      /**< Conflicts. */
  size_t backtracks;     /**< Failed-child returns. */
  size_t max_depth;      /**< Maximum decision depth. */
  size_t clause_visits;  /**< Clauses inspected. */
  size_t literal_visits; /**< Literal occurrences inspected. */
} datamunge_algorithms_DpllWork;

/** @brief One event; its partial assignment is trace.assignments[index*(num_vars+1) .. +num_vars+1). */
typedef struct datamunge_algorithms_DpllEvent {
  datamunge_algorithms_DpllEventKind kind; /**< Kind. */
  size_t node;    /**< Current node. */
  size_t parent;  /**< Parent, or SIZE_MAX at the root. */
  size_t depth;   /**< Decision depth. */
  int literal;    /**< Assigned/entered/failed-child literal, else 0. */
  size_t clause;  /**< Unit/conflict clause, else the clause count. */
} datamunge_algorithms_DpllEvent;

/** @brief Complete search history. Release with datamunge_algorithms_DpllTrace_free(). */
typedef struct datamunge_algorithms_DpllTrace {
  int num_vars;                             /**< Variable bound. */
  datamunge_algorithms_CnfClauses clauses;  /**< Copy of the input. */
  datamunge_algorithms_SatResult result;    /**< Verdict and model. */
  datamunge_algorithms_DpllWork work;       /**< Work. */
  datamunge_algorithms_DpllEvent* events;   /**< Events in order. */
  size_t event_count;                       /**< Number of events. */
  int* assignments;                         /**< event_count*(num_vars+1) snapshots. */
  size_t captured_entries;                  /**< Logical history entries. */
} datamunge_algorithms_DpllTrace;

/** @brief DPLL satisfiability.
 *  @param num_vars Nonnegative variable bound.
 *  @param clauses The CNF (offsets/literals read-only).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DPLL variable count must be nonnegative", "DPLL literal
 *          outside variable domain"); DATAMUNGE_LENGTH_ERROR ("DPLL count overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dpll_sat(int num_vars, const datamunge_algorithms_CnfClauses* clauses,
                                                               datamunge_algorithms_SatResult* out);

/** @brief DPLL satisfiability with work counts.
 *  @param num_vars Variable bound.
 *  @param clauses The CNF.
 *  @param out Receives the result (zeroed on failure).
 *  @param work Receives the work.
 *  @return As datamunge_algorithms_dpll_sat(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dpll_sat_work(int num_vars,
                                                                    const datamunge_algorithms_CnfClauses* clauses,
                                                                    datamunge_algorithms_SatResult* out,
                                                                    datamunge_algorithms_DpllWork* work);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_SatResult_free(datamunge_algorithms_SatResult* result);

/** @brief DPLL with every event and partial assignment recorded.
 *  @param num_vars Variable bound.
 *  @param clauses The CNF.
 *  @param max_trace_entries Cap on logical entries; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_dpll_sat(), plus DATAMUNGE_LENGTH_ERROR ("DPLL capture/generator cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dpll_sat_trace(int num_vars,
                                                                     const datamunge_algorithms_CnfClauses* clauses,
                                                                     size_t max_trace_entries,
                                                                     datamunge_algorithms_DpllTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DpllTrace_free(datamunge_algorithms_DpllTrace* trace);

/** @brief Whether a total +/-1 model satisfies every clause.
 *  @param num_vars Variable bound.
 *  @param clauses The CNF.
 *  @param assignment num_vars+1 entries.
 *  @param assignment_size Must be num_vars+1.
 *  @param out Receives the verdict.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CNF total model size mismatch", "CNF model must be total
 *          +/-1", and the dpll_sat() domain errors). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cnf_assignment_satisfies(int num_vars,
                                                                               const datamunge_algorithms_CnfClauses* clauses,
                                                                               const int* assignment,
                                                                               size_t assignment_size, bool* out);

/** @brief Random 3-CNF: per clause three distinct variables engine()%n+1, each with sign engine()&1.
 *  @param num_vars At least 3.
 *  @param num_clauses Number of clauses.
 *  @param engine MT19937 engine (advanced).
 *  @param max_literals Cap on 3*num_clauses; zero disables it.
 *  @param out Receives the clauses (zeroed on failure).
 *  @param draws Receives the number of 32-bit outputs consumed (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("random3-SAT requires at least three variables");
 *          DATAMUNGE_LENGTH_ERROR ("random3-SAT literal count overflow", "DPLL capture/generator cap exceeded");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_random_3sat_formula(int num_vars, size_t num_clauses,
                                                                          datamunge_random_MersenneTwister32* engine,
                                                                          size_t max_literals,
                                                                          datamunge_algorithms_CnfClauses* out,
                                                                          size_t* draws);

/** @brief Source of raw 32-bit engine outputs for random_3sat_formula_with() (e.g. a std::mt19937). */
typedef uint32_t (*datamunge_algorithms_Next32)(void* engine);

/** @brief random_3sat_formula() over any 32-bit engine: @p next(@p engine) is called once per output.
 *  @param next Returns the next raw 32-bit output; it must not fail.
 *  @param engine Passed to @p next.
 *  The other parameters and errors are as for datamunge_algorithms_random_3sat_formula(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_random_3sat_formula_with(int num_vars, size_t num_clauses,
                                                                               datamunge_algorithms_Next32 next,
                                                                               void* engine, size_t max_literals,
                                                                               datamunge_algorithms_CnfClauses* out,
                                                                               size_t* draws);

/** @brief Releases library-built clauses and zeroes them (NULL is ignored).
 *  @param clauses The clauses. */
DATAMUNGE_C_API void datamunge_algorithms_CnfClauses_free(datamunge_algorithms_CnfClauses* clauses);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DPLL_H */
