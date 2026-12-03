/** @file davis_putnam.h
 *  @brief Davis-Putnam satisfiability by unit, pure-literal and resolution elimination, with
 *         complete formula traces, resolution work counts and a resolution-growth grid formula.
 *
 *  Formulas are compressed clause lists: clause k holds literals[offsets[k] .. offsets[k+1]).
 *
 *  C++: datamunge/algorithms/davis_putnam.hpp wraps this API (datamunge::algorithms::davis_putnam,
 *  davis_putnam_trace, davis_putnam_grid_formula).
 *
 *  Reference: Davis and Putnam (1960), A computing procedure for quantification theory, JACM 7(3), 201-215.
 */
#ifndef DATAMUNGE_ALGORITHMS_DAVIS_PUTNAM_H
#define DATAMUNGE_ALGORITHMS_DAVIS_PUTNAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Elimination rule. */
typedef enum datamunge_algorithms_DpRule {
  DATAMUNGE_ALGORITHMS_DP_UNIT = 0,      /**< First ordered unit clause. */
  DATAMUNGE_ALGORITHMS_DP_PURE = 1,      /**< Smallest literal whose opposite is absent. */
  DATAMUNGE_ALGORITHMS_DP_RESOLUTION = 2 /**< Smallest occurring variable. */
} datamunge_algorithms_DpRule;

/** @brief A CNF formula as compressed clauses. Library-built formulas are released with
 *  datamunge_algorithms_DpFormula_free(). */
typedef struct datamunge_algorithms_DpFormula {
  size_t clause_count; /**< Number of clauses. */
  size_t* offsets;     /**< clause_count+1 offsets into literals. */
  int* literals;       /**< Signed nonzero literals. */
} datamunge_algorithms_DpFormula;

/** @brief Rule applications and resolution work. */
typedef struct datamunge_algorithms_DpWork {
  size_t unit_steps;              /**< Unit eliminations. */
  size_t pure_steps;              /**< Pure-literal eliminations. */
  size_t resolution_steps;        /**< Resolution eliminations. */
  size_t resolution_pairs;        /**< Parent pairs visited. */
  size_t tautological_resolvents; /**< Discarded tautologies. */
  size_t duplicate_resolvents;    /**< Resolvents already present. */
  size_t peak_clauses;            /**< Largest clause count. */
} datamunge_algorithms_DpWork;

/** @brief One elimination and the formula after it. */
typedef struct datamunge_algorithms_DpStep {
  datamunge_algorithms_DpRule rule;     /**< Rule used. */
  int literal;                          /**< True unit/pure literal, or the resolution variable. */
  size_t before_clauses;                /**< Clauses before the step. */
  size_t positive_clauses;              /**< Resolution parents with the positive pivot. */
  size_t negative_clauses;              /**< Resolution parents with the negative pivot. */
  size_t pairs;                         /**< Parent pairs. */
  size_t tautologies;                   /**< Tautological resolvents. */
  size_t duplicates;                    /**< Duplicate resolvents. */
  datamunge_algorithms_DpFormula after; /**< Formula after the step (sorted clauses). */
} datamunge_algorithms_DpStep;

/** @brief Complete elimination history. Release with datamunge_algorithms_DpTrace_free(). */
typedef struct datamunge_algorithms_DpTrace {
  int num_vars;                           /**< Variable bound. */
  bool satisfiable;                       /**< Verdict. */
  datamunge_algorithms_DpFormula initial; /**< Normalized input. */
  datamunge_algorithms_DpStep* steps;     /**< Transitions. */
  size_t step_count;                      /**< Number of transitions. */
  datamunge_algorithms_DpWork work;       /**< Work. */
} datamunge_algorithms_DpTrace;

/** @brief Satisfiability of a CNF over variables 1..num_vars.
 *  @param num_vars Variable bound.
 *  @param clauses The formula.
 *  @param out Receives the verdict.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Davis-Putnam negative variable bound",
 *          "Davis-Putnam literal outside domain"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_davis_putnam(int num_vars,
                                                                   const datamunge_algorithms_DpFormula* clauses,
                                                                   bool* out);

/** @brief The same elimination with every formula recorded.
 *  @param num_vars Variable bound.
 *  @param clauses The formula.
 *  @param max_clauses Cap on stored clauses; zero disables it.
 *  @param max_pairs Cap on cumulative resolution pairs; zero disables it.
 *  @param max_trace_entries Cap on cumulative snapshot entries; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_davis_putnam(), plus DATAMUNGE_LENGTH_ERROR ("Davis-Putnam resource limit"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_davis_putnam_trace(int num_vars,
                                                                         const datamunge_algorithms_DpFormula* clauses,
                                                                         size_t max_clauses, size_t max_pairs,
                                                                         size_t max_trace_entries,
                                                                         datamunge_algorithms_DpTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_DpTrace_free(datamunge_algorithms_DpTrace* trace);

/** @brief Releases a library-built formula and zeroes it (NULL is ignored).
 *  @param formula The formula. */
DATAMUNGE_C_API void datamunge_algorithms_DpFormula_free(datamunge_algorithms_DpFormula* formula);

/** @brief Grid formula {1,x_i}, {-1,y_i}, {-x_1..-x_k}, {-y_1..-y_k} (x_i = 2+i, y_i = 2+k+i).
 *  @param order k (positive).
 *  @param max_clauses Cap on 2k+2 clauses; zero disables it.
 *  @param out Receives the formula (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Davis-Putnam grid order must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("Davis-Putnam grid variable ids overflow", "Davis-Putnam resource
 *          limit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_davis_putnam_grid_formula(size_t order, size_t max_clauses,
                                                                                datamunge_algorithms_DpFormula* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DAVIS_PUTNAM_H */
