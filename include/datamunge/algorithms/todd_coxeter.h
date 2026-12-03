/** @file todd_coxeter.h
 *  @brief Todd-Coxeter coset enumeration (HLT strategy with lookahead-free fill): enumerate the
 *         cosets of a subgroup H = <subgroup words> in a finitely presented group
 *         <generators | relators>, scanning and filling relator cycles, processing coincidences
 *         with a union-find, and reporting the index, the coset table and its compact quotient
 *         action, work counters and an optional event record. Resource limits stop the
 *         enumeration as "unresolved" (index -1) rather than failing.
 *
 *  Words are signed generator numbers: g (1-based) or -g for its inverse. Internally generator g
 *  maps to symbol 2(g-1) and its inverse to 2(g-1)+1; table rows hold one column per symbol.
 *
 *  C++: datamunge/algorithms/todd_coxeter.hpp wraps this API (datamunge::algorithms::todd_coxeter_run,
 *  todd_coxeter_trace, todd_coxeter_index).
 *
 *  Reference: Todd and Coxeter (1936), A Practical Method for Enumerating Cosets of a Finite
 *  Abstract Group, Proc. Edinburgh Math. Soc. 5(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_TODD_COXETER_H
#define DATAMUNGE_ALGORITHMS_TODD_COXETER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed list of words (words[i] has sizes[i] signed generators). */
typedef struct datamunge_algorithms_ToddWords {
  const int* const* words; /**< Word pointers. */
  const size_t* sizes;     /**< Word lengths. */
  size_t count;            /**< Number of words. */
} datamunge_algorithms_ToddWords;

/** @brief Enumeration limits (zero disables a limit, except max_cosets which must be positive). */
typedef struct datamunge_algorithms_ToddOptions {
  size_t max_cosets;         /**< Ever-defined cosets (default 200000); reaching it is unresolved. */
  size_t max_table_cells;    /**< Rows times 2 * ngen (default 2000000); reaching it is unresolved. */
  size_t max_operations;     /**< Selected kernel events (default 20000000); reaching it is unresolved. */
  size_t max_word_symbols;   /**< Total supplied word symbols (default 1000000). */
  size_t max_history_values; /**< Event records plus copied scan symbols (default 1000000). */
} datamunge_algorithms_ToddOptions;

/** @brief One event. */
typedef struct datamunge_algorithms_ToddStep {
  const char* action; /**< Static "define", "link", "merge", "relator" or "subgroup". */
  int coset;          /**< Involved root or new row. */
  int other;          /**< Linked/merged partner, -1 without one. */
  int symbol;         /**< Internal symbol, -1 without one. */
  size_t defined;     /**< Ever-defined rows after the event. */
  size_t live;        /**< Live cosets. */
  int* word;          /**< Internal scan symbols (scan events), else NULL. */
  size_t word_size;   /**< Number of symbols. */
} datamunge_algorithms_ToddStep;

/** @brief Index, tables, counters and history. Release with datamunge_algorithms_ToddRun_free(). */
typedef struct datamunge_algorithms_ToddRun {
  long long index;          /**< Index when closed, else -1. */
  bool closed;              /**< Enumeration completed. */
  const char* stop;         /**< Static "complete", "coset limit", "table limit" or "operation limit". */
  int* table;               /**< rows x columns links normalized to representatives (-1 undefined). */
  size_t rows;              /**< Ever-defined rows. */
  size_t columns;           /**< 2 * ngen. */
  int* representatives;     /**< Representative of every row. */
  int* live;                /**< Surviving row ids, ascending. */
  size_t live_count;        /**< Number of live rows. */
  int* compact_table;       /**< live_count x columns action on compact ids (closed only, else NULL). */
  size_t definitions;       /**< Ever-defined cosets. */
  size_t coincidences;      /**< Successful merges. */
  size_t word_scans;        /**< Relator/subgroup scans. */
  size_t symbol_visits;     /**< Scan transitions traversed. */
  size_t operations;        /**< Selected kernel events. */
  datamunge_algorithms_ToddStep* steps; /**< Events (trace only). */
  size_t step_count;        /**< Number of events. */
} datamunge_algorithms_ToddRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_ToddOptions datamunge_algorithms_ToddOptions_default(void);

/** @brief Enumerates the cosets of the subgroup in the presented group on @p ngen generators.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure); resource limits give an unresolved run, not a failure.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Todd generator/coset controls", "Todd signed generator");
 *          DATAMUNGE_LENGTH_ERROR ("Todd int coset capacity", "Todd words capacity", "Todd complete words",
 *          "Todd counter capacity", "Todd int rows", "Todd table capacity"); DATAMUNGE_LOGIC_ERROR
 *          ("Todd closed row has gap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_todd_coxeter_run(int ngen, datamunge_algorithms_ToddWords relators,
                                                                       datamunge_algorithms_ToddWords subgroup,
                                                                       const datamunge_algorithms_ToddOptions* options,
                                                                       datamunge_algorithms_ToddRun* out);

/** @brief As datamunge_algorithms_todd_coxeter_run(), also recording every event
 *         (additional DATAMUNGE_LENGTH_ERROR "Todd history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_todd_coxeter_trace(int ngen, datamunge_algorithms_ToddWords relators,
                                                                         datamunge_algorithms_ToddWords subgroup,
                                                                         const datamunge_algorithms_ToddOptions* options,
                                                                         datamunge_algorithms_ToddRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_ToddRun_free(datamunge_algorithms_ToddRun* run);

/** @brief Index with default limits except the coset cap, or -1 when unresolved.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Todd positive coset cap"); DATAMUNGE_LENGTH_ERROR
 *          ("Todd int coset cap"); the errors of datamunge_algorithms_todd_coxeter_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_todd_coxeter_index(int ngen, datamunge_algorithms_ToddWords relators,
                                                                         datamunge_algorithms_ToddWords subgroup,
                                                                         long long max_cosets, long long* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TODD_COXETER_H */
