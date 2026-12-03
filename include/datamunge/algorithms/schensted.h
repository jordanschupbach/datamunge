/** @file schensted.h
 *  @brief Schensted row insertion (RSK insertion/recording tableaux) with optional row
 *         histories, and a paired-tableau diagram.
 *
 *  C++: datamunge/algorithms/schensted.hpp wraps this API (schensted_run(), schensted_trace(),
 *  rsk_insert(), schensted_diagram()).
 *
 *  Reference: C. Schensted (1961), Longest increasing and decreasing subsequences, Canadian
 *  Journal of Mathematics 13, 179-191.
 */
#ifndef DATAMUNGE_ALGORITHMS_SCHENSTED_H
#define DATAMUNGE_ALGORITHMS_SCHENSTED_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/diagram.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Input, row-scan and row-history caps; zero disables a cap (C++ `SchenstedOptions`). */
typedef struct datamunge_algorithms_SchenstedOptions {
  size_t max_values;        /**< Sequence length cap (also bounded by INT_MAX labels). */
  size_t max_comparisons;   /**< Cap on row value comparisons. */
  size_t max_trace_entries; /**< Cap on captured before/after row values plus one per decision. */
} datamunge_algorithms_SchenstedOptions;

/** @brief The C++ defaults: 100000 values, 10^7 comparisons, 10^6 history entries. */
#define DATAMUNGE_ALGORITHMS_SCHENSTED_OPTIONS_INIT {100000u, 10000000u, 1000000u}

/** @brief One row decision (C++ `SchenstedStep`); its rows live in the run's history array. */
typedef struct datamunge_algorithms_SchenstedStep {
  size_t input_index; /**< Zero-based insertion event. */
  size_t row;         /**< Row receiving the carried value. */
  size_t column;      /**< First-greater slot or append position. */
  int carried;        /**< Value entering this row. */
  bool bumped;        /**< True when a greater value was replaced. */
  int outgoing;       /**< Bumped value (0 on an append). */
  size_t comparisons; /**< Row comparisons of this decision. */
  size_t before;      /**< Offset of the row before the change in the history array. */
  size_t before_size; /**< Its length (0 for a new row). */
  size_t after;       /**< Offset of the row after the change in the history array. */
  size_t after_size;  /**< Its length. */
} datamunge_algorithms_SchenstedStep;

/** @brief Tableau pair, counters and (trace mode) row decisions. P and Q share their row shape:
 *         row r occupies [row_offsets[r], row_offsets[r+1]) of both @c p and @c q.
 *         Release with datamunge_algorithms_SchenstedRun_free(). */
typedef struct datamunge_algorithms_SchenstedRun {
  int* p;                                   /**< Insertion tableau, row-major. */
  int* q;                                   /**< Recording tableau (1-based step labels). */
  size_t* row_offsets;                      /**< row_count + 1 offsets (NULL when empty). */
  size_t row_count;                         /**< Number of rows. */
  size_t comparisons;                       /**< Row value comparisons. */
  size_t bumps;                             /**< Values bumped to a later row. */
  size_t appends;                           /**< Terminal appends (one per value). */
  datamunge_algorithms_SchenstedStep* steps; /**< Row decisions (trace mode only). */
  size_t step_count;                        /**< Their number. */
  int* history;                             /**< Captured row values referenced by the steps. */
  size_t history_size;                      /**< Their number. */
} datamunge_algorithms_SchenstedRun;

/** @brief Releases the arrays of a run and zeroes it.
 *  @param run The run, or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_SchenstedRun_free(datamunge_algorithms_SchenstedRun* run);

/** @brief Schensted row insertion of @p values in order: each row replaces its first value
 *         strictly greater than the carried value and bumps it to the next row, or appends it
 *         (recording step + 1 in Q).
 *  @param values The sequence (duplicates allowed).
 *  @param n Its length.
 *  @param options Caps (NULL for the defaults).
 *  @param capture Whether to record every row decision with the row before and after.
 *  @param out Receives the run (zeroed first; release with datamunge_algorithms_SchenstedRun_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Schensted: source/label policy",
 *          "Schensted: comparison policy", "Schensted: row geometry", "Schensted: history
 *          policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_schensted(const int* values, size_t n,
                                                               const datamunge_algorithms_SchenstedOptions* options,
                                                               bool capture, datamunge_algorithms_SchenstedRun* out);

/** @brief Draws P and Q side by side as grids of labelled boxes ("Actual P", "Actual Q"), or an
 *         "Actual empty P and Q" label for no rows. Diagram scale 48 px per unit, 1100 px wide.
 *  @param p_rows Row pointers of P.  @param p_sizes Row lengths of P.  @param p_count Rows of P.
 *  @param q_rows Row pointers of Q.  @param q_sizes Row lengths of Q.  @param q_count Rows of Q.
 *  @param max_cells Cap on the P + Q cell count (C++ default 10000); 0 disables it.
 *  @param out Receives the new diagram (release with datamunge_plot_Diagram_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Schensted diagram: row count", "Schensted
 *          diagram: partition shape"); DATAMUNGE_LENGTH_ERROR ("Schensted diagram: cell
 *          capacity", "Schensted diagram: cell policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_schensted_diagram(const int* const* p_rows, const size_t* p_sizes,
                                                                       size_t p_count, const int* const* q_rows,
                                                                       const size_t* q_sizes, size_t q_count,
                                                                       size_t max_cells, datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SCHENSTED_H */
