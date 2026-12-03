/** @file hungarian.h
 *  @brief Square minimum-cost assignment by the shortest-augmenting-path Hungarian algorithm
 *         (primal-dual potentials), with work counters and optional boundary snapshots.
 *
 *  The cost matrix is given as row pointers plus row lengths, so non-square input is diagnosed
 *  here.
 *
 *  C++: datamunge/algorithms/hungarian.hpp wraps this API.
 *
 *  References: H. W. Kuhn (1955), The Hungarian method for the assignment problem, Naval Research
 *  Logistics Quarterly 2; J. Munkres (1957), J. SIAM 5(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_HUNGARIAN_H
#define DATAMUNGE_ALGORITHMS_HUNGARIAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Column-to-row value of an unmatched column in event snapshots. */
#define DATAMUNGE_ALGORITHMS_ASSIGNMENT_UNMATCHED SIZE_MAX

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_AssignmentOptions {
  size_t max_input_cells;     /**< Cap on n * n. */
  size_t max_history_entries; /**< Cap on event entries, 1 + 4n per event (trace only). */
} datamunge_algorithms_AssignmentOptions;

/** @brief Event kind (C++ AssignmentEventKind). */
typedef enum datamunge_algorithms_AssignmentEventKind {
  DATAMUNGE_ALGORITHMS_ASSIGNMENT_REPRICE = 0, /**< After a delta was applied. */
  DATAMUNGE_ALGORITHMS_ASSIGNMENT_AUGMENT = 1  /**< After the matching was augmented. */
} datamunge_algorithms_AssignmentEventKind;

/** @brief One boundary; its arrays are row e of the trace's event_* arrays. */
typedef struct datamunge_algorithms_AssignmentEvent {
  datamunge_algorithms_AssignmentEventKind kind; /**< Transition kind. */
  size_t introduced_row;                         /**< Outer row being added. */
  size_t expanded_row;                           /**< Last expanded row. */
  size_t next_column;                            /**< Selected column (free endpoint for Augment). */
  double delta;                                  /**< Reprice delta (0 for Augment). */
} datamunge_algorithms_AssignmentEvent;

/** @brief Work counters. */
typedef struct datamunge_algorithms_AssignmentWork {
  size_t slack_evaluations; /**< cost - u - v evaluations. */
  size_t reprices;          /**< Potential-update rounds. */
  size_t potential_pairs;   /**< Paired u/v writes. */
  size_t path_writes;       /**< Column-matching writes while flipping paths. */
} datamunge_algorithms_AssignmentWork;

/** @brief Assignment, duals and work. Release with datamunge_algorithms_AssignmentRun_free(). */
typedef struct datamunge_algorithms_AssignmentRun {
  size_t* assignment;        /**< Task (column) for each row. */
  double cost;               /**< Row-order sum of the selected costs. */
  double* row_potentials;    /**< Final row duals (n). */
  double* column_potentials; /**< Final column duals (n). */
  size_t n;                  /**< Dimension. */
  datamunge_algorithms_AssignmentWork work; /**< Work counters. */
} datamunge_algorithms_AssignmentRun;

/** @brief Run plus events. Release with datamunge_algorithms_AssignmentTrace_free(). */
typedef struct datamunge_algorithms_AssignmentTrace {
  datamunge_algorithms_AssignmentRun run;        /**< Result. */
  datamunge_algorithms_AssignmentEvent* events;  /**< Events in order. */
  size_t event_count;                            /**< Number of events. */
  double* event_row_potentials;                  /**< event_count * n row potentials. */
  double* event_column_potentials;               /**< event_count * n column potentials. */
  size_t* event_column_to_row;                   /**< event_count * n partial matchings. */
  unsigned char* event_reached_columns;          /**< event_count * n expanded-column flags. */
} datamunge_algorithms_AssignmentTrace;

/** @brief Solves the square assignment problem.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths (each must equal @p n).
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the run (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("hungarian: nonempty cost matrix required", "hungarian:
 *          square cost matrix required", "hungarian: finite costs required");
 *          DATAMUNGE_LENGTH_ERROR ("Hungarian dimensions", "Hungarian complete input cap",
 *          "Hungarian work count"); DATAMUNGE_OVERFLOW ("Hungarian nonfinite producing
 *          arithmetic", "Hungarian no finite frontier"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hungarian_run(const double* const* rows, const size_t* row_sizes,
                                                                    size_t n,
                                                                    datamunge_algorithms_AssignmentOptions options,
                                                                    datamunge_algorithms_AssignmentRun* out);

/** @brief datamunge_algorithms_hungarian_run() recording every reprice and augmentation.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("Hungarian event dimensions", "Hungarian
 *          complete history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hungarian_trace(const double* const* rows,
                                                                      const size_t* row_sizes, size_t n,
                                                                      datamunge_algorithms_AssignmentOptions options,
                                                                      datamunge_algorithms_AssignmentTrace* out);

/** @brief Releases a run (accepts NULL) and zeroes it.
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_AssignmentRun_free(datamunge_algorithms_AssignmentRun* run);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_AssignmentTrace_free(datamunge_algorithms_AssignmentTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HUNGARIAN_H */
