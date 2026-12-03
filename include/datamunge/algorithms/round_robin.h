/** @file round_robin.h
 *  @brief Round-robin CPU scheduling with work counters, optional FIFO histories and a Gantt plot.
 *
 *  C++: datamunge/algorithms/round_robin.hpp wraps this API (round_robin_run, round_robin_trace,
 *  round_robin, plot_round_robin_schedule).
 *
 *  Reference: A. Silberschatz, P. B. Galvin and G. Gagne, Operating System Concepts, ch. 5.
 */
#ifndef DATAMUNGE_ALGORITHMS_ROUND_ROBIN_H
#define DATAMUNGE_ALGORITHMS_ROUND_ROBIN_H

#include <datamunge/algorithms/cpu_schedule_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work policies; zero disables a cap (layout-identical to C++ RoundRobinOptions). */
typedef struct datamunge_algorithms_RoundRobinOptions {
  size_t max_processes;      /**< Input process count. */
  size_t max_busy_ticks;     /**< Aggregate burst work. */
  size_t max_arrival_checks; /**< Admission tests. */
  size_t max_trace_entries;  /**< Queue ids retained plus one per dispatch. */
} datamunge_algorithms_RoundRobinOptions;

/** @brief One dispatch; its queues are ranges of datamunge_algorithms_RoundRobinRun::queue_ids. */
typedef struct datamunge_algorithms_RoundRobinStep {
  size_t process_index; /**< Input index dispatched. */
  int start;            /**< Dispatch start. */
  int end;              /**< Dispatch end. */
  int remaining_before; /**< Remaining burst before. */
  int remaining_after;  /**< Remaining burst after. */
  size_t before_first;  /**< FIFO before the pop: first entry. */
  size_t before_count;  /**< FIFO before the pop: length. */
  size_t after_first;   /**< FIFO after arrivals and requeue: first entry. */
  size_t after_count;   /**< FIFO after: length. */
} datamunge_algorithms_RoundRobinStep;

/** @brief Schedule, counters and optional histories. Release with
 *         datamunge_algorithms_RoundRobinRun_free(). */
typedef struct datamunge_algorithms_RoundRobinRun {
  datamunge_algorithms_ScheduleResult result; /**< Schedule. */
  size_t busy_ticks;                          /**< Executed unit intervals. */
  size_t arrival_checks;                      /**< Admission predicates. */
  size_t dispatches;                          /**< FIFO pops. */
  size_t preemptions;                         /**< Requeues. */
  size_t idle_jumps;                          /**< Advances to the next arrival. */
  datamunge_algorithms_RoundRobinStep* steps; /**< Dispatch histories (capture only). */
  size_t nsteps;                              /**< Number of histories. */
  size_t* queue_ids;                          /**< Pool of FIFO input indices. */
  size_t nqueue_ids;                          /**< Pool size. */
} datamunge_algorithms_RoundRobinRun;

/** @brief Runs the FIFO schedule.
 *  @param capture Non-zero records every dispatch's queues.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("round robin: quantum", "round robin:
 *          process"); DATAMUNGE_LENGTH_ERROR ("round robin: population policy", "round robin:
 *          aggregate capacity", "round robin: complete busy policy", "round robin: arrival work
 *          policy", "round robin: queue history capacity", "round robin: history policy");
 *          DATAMUNGE_LOGIC_ERROR ("round robin: admission invariant"); DATAMUNGE_OVERFLOW ("round
 *          robin: completion time"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_round_robin_run(
    const datamunge_algorithms_SchedProcess* processes, size_t n, int quantum,
    const datamunge_algorithms_RoundRobinOptions* options, int capture, datamunge_algorithms_RoundRobinRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_RoundRobinRun_free(datamunge_algorithms_RoundRobinRun* run);

/** @brief Draws one row per process (input order) and one bar per busy segment.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("round robin plot: segment policy");
 *          DATAMUNGE_INVALID_ARGUMENT ("round robin plot: duplicate id", "round robin plot:
 *          interval/id"); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_round_robin_schedule(
    datamunge_plot_PlotBuilder* p, const datamunge_algorithms_SchedProcess* processes, size_t n,
    const datamunge_algorithms_GanttSegment* gantt, size_t ngantt, size_t max_segments);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ROUND_ROBIN_H */
