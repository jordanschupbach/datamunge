/** @file shortest_first.h
 *  @brief Shortest-job-next (non-preemptive) and shortest-remaining-time (preemptive) CPU
 *         scheduling with event jumps, work counters and optional decision records.
 *
 *  At each decision the eligible (arrived, unfinished) process with the least remaining work
 *  runs, ties going to the earlier arrival and then the earlier input row. The non-preemptive
 *  variant runs it to completion; the preemptive one stops at the next arrival. With nothing
 *  eligible the clock jumps to the next arrival (an idle decision). Rows need a nonnegative
 *  arrival, a positive burst and a unique id; the whole horizon must fit int.
 *
 *  C++: datamunge/algorithms/shortest_first.hpp wraps this API.
 *
 *  Reference: A. Silberschatz, P. B. Galvin and G. Gagne (2018), Operating System Concepts,
 *  10th ed., Wiley, Section 5.3.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHORTEST_FIRST_H
#define DATAMUNGE_ALGORITHMS_SHORTEST_FIRST_H

#include <datamunge/algorithms/cpu_schedule_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables each); the C++ defaults are 1e5, 2e7, 1e6. */
typedef struct datamunge_algorithms_ShortestFirstOptions {
  size_t max_processes;   /**< Cap on the input count. */
  size_t max_comparisons; /**< Cap on process eligibility scans. */
  size_t max_records;     /**< Cap on decision records plus copied remaining-work entries. */
} datamunge_algorithms_ShortestFirstOptions;

/** @brief One recorded decision. Its pre-dispatch remaining work per input row is at
 *         remaining_values[k * process_count] for decision k of the owning run. */
typedef struct datamunge_algorithms_ShortestFirstDecision {
  int time;  /**< Decision time. */
  int end;   /**< Next completion or arrival, or next arrival after idle. */
  bool idle; /**< No eligible process (id is 0). */
  size_t id; /**< Selected process id. */
} datamunge_algorithms_ShortestFirstDecision;

/** @brief Library-owned schedule, counters and optional decisions. Release with
 *         datamunge_algorithms_ShortestFirstRun_free(). */
typedef struct datamunge_algorithms_ShortestFirstRun {
  datamunge_algorithms_ScheduleResult schedule;          /**< Timeline and per-row metrics. */
  size_t scans;                                          /**< Examined process rows. */
  size_t dispatches;                                     /**< Non-idle intervals. */
  size_t preemptions;                                    /**< Switches away from unfinished work. */
  datamunge_algorithms_ShortestFirstDecision* decisions; /**< Decisions (NULL unless traced). */
  size_t decision_count;                                 /**< Number of decisions. */
  int* remaining_values;                                 /**< process_count values per decision. */
  size_t process_count;                                  /**< Number of input rows. */
} datamunge_algorithms_ShortestFirstRun;

/** @brief Releases a run's arrays and zeroes it (NULL is accepted).
 *  @param r The run. */
DATAMUNGE_C_API void datamunge_algorithms_ShortestFirstRun_free(datamunge_algorithms_ShortestFirstRun* r);

/** @brief Non-preemptive shortest-job-next schedule.
 *  @param processes Input rows (may be NULL when n is 0).
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("shortest: process rows");
 *          DATAMUNGE_LENGTH_ERROR ("shortest: processes", "shortest: time capacity", "shortest:
 *          horizon", "shortest: scans"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shortest_job_next_run(
    const datamunge_algorithms_SchedProcess* processes, size_t n, datamunge_algorithms_ShortestFirstOptions options,
    datamunge_algorithms_ShortestFirstRun* out);

/** @brief Non-preemptive schedule with every decision recorded.
 *  @param processes Input rows.
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_shortest_job_next_run(), plus DATAMUNGE_LENGTH_ERROR
 *          ("shortest: history", "shortest: history capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shortest_job_next_trace(
    const datamunge_algorithms_SchedProcess* processes, size_t n, datamunge_algorithms_ShortestFirstOptions options,
    datamunge_algorithms_ShortestFirstRun* out);

/** @brief Preemptive shortest-remaining-time schedule.
 *  @param processes Input rows.
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_shortest_job_next_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shortest_remaining_time_run(
    const datamunge_algorithms_SchedProcess* processes, size_t n, datamunge_algorithms_ShortestFirstOptions options,
    datamunge_algorithms_ShortestFirstRun* out);

/** @brief Preemptive schedule with every decision recorded.
 *  @param processes Input rows.
 *  @param n Number of rows.
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_shortest_job_next_trace(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shortest_remaining_time_trace(
    const datamunge_algorithms_SchedProcess* processes, size_t n, datamunge_algorithms_ShortestFirstOptions options,
    datamunge_algorithms_ShortestFirstRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHORTEST_FIRST_H */
