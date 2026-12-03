/** @file cpu_schedule_types.h
 *  @brief Shared single-CPU scheduling records (processes, metrics, Gantt segments, results).
 *
 *  C++: datamunge/algorithms/cpu_schedule_types.hpp declares the C++ records (SchedProcess,
 *  SchedMetrics, GanttSegment, ScheduleResult); the scalar records have the same layout.
 */
#ifndef DATAMUNGE_ALGORITHMS_CPU_SCHEDULE_TYPES_H
#define DATAMUNGE_ALGORITHMS_CPU_SCHEDULE_TYPES_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One integral arrival/burst request with an opaque external id. */
typedef struct datamunge_algorithms_SchedProcess {
  size_t id;   /**< Opaque caller identity. */
  int arrival; /**< Time at which the process becomes ready. */
  int burst;   /**< Required busy time. */
} datamunge_algorithms_SchedProcess;

/** @brief Per-process completion and derived timing quantities. */
typedef struct datamunge_algorithms_SchedMetrics {
  size_t id;      /**< Original process id. */
  int completion; /**< Completion time. */
  int turnaround; /**< Completion minus arrival. */
  int waiting;    /**< Turnaround minus burst. */
} datamunge_algorithms_SchedMetrics;

/** @brief One half-open contiguous busy interval. */
typedef struct datamunge_algorithms_GanttSegment {
  size_t id; /**< Executing process id. */
  int start; /**< Inclusive start time. */
  int end;   /**< Exclusive end time. */
} datamunge_algorithms_GanttSegment;

/** @brief Per-input outcomes, merged busy intervals and average timing.
 *  Library-allocated arrays; release with datamunge_algorithms_ScheduleResult_free(). */
typedef struct datamunge_algorithms_ScheduleResult {
  datamunge_algorithms_SchedMetrics* metrics; /**< One outcome per input, in input order. */
  size_t metric_count;                        /**< Number of metrics. */
  datamunge_algorithms_GanttSegment* gantt;   /**< Chronological busy intervals. */
  size_t gantt_count;                         /**< Number of segments. */
  double avg_waiting;                         /**< Mean waiting time (zero when empty). */
  double avg_turnaround;                      /**< Mean turnaround (zero when empty). */
} datamunge_algorithms_ScheduleResult;

/** @brief Releases a result's arrays and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_ScheduleResult_free(datamunge_algorithms_ScheduleResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CPU_SCHEDULE_TYPES_H */
