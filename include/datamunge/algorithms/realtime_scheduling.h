/** @file realtime_scheduling.h
 *  @brief Periodic real-time scheduling: exact utilization tests, EDF and rate-monotonic
 *         simulation with work counters and job traces, and timeline plots.
 *
 *  C++: datamunge/algorithms/realtime_scheduling.hpp wraps this API (rt_utilization,
 *  edf_schedulable, rate_monotonic_bound, rate_monotonic_schedulable, rate_monotonic_priorities,
 *  rt_trace_entries, rt_simulate_work, rt_trace, plot_rt_schedule).
 *
 *  Reference: C. L. Liu and J. W. Layland (1973), Scheduling algorithms for multiprogramming in a
 *  hard-real-time environment, JACM 20(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_REALTIME_SCHEDULING_H
#define DATAMUNGE_ALGORITHMS_REALTIME_SCHEDULING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Periodic task (layout-identical to C++ RTTask). */
typedef struct datamunge_algorithms_RTTask {
  size_t id;  /**< Opaque id (not SIZE_MAX). */
  int period; /**< Positive period and relative deadline. */
  int wcet;   /**< Nonnegative work per job. */
} datamunge_algorithms_RTTask;

/** @brief Timeline interval (layout-identical to C++ RTSlice). */
typedef struct datamunge_algorithms_RTSlice {
  size_t id; /**< Task id, or SIZE_MAX for idle. */
  int start; /**< Inclusive start. */
  int end;   /**< Exclusive end. */
} datamunge_algorithms_RTSlice;

/** @brief Selection policy (C++ RTPolicy). */
typedef enum datamunge_algorithms_RTPolicy {
  DATAMUNGE_RT_EARLIEST_DEADLINE = 0, /**< Earliest absolute deadline. */
  DATAMUNGE_RT_RATE_MONOTONIC = 1     /**< Shortest period. */
} datamunge_algorithms_RTPolicy;

/** @brief Work counters (layout-identical to C++ RTWork). */
typedef struct datamunge_algorithms_RTWork {
  size_t ticks;           /**< Simulated units. */
  size_t release_checks;  /**< Release tests. */
  size_t jobs_released;   /**< Releases. */
  size_t jobs_completed;  /**< Completions. */
  size_t busy_ticks;      /**< Busy units. */
  size_t idle_ticks;      /**< Idle units. */
  size_t deadline_misses; /**< Missed jobs. */
  size_t peak_ready;      /**< Largest ready set. */
  size_t preemptions;     /**< Preemptions. */
} datamunge_algorithms_RTWork;

/** @brief One released job (layout-identical to C++ RTJob). */
typedef struct datamunge_algorithms_RTJob {
  size_t task_index; /**< Input task index. */
  int release;       /**< Release time. */
  int64_t deadline;  /**< Absolute deadline. */
  int executed;      /**< Executed units. */
  int completion;    /**< Completion boundary or -1. */
  bool missed;       /**< Unfinished at its deadline. */
} datamunge_algorithms_RTJob;

/** @brief Simulation result. Release with datamunge_algorithms_RTSimulation_free(). */
typedef struct datamunge_algorithms_RTSimulation {
  datamunge_algorithms_RTSlice* timeline; /**< Merged intervals. */
  size_t ntimeline;                       /**< Interval count. */
  int deadline_missed;                    /**< Any miss. */
  datamunge_algorithms_RTWork work;       /**< Counters. */
} datamunge_algorithms_RTSimulation;

/** @brief Simulation with job evidence. Release with datamunge_algorithms_RTTrace_free(). */
typedef struct datamunge_algorithms_RTTrace {
  datamunge_algorithms_RTSimulation simulation; /**< Schedule and counters. */
  datamunge_algorithms_RTJob* jobs;             /**< Released jobs. */
  size_t njobs;                                 /**< Job count. */
  size_t* tick_jobs;                            /**< Selected job per unit (SIZE_MAX idle). */
  size_t nticks;                                /**< Horizon. */
  size_t captured_entries;                      /**< N + H + J. */
} datamunge_algorithms_RTTrace;

/** @brief Checks periods, work and unique non-idle ids.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("real-time tasks need positive periods,
 *          nonnegative work and unique non-idle ids"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rt_validate(const datamunge_algorithms_RTTask* tasks, size_t n);

/** @brief Sum of wcet / period. @return As datamunge_algorithms_rt_validate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rt_utilization(const datamunge_algorithms_RTTask* tasks, size_t n,
                                                                     double* out);

/** @brief Exact rational test of utilization <= 1 (prefix by prefix).
 *  @return As datamunge_algorithms_rt_validate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_edf_schedulable(const datamunge_algorithms_RTTask* tasks,
                                                                      size_t n, int* out);

/** @brief Liu-Layland bound n (2^(1/n) - 1), 1 for n = 0. */
DATAMUNGE_C_API double datamunge_algorithms_rate_monotonic_bound(size_t n);

/** @brief Utilization <= the Liu-Layland bound. @return As datamunge_algorithms_rt_validate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rate_monotonic_schedulable(
    const datamunge_algorithms_RTTask* tasks, size_t n, int* out);

/** @brief Task ids by stable ascending period.  @param out Receives n ids.
 *  @return As datamunge_algorithms_rt_validate(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rate_monotonic_priorities(
    const datamunge_algorithms_RTTask* tasks, size_t n, size_t* out);

/** @brief Trace size N + H + J.
 *  @return Validation errors; DATAMUNGE_INVALID_ARGUMENT ("negative real-time horizon");
 *          DATAMUNGE_LENGTH_ERROR ("real-time release-check count overflow", "real-time count
 *          overflow", "real-time history geometry exceeds container limits"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rt_trace_entries(const datamunge_algorithms_RTTask* tasks,
                                                                       size_t n, int horizon, size_t* out);

/** @brief Simulates [0, horizon) under @p policy (a datamunge_algorithms_RTPolicy value).
 *  @return As datamunge_algorithms_rt_trace_entries(), DATAMUNGE_INVALID_ARGUMENT ("invalid
 *          real-time scheduling policy") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rt_simulate_work(const datamunge_algorithms_RTTask* tasks,
                                                                       size_t n, int horizon, int policy,
                                                                       datamunge_algorithms_RTSimulation* out);

/** @brief Simulates with job evidence.
 *  @param max_entries Cap on N + H + J (zero disables; "real-time capture limit exceeded").
 *  @return As datamunge_algorithms_rt_simulate_work(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rt_trace(const datamunge_algorithms_RTTask* tasks, size_t n,
                                                               int horizon, int policy, size_t max_entries, datamunge_algorithms_RTTrace* out);

/** @brief Releases a simulation and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_RTSimulation_free(datamunge_algorithms_RTSimulation* s);

/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_RTTrace_free(datamunge_algorithms_RTTrace* t);

/** @brief Draws one row per task and one bar per busy interval.
 *  @return Validation errors; DATAMUNGE_INVALID_ARGUMENT ("invalid real-time timeline interval or
 *          task id"); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_rt_schedule(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_algorithms_RTTask* tasks,
                                                                       size_t n,
                                                                       const datamunge_algorithms_RTSlice* timeline,
                                                                       size_t ntimeline);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_REALTIME_SCHEDULING_H */
