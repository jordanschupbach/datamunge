/** @file profiler.h
 *  @brief Concurrent neural-network trace recording and summaries. C++: profiler.hpp. */
#ifndef DATAMUNGE_NN_PROFILER_H
#define DATAMUNGE_NN_PROFILER_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One reusable trace recorder. Only one recorder can be active process-wide. */
typedef struct datamunge_nn_Profiler datamunge_nn_Profiler;

/** @brief Optional monotonic clock in nanoseconds, called synchronously under the recorder lock.
 *  @param user Caller-owned state valid for the recorder lifetime. The callback must avoid reentry.
 *  @return Time in nanoseconds in the same clock domain as explicit recorded intervals. */
typedef int64_t (*datamunge_nn_ProfileClock)(void* user);

/** @brief A finished interval with text borrowed from its snapshot. */
typedef struct datamunge_nn_ProfileEvent {
  datamunge_text name;             /**< Region or operation name. */
  datamunge_text category;         /**< Region category. */
  int            thread;           /**< Thread index in order of first appearance. */
  int            depth;            /**< Scope nesting depth on the recording thread. */
  double         start_us;         /**< Microseconds since the session started. */
  double         duration_us;      /**< Duration in microseconds. */
  int64_t        allocated_bytes;  /**< Process-wide tensor bytes allocated during the interval. */
  int64_t        live_delta_bytes; /**< Change in live tensor bytes. */
} datamunge_nn_ProfileEvent;

/** @brief An owning copy of a trace and its wall time from one point in time. */
typedef struct datamunge_nn_ProfileSnapshot {
  const datamunge_nn_ProfileEvent* events;  /**< Owned events, in completion order. */
  size_t                           size;    /**< Number of events. */
  double                           wall_us; /**< Elapsed wall time in microseconds. */
} datamunge_nn_ProfileSnapshot;

/** @brief Timings and allocations for one name and category. */
typedef struct datamunge_nn_ProfileRow {
  datamunge_text name;                 /**< Name borrowed from the snapshot passed to summarize. */
  datamunge_text category;             /**< Category borrowed from the snapshot. */
  size_t         calls;                /**< Number of completed intervals. */
  double         total_us;             /**< Sum of durations in microseconds. */
  double         self_us;              /**< Total duration excluding direct children. */
  double         mean_us;              /**< Total duration divided by calls. */
  double         min_us;               /**< Shortest interval. */
  double         max_us;               /**< Longest interval. */
  int64_t        allocated_bytes;      /**< Sum of inclusive allocated bytes. */
  int64_t        self_allocated_bytes; /**< Allocated bytes excluding direct children. */
} datamunge_nn_ProfileRow;

/** @brief State for one scope. Start and finish it on the same thread.
 *  Zero-initialize the struct before first use. Its fields are managed by the scope functions. */
typedef struct datamunge_nn_ProfileScope {
  uint64_t       generation; /**< Session ticket, zero when inactive. */
  int64_t        begin_ns;   /**< Start time from the active recorder's clock. */
  datamunge_text name;       /**< Scope-owned copy of the name. */
  datamunge_text category;   /**< Scope-owned copy of the category. */
  int            depth;      /**< Nesting depth of this scope. */
  int64_t        allocated0; /**< Initial cumulative allocated bytes. */
  int64_t        live0;      /**< Initial live bytes. */
} datamunge_nn_ProfileScope;

/** @brief Create a stopped recorder.
 *  @param clock Optional clock callback, NULL to use the platform monotonic clock.
 *  @param user State passed to @p clock.
 *  @param out Receives ownership of the recorder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or mutex error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Profiler_create(
    datamunge_nn_ProfileClock clock,
    void*                     user,
    datamunge_nn_Profiler**   out);
/** @brief Stop and release a recorder; subsequent finishes of its scopes discard their events.
 *  @param profiler Owned recorder or NULL. Synchronize direct users before freeing it. */
DATAMUNGE_C_API void datamunge_nn_Profiler_free(datamunge_nn_Profiler* profiler);
/** @brief Reset a recorder and start a fresh session, displacing the active recorder.
 *  @param profiler Recorder.
 *  @return New session ticket for explicit interval recording, or zero for NULL. */
DATAMUNGE_C_API uint64_t datamunge_nn_Profiler_start(datamunge_nn_Profiler* profiler);
/** @brief Stop recording while retaining events, if this recorder is active. */
DATAMUNGE_C_API void datamunge_nn_Profiler_stop(datamunge_nn_Profiler* profiler);
/** @brief True if this recorder is active; a null recorder returns false. */
DATAMUNGE_C_API int datamunge_nn_Profiler_active(const datamunge_nn_Profiler* profiler);
/** @brief True when any recorder is active. */
DATAMUNGE_C_API int datamunge_nn_profiling(void);
/** @brief Remove recorded events while preserving the clock and thread IDs. */
DATAMUNGE_C_API void datamunge_nn_Profiler_clear(datamunge_nn_Profiler* profiler);
/** @brief Return elapsed wall time in microseconds, or zero for a null recorder. */
DATAMUNGE_C_API double datamunge_nn_Profiler_wall_us(const datamunge_nn_Profiler* profiler);
/** @brief Consume borrowed events synchronously while the registry is locked.
 *  The callback may copy the events and return a status. It must avoid recorder reentry.
 *  @param user State supplied to the visitor.
 *  @param events Borrowed array, valid only during the call.
 *  @param count Number of events. */
typedef datamunge_status (*datamunge_nn_ProfileVisitor)(
    void*                            user,
    const datamunge_nn_ProfileEvent* events,
    size_t                           count);

/** @brief Read the current event array without allocating a snapshot.
 *  @param profiler Recorder, or NULL for an empty trace.
 *  @param visitor Callback invoked once.
 *  @param user State passed to the visitor.
 *  @return Visitor's status or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Profiler_visit(
    const datamunge_nn_Profiler* profiler,
    datamunge_nn_ProfileVisitor  visitor,
    void*                        user);

/** @brief Copy the events and elapsed wall time under the recorder lock.
 *  @param profiler Recorder, or NULL for an empty trace.
 *  @param out Receives the owned snapshot.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Profiler_snapshot(
    const datamunge_nn_Profiler*  profiler,
    datamunge_nn_ProfileSnapshot* out);
/** @brief Release the event array and its strings, and reset the snapshot. */
DATAMUNGE_C_API void datamunge_nn_ProfileSnapshot_free(datamunge_nn_ProfileSnapshot* snapshot);
/** @brief Aggregate a snapshot by category and name, sorted by decreasing total time.
 *  @param snapshot Borrowed snapshot, kept alive while using the row text.
 *  @param rows Receives the allocated row array (free with datamunge_free).
 *  @param count Receives the number of rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_profile_summarize(
    const datamunge_nn_ProfileSnapshot* snapshot,
    datamunge_nn_ProfileRow**           rows,
    size_t*                             count);
/** @brief Format a Markdown summary. Rows past max_rows are combined, and zero shows all.
 *  @param profiler Recorder, or NULL for an empty trace.
 *  @param max_rows Maximum number of individual rows.
 *  @param out Receives a string released with datamunge_free.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Profiler_markdown(
    const datamunge_nn_Profiler* profiler,
    size_t                       max_rows,
    datamunge_text*              out);
/** @brief Format completed events as Chrome trace JSON.
 *  @param profiler Recorder, or NULL for an empty trace.
 *  @param out Receives a string released with datamunge_free.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_Profiler_chrome_trace(const datamunge_nn_Profiler* profiler, datamunge_text* out);

/** @brief One timeline bar, clipped to the requested window. */
typedef struct datamunge_nn_ProfileBar {
  size_t event; /**< Index of the event in the borrowed snapshot. */
  size_t lane;  /**< Index of the lane in increasing (thread, depth) order. */
  size_t rank;  /**< Name's position in the ranked legend. */
  double x0;    /**< Visible start, in microseconds since session start. */
  double x1;    /**< Visible end, in microseconds since session start. */
} datamunge_nn_ProfileBar;

/** @brief Thread and depth identifying one timeline lane. */
typedef struct datamunge_nn_ProfileLane {
  int thread; /**< Thread index from the session. */
  int depth;  /**< Scope depth on that thread. */
} datamunge_nn_ProfileLane;

/** @brief Owned layout arrays, with legend names borrowed from the snapshot. */
typedef struct datamunge_nn_ProfileTimeline {
  datamunge_nn_ProfileBar*  bars;       /**< Visible intervals in original event order. */
  size_t                    bar_count;  /**< Number of visible bars. */
  datamunge_nn_ProfileLane* lanes;      /**< Lanes in increasing (thread, depth) order. */
  size_t                    lane_count; /**< Number of distinct visible lanes. */
  datamunge_text* names;      /**< Names ranked by decreasing visible duration, then lexically. */
  size_t          name_count; /**< Number of distinct visible names. */
  double          end_us;     /**< Resolved upper bound of the window. */
} datamunge_nn_ProfileTimeline;

/** @brief Compute clipped timeline bars, lane order and legend order.
 *  @param snapshot Borrowed snapshot, kept alive while using the legend text.
 *  @param from_us Start of the window, in microseconds.
 *  @param to_us End of the window; a nonfinite value selects the snapshot wall time.
 *  @param out Receives the owned layout.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty window or no visible events, or an
 * allocation error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_profile_timeline(
    const datamunge_nn_ProfileSnapshot* snapshot,
    double                              from_us,
    double                              to_us,
    datamunge_nn_ProfileTimeline*       out);
/** @brief Release layout arrays and reset the structure. */
DATAMUNGE_C_API void datamunge_nn_ProfileTimeline_free(datamunge_nn_ProfileTimeline* layout);

/** @brief Record an explicit interval on the calling thread if the recorder and generation match.
 *  Names are copied; times are nanoseconds in the recorder's clock domain.
 *  @return DATAMUNGE_OK when recorded or inactive, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_Profiler_record(
    datamunge_nn_Profiler* profiler,
    datamunge_text         name,
    datamunge_text         category,
    int                    depth,
    int64_t                begin_ns,
    int64_t                end_ns,
    uint64_t               generation,
    int64_t                allocated_bytes,
    int64_t                live_delta_bytes);
/** @brief Capture time, memory counters and nesting depth when a recorder is active.
 *  @param scope Zero-initialized or previously finished scope.
 *  @param name Event name, copied if recording.
 *  @param category Category, copied if recording.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_ProfileScope_begin(
    datamunge_nn_ProfileScope* scope,
    datamunge_text             name,
    datamunge_text             category);
/** @brief Finish a scope and release its text. Stale and inactive scopes are ignored.
 *  @param scope Scope on the thread that began it.
 *  @return DATAMUNGE_OK, or an allocation or size error while appending the event. */
DATAMUNGE_C_API datamunge_status datamunge_nn_ProfileScope_end(datamunge_nn_ProfileScope* scope);

DATAMUNGE_C_END
#endif
