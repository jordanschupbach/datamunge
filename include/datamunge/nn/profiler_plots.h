/** @file profiler_plots.h
 *  @brief Data for sorted profile bars and aggregated flame charts. C++: profiler_plots.hpp. */
#ifndef DATAMUNGE_NN_PROFILER_PLOTS_H
#define DATAMUNGE_NN_PROFILER_PLOTS_H

#include <datamunge/nn/profiler.h>

DATAMUNGE_C_BEGIN

/** @brief One bar in a profile summary panel. */
typedef struct datamunge_nn_ProfileBarValue {
  datamunge_text name;  /**< Borrowed operation name or the static "(other)" label. */
  double         value; /**< Milliseconds in the time panel or megabytes in the memory panel. */
  double         share; /**< Percentage of the panel total, or zero if the total is nonpositive. */
} datamunge_nn_ProfileBarValue;

/** @brief Sorted bar panels with equal lengths. */
typedef struct datamunge_nn_ProfileBars {
  const datamunge_nn_ProfileBarValue* time;     /**< Owned time panel storage. */
  const datamunge_nn_ProfileBarValue* memory;   /**< Borrowed slice of the same allocation. */
  size_t                              size;     /**< Number of bars in each panel. */
  double                              total_ms; /**< Sum of self time in milliseconds. */
  double                              total_mb; /**< Sum of self allocation in megabytes. */
  double max_ms; /**< Widest time bar, including the folded remainder. */
  double max_mb; /**< Widest memory bar, including the folded remainder. */
} datamunge_nn_ProfileBars;

/** @brief Prepare independently ranked self-time and allocation bar panels.
 *
 *  Equal values keep the input summary order. If more rows are present than
 *  @p max_rows, the remainder is summed in one trailing "(other)" bar.
 *  Negative allocation counters are treated as zero.
 *  @param rows Borrowed summary rows, kept alive while using the resulting labels.
 *  @param count Number of summary rows.
 *  @param max_rows Positive maximum number of individual operations shown per panel.
 *  @param out Receives the owned panels.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for empty input or zero max_rows,
 *          or an allocation or length error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ProfileRow row = {.name = {"step", 4}, .self_us = 1250};
 *  datamunge_nn_ProfileBars bars = {0};
 *  if (datamunge_nn_profile_bars(&row, 1, 10, &bars) == DATAMUNGE_OK) {
 *    // bars.time[0].value == 1.25
 *    datamunge_nn_ProfileBars_free(&bars);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_profile_bars(
    const datamunge_nn_ProfileRow* rows,
    size_t                         count,
    size_t                         max_rows,
    datamunge_nn_ProfileBars*      out);

/** @brief Release both panels and reset the structure.
 *  @param bars Owned panels or NULL. */
DATAMUNGE_C_API void datamunge_nn_ProfileBars_free(datamunge_nn_ProfileBars* bars);

/** @brief One frame in the aggregated stack tree. */
typedef struct datamunge_nn_FlameFrame {
  datamunge_text path;     /**< Owned folded stack path with semicolons between names. */
  datamunge_text name;     /**< Borrowed final stack name from the input trace. */
  int            depth;    /**< Frames at the root of the trace have depth zero. */
  double         start_us; /**< Horizontal offset from the first root, in microseconds. */
  double         total_us; /**< Inclusive time aggregated across calls, in microseconds. */
  size_t         calls;    /**< Count of calls with this stack path. */
} datamunge_nn_FlameFrame;

/** @brief Depth-first flame frames, with sibling order computed from inclusive time. */
typedef struct datamunge_nn_FlameFrames {
  const datamunge_nn_FlameFrame* frames;  /**< Owned array including its folded path storage. */
  size_t                         size;    /**< Number of aggregated stack frames. */
  double                         root_us; /**< Sum of inclusive time across outermost frames. */
  int max_depth; /**< Deepest frame's depth, or zero for an empty layout. */
} datamunge_nn_FlameFrames;

/** @brief Aggregate the given thread's events into a depth-first flame layout.
 *
 *  Events with identical stack names merge even when their categories differ.
 *  Siblings rank by descending inclusive time and then by name. Equal start
 *  times and equal depths use trace completion order.
 *  @param snapshot Borrowed snapshot, kept alive while using the frame names.
 *  @param thread Thread index. A thread without events produces an empty layout.
 *  @param out Receives the owned frames and paths.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or length error.
 *  @par Example
 *  @code{.c}
 *  const datamunge_nn_ProfileEvent event = {.name = {"step", 4}, .duration_us = 1250};
 *  const datamunge_nn_ProfileSnapshot snapshot = {&event, 1, 1250};
 *  datamunge_nn_FlameFrames frames = {0};
 *  if (datamunge_nn_flame_frames(&snapshot, 0, &frames) == DATAMUNGE_OK) {
 *    // frames.frames[0].total_us == 1250
 *    datamunge_nn_FlameFrames_free(&frames);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_flame_frames(
    const datamunge_nn_ProfileSnapshot* snapshot,
    int                                 thread,
    datamunge_nn_FlameFrames*           out);

/** @brief Release the frame array and folded paths, then reset the structure.
 *  @param frames Owned frames or NULL. */
DATAMUNGE_C_API void datamunge_nn_FlameFrames_free(datamunge_nn_FlameFrames* frames);

DATAMUNGE_C_END
#endif
