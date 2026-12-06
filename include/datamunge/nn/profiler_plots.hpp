#pragma once
/// @file profiler_plots.hpp
/// @brief Profile summaries as figures: time and tensor memory per operation as sorted bars, and a
///        flame chart of the aggregated call tree.

#include <datamunge/nn/profiler_plots.h>

#include <cstddef>
#include <datamunge/nn/profiler.hpp>
#include <datamunge/plot/plot.hpp>
#include <string>
#include <vector>

namespace datamunge::nn {

/// @brief Draws Profiler::summary() as two horizontal bar charts, each sorted with the largest on
/// top:
///        self time per operation (milliseconds) and tensor bytes allocated by the operation itself
///        (megabytes, ProfileRow::self_allocated_bytes).
///
/// Bars are labelled with their value and share of the total. Operations beyond @p max_rows are
/// folded into "(other)".
/// @param profiler A profiler with at least one event.
/// @param max_rows Operations shown per chart (at least 1).
/// @param title Layout title.
/// @return A 1 × 2 layout; the panel subtitles give the totals.
/// @throws std::invalid_argument If there are no events or max_rows is 0.
/// @par Example
/// @code
/// dm::nn::Profiler prof;
/// prof.start();
/// { dm::nn::ProfileScope s("make"); auto t = dm::nn::zeros({256, 256}); }
/// prof.stop();
/// const auto rows = prof.summary();
/// std::println("{} {}", rows[0].name, rows[0].self_allocated_bytes); // make 262144
/// const auto layout = dm::nn::plot_profile_bars(prof);
/// @endcode
/// @see Profiler::summary(), plot_flame_chart(), plot_timeline()
[[nodiscard]] graphics::RLayout plot_profile_bars(
    const Profiler&    profiler,
    std::size_t        max_rows = 12,
    const std::string& title    = "Where the time and memory go");

/// @brief One frame of the aggregated call tree drawn by plot_flame_chart().
struct FlameFrame {
  std::string path;        ///< Names from the root, joined by ";" (the folded-stack key).
  std::string name;        ///< Last name of the path.
  int         depth{0};    ///< 0 for outermost scopes.
  double      start_us{0}; ///< Left edge: offset within the parent frame plus the parent's start.
  double      total_us{0}; ///< Summed duration of all events with this path.
  std::size_t calls{0};    ///< Number of such events.
};

/// @brief Aggregates one thread's events into flame-graph frames: events with the same stack of
///        names merge, children are laid out left to right inside their parent by decreasing total
///        time, and roots start at 0 in the same order.
/// @param profiler A profiler.
/// @param thread Thread index (ProfileEvent::thread).
/// @return Frames in depth-first order; empty if the thread has no events.
/// @par Example
/// @code
/// dm::nn::Profiler prof;
/// prof.start();
/// { dm::nn::ProfileScope a("step"); { dm::nn::ProfileScope b("forward"); } }
/// prof.stop();
/// const auto f = dm::nn::flame_frames(prof);
/// std::println("{} {}", f.size(), f[1].path); // 2 step;forward
/// @endcode
/// @par References
/// - B. Gregg (2016). The flame graph. Communications of the ACM 59(6), 48-57.
[[nodiscard]] std::vector<FlameFrame> flame_frames(const Profiler& profiler, int thread = 0);

/// @brief Draws flame_frames() as an icicle-style flame chart: one row per depth (roots at the
///        bottom), each frame a box as wide as its total time, coloured by name and labelled when
///        wide enough to hold "name (share%)".
/// @param profiler A profiler with events on @p thread.
/// @param thread Thread index.
/// @param title Plot title.
/// @return The plot, x in milliseconds; the subtitle gives the frame count and total root time.
/// @throws std::invalid_argument If the thread has no events.
/// @par Example
/// @code
/// dm::nn::Profiler prof;
/// prof.start();
/// { dm::nn::ProfileScope a("step"); }
/// prof.stop();
/// std::println("{}", dm::nn::plot_flame_chart(prof).x_label_text()); // time (ms)
/// @endcode
/// @see flame_frames(), plot_timeline()
[[nodiscard]] graphics::RPlot plot_flame_chart(
    const Profiler&    profiler,
    int                thread = 0,
    const std::string& title  = "Flame chart");

} // namespace datamunge::nn
