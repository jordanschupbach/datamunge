/// @file profiler_plots.cpp
/// @brief C++ plotting adapters for native profiler bars and flame frames.

#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/profiler_plots.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <format>
#include <span>
#include <stdexcept>

namespace datamunge::nn {

namespace detail {
/// @brief Access the native recorder while its C++ owner stays alive.
struct ProfilerPlotAccess {
  /// @brief Borrow the native recorder, which may be null before the first session.
  static datamunge_nn_Profiler* native(const Profiler& profiler) { return profiler.native(); }
};
} // namespace detail

/// @brief Internal owners of the plotting data and rendering helpers.
namespace {

/// @brief Convert a native label, retaining embedded NULs.
std::string string(datamunge_text text) {
  return text.size ? std::string(text.data, text.size) : std::string();
}

/// @brief Owns the trace and layout while C++ adapts them into plot series.
struct ProfileData {
  datamunge_nn_ProfileSnapshot snapshot{}; ///< Source events.
  datamunge_nn_ProfileBars     bars{};     ///< Ranked bar panels.
  datamunge_nn_FlameFrames     frames{};   ///< Ranked flame frames.

  /// @brief Take an owning snapshot from a C++ profiler.
  explicit ProfileData(const Profiler& profiler) {
    base::check(
        datamunge_nn_Profiler_snapshot(detail::ProfilerPlotAccess::native(profiler), &snapshot));
  }

  /// @brief Release derived layouts and then their source event strings.
  ~ProfileData() {
    datamunge_nn_FlameFrames_free(&frames);
    datamunge_nn_ProfileBars_free(&bars);
    datamunge_nn_ProfileSnapshot_free(&snapshot);
  }
  /// @brief Disallowed because this object owns native data.
  ProfileData(const ProfileData&) = delete;
  /// @brief Disallowed because this object owns native data.
  ProfileData& operator=(const ProfileData&) = delete;

  /// @brief Arrange the native trace as ranked time and allocation rows.
  void prepare_bars(std::size_t max_rows) {
    datamunge_nn_ProfileRow* rows  = nullptr;
    std::size_t              count = 0;
    base::check(datamunge_nn_profile_summarize(&snapshot, &rows, &count));
    const std::unique_ptr<datamunge_nn_ProfileRow, base::CFree> owned(rows);
    base::check(datamunge_nn_profile_bars(rows, count, max_rows, &bars));
  }

  /// @brief Arrange the native trace as flame frames on the selected thread.
  void prepare_frames(int thread) {
    base::check(datamunge_nn_flame_frames(&snapshot, thread, &frames));
  }
};

/// @brief Palette used to colour flame frames by their names.
constexpr graphics::RGBA palette[]{
    {37, 99, 235},
    {234, 88, 12},
    {22, 163, 74},
    {147, 51, 234},
    {219, 39, 119},
    {13, 148, 136},
    {202, 138, 4},
    {79, 70, 229},
    {220, 38, 38},
    {8, 145, 178},
    {101, 163, 13},
    {192, 38, 211}};

/// @brief Keep the existing C++ name-to-colour mapping for rendered charts.
graphics::RGBA colour(const std::string& name) {
  return palette[std::hash<std::string>{}(name) % std::size(palette)];
}

/// @brief Render one already ordered panel with its computed shares and scale.
graphics::RPlot bar_chart(
    std::span<const datamunge_nn_ProfileBarValue> bars,
    double                                        total,
    double                                        top,
    const std::string&                            title,
    const std::string&                            unit,
    graphics::RGBA                                color) {
  auto                p = graphics::RPlot::create();
  std::vector<double> left(bars.size()), bottom(bars.size()), right(bars.size()),
      upper(bars.size()), ticks(bars.size());
  std::vector<std::string> names;
  names.reserve(bars.size());
  const auto   n     = static_cast<double>(bars.size());
  const double scale = std::max(top, 1e-12);
  for (std::size_t i = 0; i < bars.size(); ++i) {
    const double y   = n - 1 - static_cast<double>(i);
    const auto&  bar = bars[i];
    right[i]         = bar.value;
    bottom[i]        = y - 0.38;
    upper[i]         = y + 0.38;
    ticks[i]         = y;
    names.push_back(string(bar.name));
    p.text(
        bar.value + 0.02 * scale,
        y,
        std::format(
            "{} ({}%)", graphics::format_value(bar.value, 3), graphics::format_value(bar.share, 1)),
        graphics::RGBA{30, 41, 59},
        11,
        0.0);
  }
  p.rectangles(left, bottom, right, upper, "", graphics::RGBA{color.r, color.g, color.b, 0.8});
  p.y_ticks(ticks, names)
      .y_limits(-0.7, n - 0.3)
      .x_limits(0, 1.45 * scale)
      .x_label(unit)
      .y_label("operation")
      .title(title);
  p.subtitle(
      std::format("total {} {}", graphics::format_value(total, 3), unit.substr(0, unit.find(' '))));
  return p;
}
} // namespace

graphics::RLayout
plot_profile_bars(const Profiler& profiler, std::size_t max_rows, const std::string& title) {
  if (!max_rows)
    throw std::invalid_argument("plot_profile_bars: max_rows must be at least 1");
  ProfileData data(profiler);
  data.prepare_bars(max_rows);
  const auto& bars   = data.bars;
  auto        layout = graphics::RLayout::create(1, 2);
  layout
      .add(bar_chart(
          {bars.time, bars.size},
          bars.total_ms,
          bars.max_ms,
          "Self time",
          "ms (self time)",
          {37, 99, 235}))
      .add(bar_chart(
          {bars.memory, bars.size},
          bars.total_mb,
          bars.max_mb,
          "Tensor memory allocated",
          "MB (allocated by the op itself)",
          {234, 88, 12}))
      .title(title)
      .size(1100, 170 + 30 * bars.size)
      .fit_panels();
  return layout;
}

std::vector<FlameFrame> flame_frames(const Profiler& profiler, int thread) {
  ProfileData data(profiler);
  data.prepare_frames(thread);
  std::vector<FlameFrame> result;
  result.reserve(data.frames.size);
  for (std::size_t i = 0; i < data.frames.size; ++i) {
    const auto& frame = data.frames.frames[i];
    result.push_back(
        {string(frame.path),
         string(frame.name),
         frame.depth,
         frame.start_us,
         frame.total_us,
         frame.calls});
  }
  return result;
}

graphics::RPlot plot_flame_chart(const Profiler& profiler, int thread, const std::string& title) {
  ProfileData data(profiler);
  data.prepare_frames(thread);
  const auto& frame_data = data.frames;
  if (!frame_data.size)
    throw std::invalid_argument("plot_flame_chart: no events on this thread");
  const double root     = frame_data.root_us;
  const int    depth    = frame_data.max_depth;
  const double width_ms = root / 1e3;
  auto         p        = graphics::RPlot::create();
  // About 7 px per character at size 11 on a ~1000 px wide plot area.
  const double ms_per_char = width_ms * 6.5 / 1000.0;
  for (std::size_t i = 0; i < frame_data.size; ++i) {
    const auto&  f  = frame_data.frames[i];
    const double x0 = f.start_us / 1e3, x1 = (f.start_us + f.total_us) / 1e3, y = f.depth;
    const auto   name = string(f.name);
    const auto   c    = colour(name);
    p.rectangles({x0}, {y + 0.04}, {x1}, {y + 0.96}, "", graphics::RGBA{c.r, c.g, c.b, 0.75});
    const auto label = std::format(
        "{} ({}%)", name, graphics::format_value(root > 0 ? 100 * f.total_us / root : 0, 1));
    if ((x1 - x0) > ms_per_char * static_cast<double>(label.size()))
      p.text((x0 + x1) / 2, y + 0.5, label, graphics::RGBA{255, 255, 255}, 11);
    else if ((x1 - x0) > ms_per_char * static_cast<double>(name.size()))
      p.text((x0 + x1) / 2, y + 0.5, name, graphics::RGBA{255, 255, 255}, 11);
  }
  std::vector<double>      ticks;
  std::vector<std::string> labels;
  for (int d = 0; d <= depth; ++d) {
    ticks.push_back(d + 0.5);
    labels.push_back(std::format("depth {}", d));
  }
  p.y_ticks(ticks, labels)
      .y_limits(0, depth + 1)
      .x_limits(0, width_ms)
      .x_label("time (ms)")
      .y_label("stack depth")
      .title(title);
  p.subtitle(
      std::format(
          "{} frames on thread {}; {:.1f} ms in outermost scopes",
          frame_data.size,
          thread,
          width_ms));
  return p;
}

} // namespace datamunge::nn
