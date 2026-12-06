/// @file profiler.cpp
/// @brief C++ trace adapters and timeline plot composition.

#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/profiler.hpp>

namespace datamunge::nn {

/// @brief Converts native trace data and adapts the C++ clock.
namespace {

/// @brief Translate steady-clock timestamps used by the legacy record method.
std::int64_t ticks(std::chrono::steady_clock::time_point time) noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

/// @brief Keep manually recorded C++ intervals in the same clock domain as timed scopes.
std::int64_t clock_now(void*) noexcept {
  return ticks(std::chrono::steady_clock::now());
}

/// @brief Non-owning C view of a C++ string or string view.
datamunge_text text(std::string_view value) noexcept {
  return {value.data(), value.size()};
}

/// @brief Copy a native byte string into its C++ representation.
std::string string(datamunge_text value) {
  return value.size ? std::string(value.data, value.size) : std::string();
}

/// @brief Converts a native view directly into a C++ aggregate's string member.
struct EventText {
  datamunge_text value; ///< Borrowed event text.

  /// @brief Copy the bytes with their original length.
  operator std::string() const { return string(value); }
};

/// @brief Owns the native snapshot while the adapter consumes its events or rows.
struct Snapshot {
  datamunge_nn_ProfileSnapshot data{}; ///< Native owned event storage.

  /// @brief Copy the current recorder state.
  explicit Snapshot(const datamunge_nn_Profiler* profiler) {
    base::check(datamunge_nn_Profiler_snapshot(profiler, &data));
  }
  /// @brief Release the native event storage.
  ~Snapshot() { datamunge_nn_ProfileSnapshot_free(&data); }
  /// @brief Disallowed. The native snapshot has one owner.
  Snapshot(const Snapshot&) = delete;
  /// @brief Disallowed. The native snapshot has one owner.
  Snapshot& operator=(const Snapshot&) = delete;
};

/// @brief Owns the native timeline layout while creating the C++ plot.
struct Timeline {
  datamunge_nn_ProfileTimeline data{}; ///< Native owned bars, lanes and legend.

  /// @brief Resolve clipped bars and ordering.
  Timeline(const Snapshot& snapshot, double from, double to) {
    base::check(datamunge_nn_profile_timeline(&snapshot.data, from, to, &data));
  }
  /// @brief Release the layout.
  ~Timeline() { datamunge_nn_ProfileTimeline_free(&data); }
  /// @brief Disallowed. The native layout has one owner.
  Timeline(const Timeline&) = delete;
  /// @brief Disallowed. The native layout has one owner.
  Timeline& operator=(const Timeline&) = delete;
};

} // namespace

datamunge_nn_Profiler* Profiler::native() const noexcept {
  return native_.load(std::memory_order_acquire);
}

Profiler::~Profiler() {
  datamunge_nn_Profiler_free(native());
}

void Profiler::start() {
  auto* recorder = native();
  if (!recorder) {
    datamunge_nn_Profiler* created = nullptr;
    base::check(datamunge_nn_Profiler_create(clock_now, nullptr, &created));
    if (native_.compare_exchange_strong(recorder, created))
      recorder = created;
    else
      datamunge_nn_Profiler_free(created);
  }
  datamunge_nn_Profiler_start(recorder);
}

void Profiler::stop() {
  datamunge_nn_Profiler_stop(native());
}

bool Profiler::active() const {
  return datamunge_nn_Profiler_active(native());
}

void Profiler::clear() {
  datamunge_nn_Profiler_clear(native());
}

std::vector<ProfileEvent> Profiler::events() const {
  std::vector<ProfileEvent> events;
  base::check(datamunge_nn_Profiler_visit(
      native(),
      [](void* user, const datamunge_nn_ProfileEvent* source, std::size_t count) {
        return base::guard([&] {
          auto& result = *static_cast<std::vector<ProfileEvent>*>(user);
          result.reserve(count);
          for (std::size_t i = 0; i < count; ++i) {
            const auto& event = source[i];
            result.emplace_back(
                EventText{event.name},
                EventText{event.category},
                event.thread,
                event.depth,
                event.start_us,
                event.duration_us,
                event.allocated_bytes,
                event.live_delta_bytes);
          }
        });
      },
      &events));
  return events;
}

double Profiler::wall_us() const {
  return datamunge_nn_Profiler_wall_us(native());
}

void Profiler::record(
    std::string                           name,
    std::string                           category,
    int                                   depth,
    std::chrono::steady_clock::time_point begin,
    std::chrono::steady_clock::time_point end,
    std::uint64_t                         generation,
    std::int64_t                          allocated_bytes,
    std::int64_t                          live_delta_bytes) {
  base::check(datamunge_nn_Profiler_record(
      native(),
      text(name),
      text(category),
      depth,
      ticks(begin),
      ticks(end),
      generation,
      allocated_bytes,
      live_delta_bytes));
}

std::vector<ProfileRow> Profiler::summary() const {
  const Snapshot           snapshot(native());
  datamunge_nn_ProfileRow* raw   = nullptr;
  std::size_t              count = 0;
  base::check(datamunge_nn_profile_summarize(&snapshot.data, &raw, &count));
  const std::unique_ptr<datamunge_nn_ProfileRow, base::CFree> owned(raw);
  std::vector<ProfileRow>                                     rows;
  rows.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& r = raw[i];
    rows.push_back(
        {string(r.name),
         string(r.category),
         r.calls,
         r.total_us,
         r.self_us,
         r.mean_us,
         r.min_us,
         r.max_us,
         r.allocated_bytes,
         r.self_allocated_bytes});
  }
  return rows;
}

std::string Profiler::to_markdown(std::size_t max_rows) const {
  datamunge_text output{};
  base::check(datamunge_nn_Profiler_markdown(native(), max_rows, &output));
  const std::unique_ptr<char, base::CFree> owned(const_cast<char*>(output.data));
  return string(output);
}

std::string Profiler::to_chrome_trace() const {
  datamunge_text output{};
  base::check(datamunge_nn_Profiler_chrome_trace(native(), &output));
  const std::unique_ptr<char, base::CFree> owned(const_cast<char*>(output.data));
  return string(output);
}

bool profiling() {
  return datamunge_nn_profiling();
}

ProfileScope::ProfileScope(std::string_view name, std::string_view category) {
  scope_.generation = 0;
  const auto status = datamunge_nn_ProfileScope_begin(&scope_, text(name), text(category));
  if (status != DATAMUNGE_OK)
    base::check(status);
}

graphics::RPlot
plot_timeline(const Profiler& profiler, const std::string& title, double from_us, double to_us) {
  const Snapshot                          snapshot(profiler.native());
  const Timeline                          timeline(snapshot, from_us, to_us);
  const auto&                             layout  = timeline.data;
  static const std::vector<graphics::RGB> palette = {
      {37, 99, 235},
      {234, 88, 12},
      {22, 163, 74},
      {220, 38, 38},
      {147, 51, 234},
      {8, 145, 178},
      {202, 138, 4},
      {219, 39, 119},
      {79, 70, 229},
      {101, 163, 13},
      {120, 113, 108},
      {14, 116, 144}};
  const std::size_t legend_rows = std::min(layout.name_count, palette.size());
  const double      lane_px     = 44.0;
  const double      headroom    = static_cast<double>(legend_rows) * 20.0 / lane_px + 0.3;
  auto              plot        = graphics::RPlot::create();
  const double      span        = layout.end_us - from_us;
  for (std::size_t i = 0; i < layout.bar_count; ++i) {
    const auto&  bar   = layout.bars[i];
    const auto&  event = snapshot.data.events[bar.event];
    const double y     = static_cast<double>(layout.lane_count - 1 - bar.lane);
    plot.polygon(
        {bar.x0, bar.x1, bar.x1, bar.x0},
        {y - 0.38, y - 0.38, y + 0.38, y + 0.38},
        palette[bar.rank % palette.size()]);
    if ((bar.x1 - bar.x0) / span * 900.0 > 8.0 * static_cast<double>(event.name.size) + 6.0)
      plot.text(
          0.5 * (bar.x0 + bar.x1),
          y - 0.08,
          string(event.name),
          graphics::RGB{255, 255, 255},
          11.0);
  }
  const bool               threaded = layout.lanes[layout.lane_count - 1].thread > 0;
  std::vector<std::string> labels(layout.lane_count);
  for (std::size_t i = 0; i < layout.lane_count; ++i) {
    const auto& lane = layout.lanes[i];
    labels[layout.lane_count - 1 - i] =
        (threaded ? "thread " + std::to_string(lane.thread) + ", " : std::string()) + "depth " +
        std::to_string(lane.depth);
  }
  std::vector<std::string>   legend_labels;
  std::vector<graphics::RGB> legend_colours;
  for (std::size_t i = 0; i < legend_rows; ++i) {
    legend_labels.push_back(string(layout.names[i]));
    legend_colours.push_back(palette[i]);
  }
  plot.legend(legend_labels, legend_colours);
  plot.y_tick_labels(labels);
  const double lanes = static_cast<double>(layout.lane_count);
  plot.x_limits(from_us, layout.end_us).y_limits(-0.5, lanes - 0.5 + headroom);
  plot.xlab("time since start (us)").ylab("").title(title);
  plot.size(1100, static_cast<std::size_t>(150.0 + lane_px * (lanes + headroom)));
  return plot;
}

} // namespace datamunge::nn
