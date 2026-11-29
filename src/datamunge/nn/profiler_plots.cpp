/// @file profiler_plots.cpp
/// @brief Sorted time and memory bars, and a flame chart, from a Profiler.

#include <datamunge/nn/profiler_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>

namespace datamunge::nn {

namespace {
const std::vector<graphics::RGBA> kPalette{{37, 99, 235},  {234, 88, 12},  {22, 163, 74},  {147, 51, 234}, {219, 39, 119}, {13, 148, 136},
                                            {202, 138, 4}, {79, 70, 229},  {220, 38, 38},  {8, 145, 178},  {101, 163, 13}, {192, 38, 211}};
graphics::RGBA color_of(const std::string& name) {
  return kPalette[std::hash<std::string>{}(name) % kPalette.size()];
}

struct Bar {
  std::string name;
  double value;
};

graphics::RPlot bar_chart(std::vector<Bar> bars, std::size_t max_rows, const std::string& title, const std::string& unit, graphics::RGBA color) {
  std::stable_sort(bars.begin(), bars.end(), [](const Bar& a, const Bar& b) { return a.value > b.value; });
  double total = 0;
  for (const auto& b : bars) total += b.value;
  if (bars.size() > max_rows) {
    double rest = 0;
    for (std::size_t i = max_rows; i < bars.size(); ++i) rest += bars[i].value;
    bars.resize(max_rows);
    bars.push_back({"(other)", rest});
  }
  const double top = std::max(bars.front().value, bars.back().value);
  auto p = graphics::RPlot::create();
  std::vector<double> l, b, r, t, ticks;
  std::vector<std::string> names;
  const auto n = static_cast<double>(bars.size());
  for (std::size_t i = 0; i < bars.size(); ++i) {
    const double y = n - 1 - static_cast<double>(i);  // largest on top
    l.push_back(0), r.push_back(bars[i].value), b.push_back(y - 0.38), t.push_back(y + 0.38);
    ticks.push_back(y), names.push_back(bars[i].name);
    p.text(bars[i].value + 0.02 * std::max(top, 1e-12), y,
           std::format("{} ({}%)", graphics::format_value(bars[i].value, 3), graphics::format_value(total > 0 ? 100 * bars[i].value / total : 0, 1)),
           graphics::RGBA{30, 41, 59}, 11, 0.0);
  }
  p.rectangles(l, b, r, t, "", graphics::RGBA{color.r, color.g, color.b, 0.8});
  p.y_ticks(ticks, names).y_limits(-0.7, n - 0.3).x_limits(0, 1.45 * std::max(top, 1e-12)).x_label(unit).y_label("operation").title(title);
  p.subtitle(std::format("total {} {}", graphics::format_value(total, 3), unit.substr(0, unit.find(' '))));
  return p;
}
}  // namespace

graphics::RLayout plot_profile_bars(const Profiler& profiler, std::size_t max_rows, const std::string& title) {
  if (max_rows == 0) throw std::invalid_argument("plot_profile_bars: max_rows must be at least 1");
  const auto rows = profiler.summary();
  if (rows.empty()) throw std::invalid_argument("plot_profile_bars: the profiler has no events");
  std::vector<Bar> time, memory;
  for (const auto& r : rows) {
    time.push_back({r.name, r.self_us / 1e3});
    memory.push_back({r.name, std::max<double>(0, static_cast<double>(r.self_allocated_bytes)) / 1e6});
  }
  auto layout = graphics::RLayout::create(1, 2);
  layout.add(bar_chart(time, max_rows, "Self time", "ms (self time)", {37, 99, 235}))
      .add(bar_chart(memory, max_rows, "Tensor memory allocated", "MB (allocated by the op itself)", {234, 88, 12}))
      .title(title)
      .size(1100, 170 + 30 * static_cast<int>(std::min(max_rows + 1, rows.size())))
      .fit_panels();
  return layout;
}

std::vector<FlameFrame> flame_frames(const Profiler& profiler, int thread) {
  auto ev = profiler.events();
  std::erase_if(ev, [&](const ProfileEvent& e) { return e.thread != thread; });
  std::sort(ev.begin(), ev.end(), [](const ProfileEvent& a, const ProfileEvent& b) {
    return a.start_us != b.start_us ? a.start_us < b.start_us : a.depth < b.depth;
  });
  // Aggregate by stack path (a tree of names).
  struct Node {
    std::string name;
    double total{0};
    std::size_t calls{0};
    std::map<std::string, std::size_t> children;
  };
  std::vector<Node> tree(1);  // tree[0]: virtual root
  std::vector<std::pair<int, std::size_t>> stack;  // (depth, node)
  for (const auto& e : ev) {
    while (!stack.empty() && stack.back().first >= e.depth) stack.pop_back();
    const std::size_t parent = stack.empty() ? 0 : stack.back().second;
    auto it = tree[parent].children.find(e.name);
    std::size_t id;
    if (it == tree[parent].children.end()) {
      id = tree.size();
      tree[parent].children.emplace(e.name, id);
      tree.push_back({e.name});
    } else {
      id = it->second;
    }
    tree[id].total += e.duration_us, ++tree[id].calls;
    stack.emplace_back(e.depth, id);
  }
  std::vector<FlameFrame> out;
  const auto visit = [&](auto&& self, std::size_t node, const std::string& path, int depth, double start) -> void {
    std::vector<std::size_t> kids;
    for (const auto& [_, c] : tree[node].children) kids.push_back(c);
    std::stable_sort(kids.begin(), kids.end(), [&](std::size_t a, std::size_t b) { return tree[a].total > tree[b].total; });
    for (const auto c : kids) {
      const auto p = path.empty() ? tree[c].name : path + ";" + tree[c].name;
      out.push_back({p, tree[c].name, depth, start, tree[c].total, tree[c].calls});
      self(self, c, p, depth + 1, start);
      start += tree[c].total;
    }
  };
  visit(visit, 0, "", 0, 0.0);
  return out;
}

graphics::RPlot plot_flame_chart(const Profiler& profiler, int thread, const std::string& title) {
  const auto frames = flame_frames(profiler, thread);
  if (frames.empty()) throw std::invalid_argument("plot_flame_chart: no events on this thread");
  double root = 0;
  int depth = 0;
  for (const auto& f : frames) {
    if (f.depth == 0) root += f.total_us;
    depth = std::max(depth, f.depth);
  }
  const double width_ms = root / 1e3;
  auto p = graphics::RPlot::create();
  // About 7 px per character at size 11 on a ~1000 px wide plot area.
  const double ms_per_char = width_ms * 6.5 / 1000.0;
  for (const auto& f : frames) {
    const double x0 = f.start_us / 1e3, x1 = (f.start_us + f.total_us) / 1e3, y = f.depth;
    const auto c = color_of(f.name);
    p.rectangles({x0}, {y + 0.04}, {x1}, {y + 0.96}, "", graphics::RGBA{c.r, c.g, c.b, 0.75});
    const auto label = std::format("{} ({}%)", f.name, graphics::format_value(root > 0 ? 100 * f.total_us / root : 0, 1));
    if ((x1 - x0) > ms_per_char * static_cast<double>(label.size()))
      p.text((x0 + x1) / 2, y + 0.5, label, graphics::RGBA{255, 255, 255}, 11);
    else if ((x1 - x0) > ms_per_char * static_cast<double>(f.name.size()))
      p.text((x0 + x1) / 2, y + 0.5, f.name, graphics::RGBA{255, 255, 255}, 11);
  }
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (int d = 0; d <= depth; ++d) ticks.push_back(d + 0.5), labels.push_back(std::format("depth {}", d));
  p.y_ticks(ticks, labels).y_limits(0, depth + 1).x_limits(0, width_ms).x_label("time (ms)").y_label("stack depth").title(title);
  p.subtitle(std::format("{} frames on thread {}; {:.1f} ms in outermost scopes", frames.size(), thread, width_ms));
  return p;
}

} // namespace datamunge::nn
