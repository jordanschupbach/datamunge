/// @file birch_plots.cpp
/// @brief BIRCH CF-tree drawing.

#include <datamunge/stats/birch_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

graphics::RPlot plot_birch_tree(const std::vector<BirchTreeEntry>& e, const std::vector<std::size_t>& labels) {
  if (e.empty()) throw std::invalid_argument("plot_birch_tree: no entries");
  constexpr auto none = static_cast<std::size_t>(-1);
  const std::size_t m = e.size();
  std::size_t leaves = 0, depth = 0, total = 0;
  for (std::size_t i = 0; i < m; ++i) {
    if (e[i].parent != none && e[i].parent >= i) throw std::invalid_argument("plot_birch_tree: parents must precede their children");
    leaves += e[i].leaf, depth = std::max(depth, e[i].depth);
    if (e[i].parent == none) total += e[i].feature.count;
  }
  if (!labels.empty() && labels.size() != leaves) throw std::invalid_argument("plot_birch_tree: one label per leaf subcluster");
  // x: leaves in order; inner entries at the mean of their children (children follow parents, so go backwards).
  std::vector<double> x(m, 0.0), sum(m, 0.0), cnt(m, 0.0);
  std::size_t q = 0;
  for (std::size_t i = 0; i < m; ++i)
    if (e[i].leaf) x[i] = static_cast<double>(q++);
  for (std::size_t i = m; i-- > 0;) {
    if (!e[i].leaf) x[i] = cnt[i] > 0 ? sum[i] / cnt[i] : 0.0;
    if (e[i].parent != none) sum[e[i].parent] += x[i], cnt[e[i].parent] += 1;
  }
  double rx = 0, rn = 0;
  for (std::size_t i = 0; i < m; ++i)
    if (e[i].parent == none) rx += x[i], rn += 1;
  rx /= rn;
  const auto y = [](std::size_t d) { return -static_cast<double>(d) - 1.0; };
  const graphics::RGBA edge{148, 163, 184}, inner{51, 65, 85}, grey{148, 163, 184};
  auto plot = graphics::RPlot::create();
  for (std::size_t i = 0; i < m; ++i) {
    const double px = e[i].parent == none ? rx : x[e[i].parent];
    const double py = e[i].parent == none ? 0.0 : y(e[i].depth - 1);
    plot.lines({px, x[i]}, {py, y(e[i].depth)}, edge, 1.0);
  }
  std::size_t biggest = 1;
  for (const auto& v : e) biggest = std::max(biggest, v.feature.count);
  const auto radius = [&](std::size_t c) { return 2.0 + 12.0 * std::sqrt(static_cast<double>(c) / static_cast<double>(std::max(total, biggest))); };
  plot.bubbles({rx}, {0.0}, {radius(total)}, "root", inner);
  std::vector<double> ix, iy, ir;
  for (std::size_t i = 0; i < m; ++i)
    if (!e[i].leaf) ix.push_back(x[i]), iy.push_back(y(e[i].depth)), ir.push_back(radius(e[i].feature.count));
  if (!ix.empty()) plot.bubbles(ix, iy, ir, "inner entries", graphics::RGBA{51, 65, 85, 0.8});
  const auto pal = graphics::class_palette();
  std::size_t groups = 1;
  for (auto l : labels) groups = std::max(groups, l + 1);
  std::vector<std::size_t> sizes;
  for (std::size_t g = 0; g < (labels.empty() ? 1 : groups); ++g) {
    std::vector<double> lx, ly, lr;
    for (std::size_t i = 0; i < m; ++i)
      if (e[i].leaf && (labels.empty() || labels[e[i].leaf_index] == g)) lx.push_back(x[i]), ly.push_back(y(e[i].depth)), lr.push_back(radius(e[i].feature.count));
    if (!lx.empty())
      plot.bubbles(lx, ly, lr, labels.empty() ? "leaf subclusters" : std::format("cluster {}", g + 1),
                   labels.empty() ? grey : pal[g % pal.size()]);
  }
  for (const auto& v : e)
    if (v.leaf) sizes.push_back(v.feature.count);
  std::ranges::sort(sizes);
  const double median = sizes.size() % 2 ? static_cast<double>(sizes[sizes.size() / 2])
                                         : 0.5 * static_cast<double>(sizes[sizes.size() / 2 - 1] + sizes[sizes.size() / 2]);
  std::vector<double> ty;
  std::vector<std::string> tl{"root"};
  ty.push_back(0.0);
  for (std::size_t d = 0; d <= depth; ++d) ty.push_back(y(d)), tl.push_back(d == depth ? "leaf entries" : std::format("level {}", d + 1));
  plot.y_ticks(ty, tl).x_ticks({0.0}, {""}).show_grid(false)
      .x_limits(-1, static_cast<double>(leaves)).y_limits(y(depth) - 0.6, 0.6).title("BIRCH cluster-feature tree")
      .subtitle(std::format("height {}; {} entries; {} leaf subclusters holding {} observations (largest {}, median {})", depth + 1, m, leaves, total,
                            sizes.back(), graphics::format_value(median, 4)))
      .x_label("leaf subclusters, in tree order").y_label("");
  return plot;
}

} // namespace datamunge::stats
