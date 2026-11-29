/// @file coefficient_function_plots.cpp
/// @brief Bootstrap bands and coefficient-function plots.

#include <datamunge/fda/coefficient_function_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/random/random.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::fda {

namespace {
double quantile(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double h = p * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(h));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (h - static_cast<double>(lo)) * (v[hi] - v[lo]);
}
} // namespace

FunctionBand bootstrap_function_band(std::size_t n, const std::function<std::vector<double>(const std::vector<std::size_t>&)>& refit,
                                     std::size_t replicates, double level, std::uint64_t seed) {
  if (n < 2) throw std::invalid_argument("bootstrap_function_band: need at least two subjects");
  if (replicates < 10) throw std::invalid_argument("bootstrap_function_band: need at least 10 replicates");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("bootstrap_function_band: level must be in (0, 1)");
  random::SplitMix64 rng(seed);
  std::vector<std::vector<double>> draws;
  FunctionBand band;
  band.level = level;
  std::vector<std::size_t> rows(n);
  for (std::size_t b = 0; b < replicates; ++b) {
    for (auto& r : rows) r = static_cast<std::size_t>(rng.next_u64() % n);
    try {
      auto f = refit(rows);
      if (!draws.empty() && f.size() != draws.front().size()) throw std::invalid_argument("bootstrap_function_band: refits differ in length");
      draws.push_back(std::move(f));
    } catch (const std::invalid_argument& e) {
      if (std::string_view(e.what()).starts_with("bootstrap_function_band")) throw;
      ++band.failures;
    } catch (const std::exception&) {
      ++band.failures;
    }
  }
  if (draws.size() < 10) throw std::invalid_argument("bootstrap_function_band: fewer than 10 refits succeeded");
  band.replicates = draws.size();
  const std::size_t m = draws.front().size();
  for (std::size_t j = 0; j < m; ++j) {
    std::vector<double> col;
    for (const auto& d : draws) col.push_back(d[j]);
    band.lower.push_back(quantile(col, 0.5 * (1 - level)));
    band.upper.push_back(quantile(col, 0.5 * (1 + level)));
  }
  return band;
}

graphics::RPlot plot_coefficient_function(const std::vector<double>& t, const std::vector<double>& est, const FunctionBand& band,
                                          const std::vector<double>& truth, const std::string& title) {
  const std::size_t m = t.size();
  if (m < 2 || est.size() != m) throw std::invalid_argument("plot_coefficient_function: need at least two points and one estimate per point");
  const bool has_band = !band.lower.empty() || !band.upper.empty();
  if (has_band && (band.lower.size() != m || band.upper.size() != m)) throw std::invalid_argument("plot_coefficient_function: band length differs");
  if (!truth.empty() && truth.size() != m) throw std::invalid_argument("plot_coefficient_function: truth length differs");
  auto plot = graphics::RPlot::create();
  double lo = 0, hi = 0;
  for (double v : est) lo = std::min(lo, v), hi = std::max(hi, v);
  std::string sub = "no band";
  if (has_band) {
    std::vector<double> px(t), py(band.upper);
    px.insert(px.end(), t.rbegin(), t.rend());
    py.insert(py.end(), band.lower.rbegin(), band.lower.rend());
    plot.polygon(px, py, graphics::RGBA{37, 99, 235, 0.18}, true)
        .lines(t, band.upper, std::format("{}% pointwise band", graphics::format_value(100 * band.level, 3)), graphics::RGBA{96, 165, 250}, 1.0)
        .lines(t, band.lower, graphics::RGBA{96, 165, 250}, 1.0);
    for (std::size_t j = 0; j < m; ++j) lo = std::min(lo, band.lower[j]), hi = std::max(hi, band.upper[j]);
    // Maximal runs where the band excludes zero, measured between their end points.
    std::vector<std::pair<double, double>> runs;
    double covered = 0;
    for (std::size_t j = 0; j < m;) {
      const auto off = [&](std::size_t q) { return band.lower[q] > 0 || band.upper[q] < 0; };
      if (!off(j)) { ++j; continue; }
      std::size_t k = j;
      while (k + 1 < m && off(k + 1) && (band.lower[k + 1] > 0) == (band.lower[j] > 0)) ++k;
      runs.emplace_back(t[j], t[k]);
      covered += t[k] - t[j];
      j = k + 1;
    }
    if (runs.empty()) {
      sub = "band covers zero everywhere";
    } else {
      sub = std::format("band excludes zero on {}% of the domain: ", graphics::format_value(100 * covered / (t.back() - t.front()), 2));
      for (std::size_t q = 0; q < std::min<std::size_t>(runs.size(), 3); ++q)
        sub += std::format("{}[{}, {}]", q ? ", " : "", graphics::format_value(runs[q].first, 3), graphics::format_value(runs[q].second, 3));
      if (runs.size() > 3) sub += ", …";
    }
  }
  plot.lines({t.front(), t.back()}, {0.0, 0.0}, graphics::RGBA{100, 116, 139}, 1.0);
  if (!truth.empty()) {
    plot.lines(t, truth, "true function", graphics::RGBA{234, 88, 12}, 2.0);
    for (double v : truth) lo = std::min(lo, v), hi = std::max(hi, v);
  }
  plot.lines(t, est, "estimate", graphics::RGBA{17, 24, 39}, 2.4);
  plot.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.4 * (hi - lo + 1e-12));
  plot.title(title).subtitle(sub).x_label("t").y_label("β(t)");
  return plot;
}

} // namespace datamunge::fda
