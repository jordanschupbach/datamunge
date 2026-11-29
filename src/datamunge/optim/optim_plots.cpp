/// @file optim_plots.cpp
/// @brief Implementation of the solver-agnostic optimization figures.

#include <datamunge/optim/optim_plots.hpp>

#include <functional>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/plot/generative_monitors.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::optim {

namespace g = graphics;

namespace {
constexpr double kFloor = 1e-16;

/// Compact value text that keeps tiny and huge values visible.
std::string compact(double v) {
  const double a = std::abs(v);
  return a != 0 && (a < 1e-3 || a >= 1e6) ? std::format("{:.2e}", v) : g::format_value(v, 3);
}

/// Decade ticks thinned to at most about eight labels.
g::AxisTicks thinned_log_ticks(double lo, double hi) {
  auto t = g::log10_ticks(std::pow(10.0, lo), std::pow(10.0, hi));
  const std::size_t step = (t.positions.size() + 7) / 8;
  if (step <= 1) return t;
  g::AxisTicks out;
  for (std::size_t i = 0; i < t.positions.size(); ++i)
    if (std::abs(std::fmod(std::round(t.positions[i]), double(step))) < 0.5) out.positions.push_back(t.positions[i]), out.labels.push_back(t.labels[i]);
  return out.positions.size() >= 2 ? out : t;
}

/// Draws one convergence panel; returns false when no series had a finite value.
bool convergence_panel(g::RPlot& p, const std::vector<ConvergenceSeries>& series, bool gradient, const ConvergenceOptions& o) {
  double lo = INFINITY, hi = -INFINITY;
  std::string sub;
  bool any = false;
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& s = series[k];
    const auto& v = gradient ? s.gradient_norm : s.objective;
    std::vector<double> x, y;
    double best = INFINITY, last = NAN;
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (!std::isfinite(v[i])) continue;
      double value = gradient ? v[i] : v[i] - o.reference;
      if (!gradient && o.running_best) value = best = std::min(best, value);
      last = value;
      const bool log = gradient ? o.log_gradient : o.log_objective;
      const double plotted = log ? std::log10(std::max(value, kFloor)) : value;
      x.push_back(o.axis == ConvergenceAxis::Evaluations ? s.evaluations[i] : double(i + 1));
      y.push_back(plotted);
      lo = std::min(lo, plotted), hi = std::max(hi, plotted);
    }
    if (x.empty()) continue;
    any = true;
    p.lines(x, y, s.name, g::class_color(k), 1.8);
    if (x.size() == 1) p.points(x, y, "", g::class_color(k), 4);
    sub += std::format("{}{} {}", sub.empty() ? "final: " : ", ", s.name, compact(last));
  }
  if (!any) return false;
  const bool log = gradient ? o.log_gradient : o.log_objective;
  if (log) {
    const auto t = thinned_log_ticks(lo, hi);
    p.y_ticks(t.positions, t.labels);
  }
  // Headroom for the legend.
  p.y_limits(lo - 0.05 * std::max(hi - lo, 1e-9), hi + 0.3 * std::max(hi - lo, log ? 1.0 : 1e-9));
  const std::string what = gradient ? "gradient norm" : (o.reference != 0 ? "objective − reference" : "objective");
  p.title(gradient ? "Gradient norm" : (o.running_best ? "Best objective so far" : "Objective"))
      .subtitle(sub)
      .x_label(o.axis == ConvergenceAxis::Evaluations ? "function evaluations" : "iteration")
      .y_label(log ? what + " (log scale)" : what);
  return true;
}
/// Shades f on a grid over the window as equal bands of log10(f − min + ε) (or f), darker lower.
void shade_objective(g::RPlot& p, const std::function<double(double, double)>& f, std::array<double, 2> xr, std::array<double, 2> yr,
                     std::size_t grid, std::size_t levels, bool log_levels, const char* who) {
  std::vector<double> xs(grid), ys(grid);
  for (std::size_t i = 0; i < grid; ++i) {
    xs[i] = xr[0] + (xr[1] - xr[0]) * double(i) / double(grid - 1);
    ys[i] = yr[0] + (yr[1] - yr[0]) * double(i) / double(grid - 1);
  }
  std::vector<std::vector<double>> z(grid, std::vector<double>(grid));
  double lo = INFINITY, hi = -INFINITY;
  for (std::size_t i = 0; i < grid; ++i)
    for (std::size_t j = 0; j < grid; ++j) {
      z[i][j] = f(xs[i], ys[j]);
      if (std::isfinite(z[i][j])) lo = std::min(lo, z[i][j]), hi = std::max(hi, z[i][j]);
      else z[i][j] = NAN;
    }
  if (!std::isfinite(lo)) throw std::invalid_argument(std::string(who) + ": no finite objective value on the grid");
  const double eps = std::max(1e-6 * (hi - lo), 1e-300);
  double zlo = INFINITY, zhi = -INFINITY;
  for (auto& row : z)
    for (auto& v : row)
      if (std::isfinite(v)) v = log_levels ? std::log10(v - lo + eps) : v, zlo = std::min(zlo, v), zhi = std::max(zhi, v);
  if (!(zhi > zlo)) zhi = zlo + 1;
  const auto scale = g::ColorScale::sequential(0, double(levels - 1));
  std::vector<g::RGBA> palette;
  for (std::size_t k = 0; k < levels; ++k) palette.push_back(scale(double(k)));
  for (auto& row : z)
    for (auto& v : row)
      if (std::isfinite(v)) v = std::min(double(levels - 1), std::floor((v - zlo) / (zhi - zlo) * double(levels)));
  p.image(xs, ys, z, palette, 0, double(levels - 1));
}
/// Draws paths (halo, coloured line, markers); appends one subtitle piece per path; returns the
/// number of points clamped to the window.
std::size_t draw_paths(g::RPlot& p, const std::vector<OptimizerPath>& paths, std::array<double, 2> xr, std::array<double, 2> yr,
                       const std::function<std::string(const OptimizerPath&)>& describe, std::string& sub) {
  std::size_t clamped = 0;
  for (std::size_t k = 0; k < paths.size(); ++k) {
    const auto c = g::class_color(k + 1);  // skip blue, which is close to the dark end of the shading
    std::vector<double> x, y;
    const auto& pts = paths[k].points;
    const std::size_t stride = (pts.size() + 1999) / 2000;  // long paths: at most ~2000 drawn points
    for (std::size_t i = 0; i < pts.size(); ++i) {
      const auto& q = pts[i];
      const double cx = std::clamp(q[0], xr[0], xr[1]), cy = std::clamp(q[1], yr[0], yr[1]);
      clamped += cx != q[0] || cy != q[1];
      if (i % stride == 0 || i + 1 == pts.size()) x.push_back(cx), y.push_back(cy);
    }
    p.lines(x, y, "", g::RGBA{255, 255, 255, 0.9}, 3.4);
    p.lines(x, y, paths[k].name, c, 1.8);
    if (pts.size() <= 150) p.points(x, y, "", c, 2.6);
    p.points({x.front()}, {y.front()}, "", g::RGBA{255, 255, 255}, 6);
    p.points({x.front()}, {y.front()}, "", c, 3.5);
    p.points({x.back()}, {y.back()}, "", c, 6.5);
    sub += (sub.empty() ? "" : "; ") + describe(paths[k]);
  }
  return clamped;
}

}  // namespace

g::RLayout plot_convergence(const std::vector<ConvergenceSeries>& series, const ConvergenceOptions& o) {
  if (series.empty()) throw std::invalid_argument("plot_convergence: no series");
  bool gradients = false;
  for (const auto& s : series) {
    if (!s.gradient_norm.empty() && s.gradient_norm.size() != s.objective.size())
      throw std::invalid_argument("plot_convergence: gradient_norm must be empty or match objective");
    if (o.axis == ConvergenceAxis::Evaluations && s.evaluations.size() != s.objective.size())
      throw std::invalid_argument("plot_convergence: the Evaluations axis needs one evaluation count per row");
    if (!s.evaluations.empty() && s.evaluations.size() != s.objective.size())
      throw std::invalid_argument("plot_convergence: evaluations must be empty or match objective");
    for (double v : s.gradient_norm) gradients = gradients || std::isfinite(v);
  }
  auto left = g::RPlot::create();
  if (!convergence_panel(left, series, false, o)) throw std::invalid_argument("plot_convergence: no finite objective value");
  auto layout = g::RLayout::create(1, gradients ? 2 : 1);
  layout.add(left);
  if (gradients) {
    auto right = g::RPlot::create();
    convergence_panel(right, series, true, o);
    layout.add(right);
  }
  layout.title(o.title).size(gradients ? 1150 : 700, 460).fit_panels();
  return layout;
}

ConvergenceSeries convergence_series(const OptimizationRun& run, const std::string& name, ArbitraryFunction* objective,
                                     const std::vector<std::string>& kinds) {
  const auto r = run.trace.requests();
  ConvergenceSeries s{.name = name};
  double evaluations = 0;
  for (std::size_t i = 0; i < r.nrows(); ++i) {
    const auto kind = r.string_at("kind", i);
    if (kind == "value" || kind == "gradient") ++evaluations;
    if (std::ranges::find(kinds, kind) == kinds.end()) continue;
    double value = r.double_at("value", i);
    if (!std::isfinite(value) && objective && kind == "gradient") {
      std::vector<double> x;
      for (std::size_t j = 0; r.has_column("x" + std::to_string(j)); ++j) x.push_back(r.double_at("x" + std::to_string(j), i));
      value = objective->evaluate(x);
    }
    s.objective.push_back(value);
    s.gradient_norm.push_back(r.double_at("gradient_norm", i));
    s.evaluations.push_back(evaluations);
  }
  return s;
}

g::RPlot plot_optimizer_paths(const std::function<double(double, double)>& f, const std::vector<OptimizerPath>& paths,
                              const OptimizerPathOptions& o) {
  if (paths.empty()) throw std::invalid_argument("plot_optimizer_paths: no paths");
  if (o.grid < 2 || o.levels < 2) throw std::invalid_argument("plot_optimizer_paths: need at least 2 grid points and 2 levels");
  if (!(o.x_range[1] > o.x_range[0]) || !(o.y_range[1] > o.y_range[0])) throw std::invalid_argument("plot_optimizer_paths: empty range");
  for (const auto& p : paths) {
    if (p.points.empty()) throw std::invalid_argument("plot_optimizer_paths: empty path");
    for (const auto& q : p.points)
      if (!std::isfinite(q[0]) || !std::isfinite(q[1])) throw std::invalid_argument("plot_optimizer_paths: non-finite point");
  }
  auto p = g::RPlot::create();
  shade_objective(p, f, o.x_range, o.y_range, o.grid, o.levels, o.log_levels, "plot_optimizer_paths");
  // Legend headroom above the shaded window (plots do not let the legend move).
  const double span = o.y_range[1] - o.y_range[0];
  p.x_limits(o.x_range[0], o.x_range[1]).y_limits(o.y_range[0], o.y_range[1] + 0.06 * span + 0.07 * span * double(paths.size()));
  std::string sub;
  const std::size_t clamped = draw_paths(p, paths, o.x_range, o.y_range, [&](const OptimizerPath& path) {
    const auto& last = path.points.back();
    return std::format("{}: {} points, final {}", path.name, path.points.size(), compact(f(last[0], last[1])));
  }, sub);
  if (std::isfinite(o.optimum[0]) && std::isfinite(o.optimum[1])) {
    const double dx = 0.025 * (o.x_range[1] - o.x_range[0]), dy = 0.025 * (o.y_range[1] - o.y_range[0]);
    const g::RGBA star{255, 255, 255};
    p.lines({o.optimum[0] - dx, o.optimum[0] + dx}, {o.optimum[1], o.optimum[1]}, "", star, 2.4);
    p.lines({o.optimum[0], o.optimum[0]}, {o.optimum[1] - dy, o.optimum[1] + dy}, "", star, 2.4);
  }
  if (clamped) sub += std::format("; {} point(s) outside the window drawn at its edge", clamped);
  p.title(o.title).subtitle(sub).x_label("x1").y_label("x2");
  return p;
}

OptimizerPath optimizer_path(const OptimizationRun& run, const std::string& name, const std::string& kind, bool append_final) {
  const auto r = run.trace.requests();
  if (!r.has_column("x0") || !r.has_column("x1") || r.has_column("x2")) throw std::invalid_argument("optimizer_path: the run must be two-dimensional");
  OptimizerPath out{.name = name};
  for (std::size_t i = 0; i < r.nrows(); ++i)
    if (r.string_at("kind", i) == kind) out.points.push_back({r.double_at("x0", i), r.double_at("x1", i)});
  if (append_final && run.coordinates.size() == 2 &&
      (out.points.empty() || out.points.back()[0] != run.coordinates[0] || out.points.back()[1] != run.coordinates[1]))
    out.points.push_back({run.coordinates[0], run.coordinates[1]});
  return out;
}

PopulationHistory population_history(const OptimizationRun& run, std::size_t n, PopulationReading reading) {
  if (n == 0) throw std::invalid_argument("population_history: population size must be positive");
  const auto r = run.trace.requests();
  std::vector<std::vector<double>> points;
  std::vector<double> values;
  for (std::size_t i = 0; i < r.nrows(); ++i) {
    if (r.string_at("kind", i) != "value") continue;
    std::vector<double> x;
    for (std::size_t j = 0; r.has_column("x" + std::to_string(j)); ++j) x.push_back(r.double_at("x" + std::to_string(j), i));
    points.push_back(std::move(x)), values.push_back(r.double_at("value", i));
  }
  if (points.size() < n) throw std::invalid_argument("population_history: fewer value requests than one generation");
  PopulationHistory h;
  for (std::size_t g0 = 0; g0 + n <= points.size(); g0 += n) {
    std::vector<std::vector<double>> pos(points.begin() + std::ptrdiff_t(g0), points.begin() + std::ptrdiff_t(g0 + n));
    std::vector<double> fit(values.begin() + std::ptrdiff_t(g0), values.begin() + std::ptrdiff_t(g0 + n));
    if (reading == PopulationReading::GreedyReplacement && !h.positions.empty()) {
      auto keep_pos = h.positions.back();
      auto keep_fit = h.fitness.back();
      for (std::size_t i = 0; i < n; ++i)
        if (fit[i] <= keep_fit[i]) keep_pos[i] = pos[i], keep_fit[i] = fit[i];
      pos = std::move(keep_pos), fit = std::move(keep_fit);
    }
    h.positions.push_back(std::move(pos)), h.fitness.push_back(std::move(fit));
  }
  return h;
}

double population_diversity(const std::vector<std::vector<double>>& m) {
  if (m.empty()) throw std::invalid_argument("population_diversity: no members");
  const std::size_t d = m.front().size();
  std::vector<double> c(d, 0);
  for (const auto& x : m) {
    if (x.size() != d) throw std::invalid_argument("population_diversity: ragged coordinates");
    for (std::size_t j = 0; j < d; ++j) c[j] += x[j] / double(m.size());
  }
  double ss = 0;
  for (const auto& x : m)
    for (std::size_t j = 0; j < d; ++j) ss += (x[j] - c[j]) * (x[j] - c[j]);
  return std::sqrt(ss / double(m.size()));
}

g::RLayout plot_population(const PopulationHistory& h, const PopulationPlotOptions& o) {
  const std::size_t G = h.positions.size();
  if (G == 0 || h.fitness.size() != G) throw std::invalid_argument("plot_population: one fitness vector per generation");
  for (std::size_t gi = 0; gi < G; ++gi) {
    if (h.positions[gi].empty() || h.fitness[gi].size() != h.positions[gi].size())
      throw std::invalid_argument("plot_population: one fitness per member");
    for (const auto& x : h.positions[gi])
      if (o.dims[0] >= x.size() || o.dims[1] >= x.size()) throw std::invalid_argument("plot_population: dimension out of range");
  }
  auto snaps = o.snapshots;
  if (snaps.empty()) snaps = G >= 3 ? std::vector<std::size_t>{0, (G - 1) / 2, G - 1} : (G == 2 ? std::vector<std::size_t>{0, 1} : std::vector<std::size_t>{0});
  if (snaps.size() > 3) throw std::invalid_argument("plot_population: at most three snapshots");
  for (auto s : snaps)
    if (s >= G) throw std::invalid_argument("plot_population: snapshot past the last generation");
  // Snapshot window.
  auto xr = o.x_range, yr = o.y_range;
  if (!std::isfinite(xr[0]) || !std::isfinite(xr[1]) || !std::isfinite(yr[0]) || !std::isfinite(yr[1])) {
    double x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (auto s : snaps)
      for (const auto& x : h.positions[s])
        x0 = std::min(x0, x[o.dims[0]]), x1 = std::max(x1, x[o.dims[0]]), y0 = std::min(y0, x[o.dims[1]]), y1 = std::max(y1, x[o.dims[1]]);
    const double px = std::max(0.05 * (x1 - x0), 1e-6), py = std::max(0.05 * (y1 - y0), 1e-6);
    if (!std::isfinite(xr[0]) || !std::isfinite(xr[1])) xr = {x0 - px, x1 + px};
    if (!std::isfinite(yr[0]) || !std::isfinite(yr[1])) yr = {y0 - py, y1 + py};
  }
  auto layout = g::RLayout::create(2, 3);
  const auto member = g::class_color(1), best_c = g::RGBA{255, 255, 255};
  for (std::size_t k = 0; k < 3; ++k) {
    auto p = g::RPlot::create();
    if (k < snaps.size()) {
      const auto s = snaps[k];
      if (o.objective) shade_objective(p, o.objective, xr, yr, std::max<std::size_t>(o.shading_grid, 2), std::max<std::size_t>(o.shading_levels, 2), o.log_shading, "plot_population");
      std::vector<double> x, y;
      std::size_t b = 0;
      for (std::size_t i = 0; i < h.positions[s].size(); ++i) {
        x.push_back(std::clamp(h.positions[s][i][o.dims[0]], xr[0], xr[1])), y.push_back(std::clamp(h.positions[s][i][o.dims[1]], yr[0], yr[1]));
        if (h.fitness[s][i] < h.fitness[s][b]) b = i;
      }
      p.points(x, y, "", g::RGBA{255, 255, 255, 0.8}, 4.2).points(x, y, "", member, 3.0);
      p.points({x[b]}, {y[b]}, "", g::RGBA{30, 41, 59}, 7.5).points({x[b]}, {y[b]}, "", best_c, 5.0);
      p.x_limits(xr[0], xr[1]).y_limits(yr[0], yr[1]);
      p.title(std::format("Generation {}", s)).subtitle(std::format("best {}; diversity {}", compact(h.fitness[s][b]), compact(population_diversity(h.positions[s]))));
      p.x_label(std::format("x{}", o.dims[0] + 1)).y_label(std::format("x{}", o.dims[1] + 1));
    } else {
      p.points({0}, {0}, "", g::RGBA{255, 255, 255, 0}, 0.1).hide_axes();  // blank panel (a plot needs a series)
    }
    layout.add(p);
  }
  // Fitness by generation.
  const auto tf = [&](double v) { return o.log_fitness ? std::log10(std::max(v - o.reference, kFloor)) : v - o.reference; };
  std::vector<double> gx, best, med, mean, div;
  double lo = INFINITY, hi = -INFINITY;
  for (std::size_t gi = 0; gi < G; ++gi) {
    auto f = h.fitness[gi];
    std::ranges::sort(f);
    double m = 0;
    for (double v : f) m += v / double(f.size());
    gx.push_back(double(gi)), best.push_back(tf(f.front())), med.push_back(tf(f[f.size() / 2])), mean.push_back(tf(m));
    div.push_back(population_diversity(h.positions[gi]));
    for (double v : {best.back(), med.back(), mean.back()}) lo = std::min(lo, v), hi = std::max(hi, v);
  }
  auto fit = g::RPlot::create();
  fit.lines(gx, mean, "mean", g::class_color(3), 1.6).lines(gx, med, "median", g::class_color(2), 1.6).lines(gx, best, "best", g::class_color(0), 2.0);
  if (o.log_fitness) {
    const auto t = thinned_log_ticks(lo, hi);
    fit.y_ticks(t.positions, t.labels);
  }
  fit.y_limits(lo - 0.05 * std::max(hi - lo, 1e-9), hi + 0.35 * std::max(hi - lo, 1.0));
  const auto& last = h.fitness.back();
  fit.title("Fitness by generation")
      .subtitle(std::format("last generation: best {}, median {}", compact(*std::ranges::min_element(last)), compact([&] {
                              auto f = last;
                              std::ranges::sort(f);
                              return f[f.size() / 2];
                            }())))
      .x_label("generation")
      .y_label(o.log_fitness ? "fitness − reference (log scale)" : "fitness − reference");
  layout.add(fit);
  auto dv = g::RPlot::create();
  dv.lines(gx, div, "", g::class_color(4), 2.0);
  dv.title("Diversity").subtitle(std::format("RMS distance to centroid: {} → {}", compact(div.front()), compact(div.back()))).x_label("generation").y_label("diversity");
  layout.add(dv);
  // Final generation, sorted.
  auto fs = last;
  std::ranges::sort(fs);
  std::vector<double> rx, ry;
  for (std::size_t i = 0; i < fs.size(); ++i) rx.push_back(double(i + 1)), ry.push_back(tf(fs[i]));
  auto rp = g::RPlot::create();
  rp.points(rx, ry, "", g::class_color(1), 3.0);
  const auto [rlo, rhi] = std::ranges::minmax(ry);
  if (o.log_fitness) {
    const auto t = thinned_log_ticks(rlo, std::max(rhi, rlo + 1e-9));
    rp.y_ticks(t.positions, t.labels);
  }
  std::size_t at_best = 0;
  for (double v : fs) at_best += v <= fs.front() + 1e-12 * std::max(1.0, std::abs(fs.front()));
  rp.title(std::format("Generation {}, sorted", G - 1)).subtitle(std::format("{} of {} members within 1e-12 of the best", at_best, fs.size()))
      .x_label("member rank").y_label(o.log_fitness ? "fitness − reference (log scale)" : "fitness − reference");
  layout.add(rp);
  layout.title(o.title).size(1300, 860).fit_panels();
  return layout;
}

namespace {
void check_objectives(const std::vector<std::vector<double>>& pts, std::size_t names, const char* who) {
  if (pts.empty()) throw std::invalid_argument(std::string(who) + ": no points");
  const std::size_t m = pts.front().size();
  if (m < 2) throw std::invalid_argument(std::string(who) + ": at least two objectives");
  for (const auto& y : pts) {
    if (y.size() != m) throw std::invalid_argument(std::string(who) + ": ragged objectives");
    for (double v : y)
      if (!std::isfinite(v)) throw std::invalid_argument(std::string(who) + ": non-finite objective");
  }
  if (names != 0 && names != m) throw std::invalid_argument(std::string(who) + ": one name per objective");
}

std::vector<char> front_mask(const std::vector<std::vector<double>>& pts) {
  std::vector<char> on(pts.size(), 1);
  for (std::size_t i = 0; i < pts.size(); ++i)
    for (std::size_t j = 0; j < pts.size() && on[i]; ++j)
      if (i != j && dominates(pts[j], pts[i])) on[i] = 0;
  return on;
}

std::string objective_name(const std::vector<std::string>& names, std::size_t k) { return names.empty() ? std::format("f{}", k + 1) : names[k]; }
}  // namespace

g::RLayout plot_pareto_front(const std::vector<std::vector<double>>& pts, const ParetoPlotOptions& o) {
  check_objectives(pts, o.objective_names.size(), "plot_pareto_front");
  const std::size_t m = pts.front().size();
  for (const auto& r : o.reference_front)
    if (r.size() != m) throw std::invalid_argument("plot_pareto_front: reference front has the wrong number of objectives");
  const auto on = front_mask(pts);
  const auto nfront = std::size_t(std::ranges::count(on, 1));
  const g::RGBA grey{148, 163, 184}, front_c = g::class_color(0), ref_c{100, 116, 139};
  if (m > 3) {
    auto layout = g::RLayout::create(1, 1);
    layout.add(plot_parallel_coordinates(pts, o.objective_names, o.title)).size(900, 480).fit_panels();
    return layout;
  }
  std::vector<std::array<std::size_t, 2>> pairs = m == 2 ? std::vector<std::array<std::size_t, 2>>{{0, 1}}
                                                         : std::vector<std::array<std::size_t, 2>>{{0, 1}, {0, 2}, {1, 2}};
  auto layout = g::RLayout::create(1, pairs.size());
  for (const auto& [a, b] : pairs) {
    auto p = g::RPlot::create();
    if (!o.reference_front.empty()) {
      std::vector<std::array<double, 2>> r;
      for (const auto& y : o.reference_front) r.push_back({y[a], y[b]});
      std::ranges::sort(r);
      std::vector<double> rx, ry;
      for (const auto& q : r) rx.push_back(q[0]), ry.push_back(q[1]);
      if (m == 2) p.lines(rx, ry, "reference front", ref_c, 1.6);
      else p.points(rx, ry, "reference front", g::RGBA{ref_c.r, ref_c.g, ref_c.b, 0.35}, 1.6);
    }
    std::vector<double> dx, dy;
    std::vector<std::array<double, 2>> f;
    for (std::size_t i = 0; i < pts.size(); ++i)
      if (on[i]) f.push_back({pts[i][a], pts[i][b]});
      else dx.push_back(pts[i][a]), dy.push_back(pts[i][b]);
    if (!dx.empty()) p.points(dx, dy, "dominated", grey, 3.0);
    std::ranges::sort(f);
    std::vector<double> fx, fy;
    for (const auto& q : f) fx.push_back(q[0]), fy.push_back(q[1]);
    if (m == 2 && f.size() > 1) {
      // Attainment staircase: the boundary of the dominated region.
      std::vector<double> sx{fx[0]}, sy{fy[0]};
      for (std::size_t i = 1; i < f.size(); ++i) sx.insert(sx.end(), {fx[i], fx[i]}), sy.insert(sy.end(), {fy[i - 1], fy[i]});
      p.lines(sx, sy, "", g::RGBA{front_c.r, front_c.g, front_c.b, 0.6}, 1.2);
    }
    p.points(fx, fy, "non-dominated", front_c, 3.6);
    // Legend headroom.
    double lo = INFINITY, hi = -INFINITY;
    for (const auto& y : pts) lo = std::min(lo, y[b]), hi = std::max(hi, y[b]);
    for (const auto& y : o.reference_front) lo = std::min(lo, y[b]), hi = std::max(hi, y[b]);
    const double span = std::max(hi - lo, 1e-9);
    p.y_limits(lo - 0.05 * span, hi + 0.3 * span);
    p.x_label(objective_name(o.objective_names, a)).y_label(objective_name(o.objective_names, b));
    if (m == 2) p.title(o.title);
    else p.title(std::format("{} vs {}", objective_name(o.objective_names, b), objective_name(o.objective_names, a)));
    p.subtitle(std::format("{} of {} points non-dominated{}", nfront, pts.size(), m == 3 ? " (in all three objectives)" : ""));
    layout.add(p);
  }
  if (m == 3) layout.title(o.title);
  layout.size(m == 2 ? 760 : 1300, 480).fit_panels();
  return layout;
}

g::RPlot plot_parallel_coordinates(const std::vector<std::vector<double>>& pts, const std::vector<std::string>& names, const std::string& title) {
  check_objectives(pts, names.size(), "plot_parallel_coordinates");
  const std::size_t m = pts.front().size();
  std::vector<double> lo(m, INFINITY), hi(m, -INFINITY);
  for (const auto& y : pts)
    for (std::size_t k = 0; k < m; ++k) lo[k] = std::min(lo[k], y[k]), hi[k] = std::max(hi[k], y[k]);
  const auto on = front_mask(pts);
  const auto scaled = [&](const std::vector<double>& y) {
    std::vector<double> v(m);
    for (std::size_t k = 0; k < m; ++k) v[k] = hi[k] > lo[k] ? (y[k] - lo[k]) / (hi[k] - lo[k]) : 0.5;
    return v;
  };
  std::vector<double> xs(m);
  for (std::size_t k = 0; k < m; ++k) xs[k] = double(k);
  auto p = g::RPlot::create();
  for (std::size_t k = 0; k < m; ++k) p.lines({double(k), double(k)}, {0, 1}, "", g::RGBA{51, 65, 85}, 1.2);
  for (std::size_t i = 0; i < pts.size(); ++i)
    if (!on[i]) p.lines(xs, scaled(pts[i]), "", g::RGBA{148, 163, 184, 0.45}, 0.8);
  const auto scale = g::ColorScale::sequential(0, 1);
  for (std::size_t i = 0; i < pts.size(); ++i)
    if (on[i]) {
      const auto v = scaled(pts[i]);
      p.lines(xs, v, "", g::RGBA{scale(v[0]).r, scale(v[0]).g, scale(v[0]).b, 0.8}, 1.2);
    }
  // Range labels under each axis (tick labels are single-line), names as ticks.
  for (std::size_t k = 0; k < m; ++k) {
    p.text(double(k), -0.07, std::format("{} – {}", compact(lo[k]), compact(hi[k])), g::RGBA{71, 85, 105}, 10);
  }
  std::vector<std::string> tick_names;
  for (std::size_t k = 0; k < m; ++k) tick_names.push_back(objective_name(names, k));
  p.x_ticks(xs, tick_names).y_ticks({0, 0.5, 1}, {"min", "mid", "max"}).x_limits(-0.3, double(m) - 0.7).y_limits(-0.12, 1.05);
  p.title(title).subtitle(std::format("{} of {} points non-dominated", std::ranges::count(on, 1), pts.size()))
      .x_label("objective (range below each axis; non-dominated lines coloured by the first objective)")
      .y_label("scaled value");
  return p;
}

g::RPlot plot_hypervolume(const std::vector<HypervolumeSeries>& series, double best, const std::string& title) {
  if (series.empty()) throw std::invalid_argument("plot_hypervolume: no series");
  const bool share = std::isfinite(best);
  if (share && !(best > 0)) throw std::invalid_argument("plot_hypervolume: best must be positive");
  auto p = g::RPlot::create();
  std::string sub;
  double lo = INFINITY, hi = -INFINITY;
  std::size_t longest = 0;
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& s = series[k];
    if (s.values.empty()) throw std::invalid_argument("plot_hypervolume: empty series");
    std::vector<double> x, y;
    for (std::size_t gi = 0; gi < s.values.size(); ++gi) {
      if (!std::isfinite(s.values[gi])) throw std::invalid_argument("plot_hypervolume: non-finite value");
      x.push_back(double(gi)), y.push_back(share ? s.values[gi] / best : s.values[gi]);
      lo = std::min(lo, y.back()), hi = std::max(hi, y.back());
    }
    longest = std::max(longest, s.values.size());
    p.lines(x, y, s.name, g::class_color(k), 2.0);
    sub += std::format("{}{} {}", sub.empty() ? "final: " : ", ", s.name, compact(s.values.back()));
    if (share) sub += std::format(" ({}%)", g::format_value(100 * s.values.back() / best, 1));
  }
  if (share) {
    for (std::size_t gi = 0; gi + 1 < longest; gi += 4)
      p.lines({double(gi), std::min(double(gi) + 2, double(longest - 1))}, {1, 1}, gi == 0 ? "true front" : "", g::RGBA{100, 116, 139}, 1.4);
    hi = std::max(hi, 1.0);
  }
  const double span = std::max(hi - lo, 1e-9);
  p.y_limits(std::max(0.0, lo - 0.05 * span), hi + 0.3 * span);
  p.title(title).subtitle(sub).x_label("generation").y_label(share ? "hypervolume / true-front hypervolume" : "hypervolume");
  return p;
}

g::RLayout plot_bayesian_optimization(const std::function<std::array<double, 2>(double)>& posterior, const std::function<double(double)>& acquisition,
                                      const std::vector<double>& xo, const std::vector<double>& yo, const BayesianOptimizationPlotOptions& o) {
  if (xo.empty() || xo.size() != yo.size()) throw std::invalid_argument("plot_bayesian_optimization: one value per observed point");
  if (!(o.x_range[1] > o.x_range[0]) || o.grid < 2) throw std::invalid_argument("plot_bayesian_optimization: empty interval or grid");
  if (!(o.band_sd > 0)) throw std::invalid_argument("plot_bayesian_optimization: band_sd must be positive");
  std::vector<double> x, mu, lo, hi, acq, truth;
  for (std::size_t i = 0; i < o.grid; ++i) {
    const double xi = o.x_range[0] + (o.x_range[1] - o.x_range[0]) * double(i) / double(o.grid - 1);
    const auto [m, sd] = posterior(xi);
    const double a = acquisition(xi);
    if (!std::isfinite(m) || !std::isfinite(sd) || sd < 0 || !std::isfinite(a))
      throw std::invalid_argument("plot_bayesian_optimization: non-finite posterior or acquisition");
    x.push_back(xi), mu.push_back(m), lo.push_back(m - o.band_sd * sd), hi.push_back(m + o.band_sd * sd), acq.push_back(a);
    if (o.truth) truth.push_back(o.truth(xi));
  }
  double next = o.next;
  if (!std::isfinite(next)) next = x[std::size_t(std::ranges::max_element(acq) - acq.begin())];
  const std::size_t b = std::size_t(std::ranges::min_element(yo) - yo.begin());
  const g::RGBA blue{37, 99, 235}, red{220, 38, 38}, grey{148, 163, 184}, ink{17, 24, 39};
  double ylo = o.y_range[0], yhi = o.y_range[1];
  if (!std::isfinite(ylo) || !std::isfinite(yhi)) {
    ylo = std::min(*std::ranges::min_element(lo), *std::ranges::min_element(yo));
    yhi = std::max(*std::ranges::max_element(hi), *std::ranges::max_element(yo));
    for (double t : truth) ylo = std::min(ylo, t), yhi = std::max(yhi, t);
    const double span = std::max(yhi - ylo, 1e-9);
    ylo -= 0.05 * span, yhi += 0.3 * span;
  }
  // The band is clamped to the panel (plots do not clip).
  std::vector<double> clo(lo), chi(hi);
  for (auto& v : clo) v = std::clamp(v, ylo, yhi);
  for (auto& v : chi) v = std::clamp(v, ylo, yhi);
  auto top = g::RPlot::create();
  top.ribbon(x, clo, chi, g::RGBA{191, 208, 249});
  if (o.truth) top.lines(x, truth, "f", ink, 1.5);
  top.lines(x, mu, std::format("surrogate mean ± {} sd", g::format_value(o.band_sd, 2)), blue, 2.0);
  top.points(xo, yo, "evaluations", red, 5.0);
  top.lines({next, next}, {ylo, yhi}, "next query", grey, 1.5);
  top.x_limits(o.x_range[0], o.x_range[1]).y_limits(ylo, yhi).title(o.title).x_label("x").y_label("f(x)");
  top.subtitle(std::format("{} evaluations; best {} at x = {}; next query x = {}", xo.size(), compact(yo[b]), compact(xo[b]), compact(next)));
  const double amax = std::max(*std::ranges::max_element(acq), 1e-300), amin = std::min(0.0, *std::ranges::min_element(acq));
  auto bottom = g::RPlot::create();
  bottom.lines(x, acq, "", red, 2.0).lines({next, next}, {amin, 1.1 * amax}, "", grey, 1.5);
  bottom.x_limits(o.x_range[0], o.x_range[1]).y_limits(amin, 1.1 * amax).title(o.acquisition_name).x_label("x").y_label("acquisition");
  // Acquisition at the next query, by linear interpolation on the grid.
  const double t = (next - o.x_range[0]) / (o.x_range[1] - o.x_range[0]) * double(o.grid - 1);
  const std::size_t i0 = std::min<std::size_t>(o.grid - 2, std::size_t(std::clamp(t, 0.0, double(o.grid - 1))));
  const double an = acq[i0] + (acq[i0 + 1] - acq[i0]) * (std::clamp(t, 0.0, double(o.grid - 1)) - double(i0));
  bottom.subtitle(std::format("maximum {} at x = {}; at the next query {}", compact(*std::ranges::max_element(acq)),
                              compact(x[std::size_t(std::ranges::max_element(acq) - acq.begin())]), compact(an)));
  auto layout = g::RLayout::create(2, 1);
  layout.add(top).add(bottom).size(760, 760).fit_panels();
  return layout;
}

g::RPlot plot_feasible_region(const std::vector<std::function<double(double, double)>>& ineq, const FeasibleRegionOptions& o) {
  if (ineq.empty() && o.equalities.empty()) throw std::invalid_argument("plot_feasible_region: no constraints");
  if (!(o.x_range[1] > o.x_range[0]) || !(o.y_range[1] > o.y_range[0]) || o.grid < 2)
    throw std::invalid_argument("plot_feasible_region: empty window or grid");
  for (const auto& path : o.paths)
    if (path.points.empty()) throw std::invalid_argument("plot_feasible_region: empty path");
  for (const auto& c : o.central_path)
    if (!(c.mu > 0)) throw std::invalid_argument("plot_feasible_region: central-path weights must be positive");
  std::vector<double> xs(o.grid), ys(o.grid);
  for (std::size_t i = 0; i < o.grid; ++i) {
    xs[i] = o.x_range[0] + (o.x_range[1] - o.x_range[0]) * double(i) / double(o.grid - 1);
    ys[i] = o.y_range[0] + (o.y_range[1] - o.y_range[0]) * double(i) / double(o.grid - 1);
  }
  auto p = g::RPlot::create();
  if (o.objective) shade_objective(p, o.objective, o.x_range, o.y_range, std::min<std::size_t>(o.grid, 80), 12, o.log_shading, "plot_feasible_region");
  // Infeasible cells covered in opaque grey, boundaries as zero contours (contour() indexes z[y][x]).
  std::vector<std::vector<double>> mask(o.grid, std::vector<double>(o.grid, NAN));
  std::size_t feasible = 0;
  std::vector<std::vector<std::vector<double>>> cz(ineq.size(), std::vector<std::vector<double>>(o.grid, std::vector<double>(o.grid)));
  for (std::size_t i = 0; i < o.grid; ++i)
    for (std::size_t j = 0; j < o.grid; ++j) {
      bool ok = true;
      for (std::size_t k = 0; k < ineq.size(); ++k) {
        cz[k][j][i] = ineq[k](xs[i], ys[j]);
        ok = ok && cz[k][j][i] <= 0;
      }
      if (ok) ++feasible;
      else mask[i][j] = 1;
    }
  if (feasible < o.grid * o.grid) p.image(xs, ys, mask, {g::RGBA{203, 213, 225}}, 1, 1);
  for (std::size_t k = 0; k < ineq.size(); ++k) p.contour(xs, ys, cz[k], 0.0, g::RGBA{15, 23, 42}, 2.0);
  for (const auto& h : o.equalities) {
    std::vector<std::vector<double>> hz(o.grid, std::vector<double>(o.grid));
    for (std::size_t i = 0; i < o.grid; ++i)
      for (std::size_t j = 0; j < o.grid; ++j) hz[j][i] = h(xs[i], ys[j]);
    p.contour(xs, ys, hz, 0.0, g::RGBA{15, 23, 42}, 2.4);
  }
  std::string sub = ineq.empty() ? std::string("equality constraints only")
                                 : std::format("{}% of the window feasible", g::format_value(100.0 * double(feasible) / double(o.grid * o.grid), 1));
  // Central path: dashed (every other segment), with μ labels at the ends and at each decade.
  if (!o.central_path.empty()) {
    auto cp = o.central_path;
    std::ranges::sort(cp, std::greater{}, &CentralPathPoint::mu);
    const g::RGBA cpc{255, 255, 255}, ink{15, 23, 42};
    const auto inside = [&](const std::array<double, 2>& q) {
      return q[0] >= o.x_range[0] && q[0] <= o.x_range[1] && q[1] >= o.y_range[0] && q[1] <= o.y_range[1];
    };
    bool named = false;
    for (std::size_t i = 0; i + 1 < cp.size(); i += 2)
      if (inside(cp[i].point) && inside(cp[i + 1].point)) {
        p.lines({cp[i].point[0], cp[i + 1].point[0]}, {cp[i].point[1], cp[i + 1].point[1]}, named ? "" : "central path (dashed)", ink, 4.0);
        p.lines({cp[i].point[0], cp[i + 1].point[0]}, {cp[i].point[1], cp[i + 1].point[1]}, "", cpc, 2.2);
        named = true;
      }
    // μ labels at exact powers of ten (or, when none are given, at the first point of each decade),
    // skipping any within 6% of the window of the previous label.
    const bool exact = std::ranges::any_of(cp, [](const CentralPathPoint& c) { return std::abs(std::log10(c.mu) - std::round(std::log10(c.mu))) < 1e-9; });
    double last_decade = INFINITY, lx = INFINITY, ly = INFINITY;
    const double wx = o.x_range[1] - o.x_range[0], wy = o.y_range[1] - o.y_range[0];
    for (std::size_t i = 0; i < cp.size(); ++i) {
      const double l = std::log10(cp[i].mu), d = std::floor(l + 1e-9);
      if (!inside(cp[i].point)) continue;
      if (exact ? std::abs(l - std::round(l)) >= 1e-9 : !(d < last_decade)) continue;
      last_decade = d;
      if (std::hypot((cp[i].point[0] - lx) / wx, (cp[i].point[1] - ly) / wy) < 0.06) continue;
      p.points({cp[i].point[0]}, {cp[i].point[1]}, "", ink, 5.0).points({cp[i].point[0]}, {cp[i].point[1]}, "", cpc, 3.2);
      p.text(cp[i].point[0] + 0.015 * wx, cp[i].point[1] + 0.012 * wy, "μ = " + compact(cp[i].mu), o.objective ? cpc : ink, 12, 0.0);
      lx = cp[i].point[0], ly = cp[i].point[1];
    }
  }
  const auto worst = [&](const OptimizerPath& path) {
    double v = 0;
    for (const auto& q : path.points)
      for (const auto& c : ineq) v = std::max(v, c(q[0], q[1]));
    return std::format("{}: {} points, largest violation {}", path.name, path.points.size(), compact(v));
  };
  const std::size_t clamped = draw_paths(p, o.paths, o.x_range, o.y_range, worst, sub);
  if (std::isfinite(o.optimum[0]) && std::isfinite(o.optimum[1])) {
    const double dx = 0.025 * (o.x_range[1] - o.x_range[0]), dy = 0.025 * (o.y_range[1] - o.y_range[0]);
    p.lines({o.optimum[0] - dx, o.optimum[0] + dx}, {o.optimum[1], o.optimum[1]}, "", g::RGBA{220, 38, 38}, 2.6);
    p.lines({o.optimum[0], o.optimum[0]}, {o.optimum[1] - dy, o.optimum[1] + dy}, "", g::RGBA{220, 38, 38}, 2.6);
  }
  if (clamped) sub += std::format("; {} point(s) outside the window drawn at its edge", clamped);
  const double span = o.y_range[1] - o.y_range[0];
  const std::size_t entries = o.paths.size() + (o.central_path.empty() ? 0 : 1);
  p.x_limits(o.x_range[0], o.x_range[1]).y_limits(o.y_range[0], o.y_range[1] + (entries ? 0.06 * span + 0.07 * span * double(entries) : 0.0));
  p.title(o.title).subtitle(sub).x_label("x1").y_label("x2");
  return p;
}

ConstraintTrace constraint_trace(const OptimizationRun& run, const std::string& name, const std::function<double(const std::vector<double>&)>& violation,
                                 ArbitraryFunction* objective, const std::string& kind) {
  const auto r = run.trace.requests();
  ConstraintTrace t{.name = name};
  for (std::size_t i = 0; i < r.nrows(); ++i) {
    if (r.string_at("kind", i) != kind) continue;
    std::vector<double> x;
    for (std::size_t j = 0; r.has_column("x" + std::to_string(j)); ++j) x.push_back(r.double_at("x" + std::to_string(j), i));
    t.violation.push_back(violation(x));
    if (objective) t.objective.push_back(objective->evaluate(x));
  }
  return t;
}

g::RLayout plot_constraint_progress(const std::vector<ConstraintTrace>& traces, double optimum, const std::string& title) {
  if (traces.empty()) throw std::invalid_argument("plot_constraint_progress: no traces");
  bool objectives = false;
  for (const auto& t : traces) {
    if (t.violation.empty()) throw std::invalid_argument("plot_constraint_progress: empty trace");
    for (double v : t.violation)
      if (!std::isfinite(v) || v < 0) throw std::invalid_argument("plot_constraint_progress: violations must be finite and non-negative");
    if (!t.objective.empty() && t.objective.size() != t.violation.size())
      throw std::invalid_argument("plot_constraint_progress: one objective per violation");
    objectives = objectives || !t.objective.empty();
  }
  auto v = g::RPlot::create();
  double lo = INFINITY, hi = -INFINITY;
  std::string sub;
  for (std::size_t k = 0; k < traces.size(); ++k) {
    std::vector<double> x, y;
    for (std::size_t i = 0; i < traces[k].violation.size(); ++i) {
      x.push_back(double(i + 1)), y.push_back(std::log10(std::max(traces[k].violation[i], kFloor)));
      lo = std::min(lo, y.back()), hi = std::max(hi, y.back());
    }
    v.lines(x, y, traces[k].name, g::class_color(k), 1.8);
    sub += std::format("{}{} {}", sub.empty() ? "final: " : ", ", traces[k].name, compact(traces[k].violation.back()));
  }
  const auto t = thinned_log_ticks(lo, std::max(hi, lo + 1e-9));
  v.y_ticks(t.positions, t.labels).y_limits(lo - 0.05 * std::max(hi - lo, 1.0), hi + 0.3 * std::max(hi - lo, 1.0));
  v.title("Constraint violation").subtitle(sub).x_label("iteration").y_label("violation (log scale, floor 1e-16)");
  auto layout = g::RLayout::create(1, objectives ? 2 : 1);
  layout.add(v);
  if (objectives) {
    auto f = g::RPlot::create();
    double flo = INFINITY, fhi = -INFINITY;
    std::string fsub;
    std::size_t longest = 0;
    for (std::size_t k = 0; k < traces.size(); ++k) {
      if (traces[k].objective.empty()) continue;
      std::vector<double> x;
      for (std::size_t i = 0; i < traces[k].objective.size(); ++i) x.push_back(double(i + 1));
      for (double y : traces[k].objective) flo = std::min(flo, y), fhi = std::max(fhi, y);
      longest = std::max(longest, x.size());
      f.lines(x, traces[k].objective, traces[k].name, g::class_color(k), 1.8);
      fsub += std::format("{}{} {}", fsub.empty() ? "final: " : ", ", traces[k].name, compact(traces[k].objective.back()));
    }
    if (std::isfinite(optimum)) {
      for (std::size_t i = 1; i < longest; i += 4)
        f.lines({double(i), std::min(double(i) + 2, double(longest))}, {optimum, optimum}, i == 1 ? "constrained optimum" : "", g::RGBA{100, 116, 139}, 1.4);
      flo = std::min(flo, optimum), fhi = std::max(fhi, optimum);
      fsub += "; optimum " + compact(optimum);
    }
    const double span = std::max(fhi - flo, 1e-9);
    f.y_limits(flo - 0.05 * span, fhi + 0.35 * span).title("Objective").subtitle(fsub).x_label("iteration").y_label("objective");
    layout.add(f);
  }
  layout.title(title).size(objectives ? 1150 : 700, 460).fit_panels();
  return layout;
}

std::vector<StepRecord> step_records(const OptimizationRun& run) {
  const auto r = run.trace.requests();
  std::vector<double> cur;
  double cv = NAN;
  std::vector<StepRecord> out;
  for (std::size_t i = 0; i < r.nrows(); ++i) {
    if (r.string_at("kind", i) != "value") continue;
    std::vector<double> x;
    for (std::size_t j = 0; r.has_column("x" + std::to_string(j)); ++j) x.push_back(r.double_at("x" + std::to_string(j), i));
    const double v = r.double_at("value", i);
    if (cur.empty()) {
      cur = x, cv = v;
      continue;
    }
    double d = 0;
    for (std::size_t j = 0; j < x.size(); ++j) d += (x[j] - cur[j]) * (x[j] - cur[j]);
    if (d == 0) continue;
    const bool ok = v < cv;
    out.push_back({std::sqrt(d), ok});
    if (ok) cur = std::move(x), cv = v;
  }
  if (cur.empty()) throw std::invalid_argument("step_records: the run has no value request");
  return out;
}

g::RLayout plot_step_sizes(const std::vector<StepRecord>& steps, std::size_t window, const std::string& title) {
  if (steps.empty()) throw std::invalid_argument("plot_step_sizes: no steps");
  if (window == 0) throw std::invalid_argument("plot_step_sizes: window must be positive");
  std::vector<double> ax, ay, rx, ry, radx, rady, rhox, rhoy, acc;
  std::vector<double> accepted_len;
  double lo = INFINITY, hi = -INFINITY;
  for (std::size_t i = 0; i < steps.size(); ++i) {
    const auto& s = steps[i];
    if (!(s.length > 0) || !std::isfinite(s.length)) throw std::invalid_argument("plot_step_sizes: lengths must be positive and finite");
    const double y = std::log10(s.length);
    (s.accepted ? ax : rx).push_back(double(i + 1));
    (s.accepted ? ay : ry).push_back(y);
    if (s.accepted) accepted_len.push_back(s.length);
    lo = std::min(lo, y), hi = std::max(hi, y);
    if (std::isfinite(s.radius) && s.radius > 0) {
      radx.push_back(double(i + 1)), rady.push_back(std::log10(s.radius));
      lo = std::min(lo, rady.back()), hi = std::max(hi, rady.back());
    }
    if (std::isfinite(s.ratio)) rhox.push_back(double(i + 1)), rhoy.push_back(s.ratio);
    acc.push_back(s.accepted ? 1.0 : 0.0);
  }
  auto left = g::RPlot::create();
  if (!radx.empty()) left.lines(radx, rady, "radius", g::RGBA{100, 116, 139}, 1.6);
  if (!rx.empty()) left.points(rx, ry, "rejected", g::class_color(1), 3.2);
  if (!ax.empty()) left.points(ax, ay, "accepted", g::class_color(2), 3.2);
  const auto t = thinned_log_ticks(lo, std::max(hi, lo + 1e-9));
  left.y_ticks(t.positions, t.labels).y_limits(lo - 0.05 * std::max(hi - lo, 1.0), hi + 0.3 * std::max(hi - lo, 1.0));
  std::ranges::sort(accepted_len);
  left.title("Step lengths").x_label("iteration").y_label("step length (log scale)");
  left.subtitle(std::format("{} of {} steps accepted{}", ax.size(), steps.size(),
                            accepted_len.empty() ? std::string() : "; median accepted length " + compact(accepted_len[accepted_len.size() / 2])));
  auto right = g::RPlot::create();
  if (!rhox.empty()) {
    right.points(rhox, rhoy, "", g::class_color(0), 3.0);
    for (double th : {0.25, 0.75}) right.lines({1, double(steps.size())}, {th, th}, "", g::RGBA{100, 116, 139}, 1.2);
    right.title("Actual / predicted reduction").x_label("iteration").y_label("ratio ρ (lines at 0.25 and 0.75)");
    const auto good = std::ranges::count_if(rhoy, [](double r) { return r > 0.75; }), bad = std::ranges::count_if(rhoy, [](double r) { return r < 0.25; });
    right.subtitle(std::format("ρ > 0.75 in {}, ρ < 0.25 in {} of {}", good, bad, rhoy.size()));
  } else {
    const std::size_t w = std::min(window, steps.size());
    const auto rate = g::moving_average(acc, w);
    std::vector<double> x(steps.size());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = double(i + 1);
    right.lines(x, rate, "", g::class_color(0), 2.0).y_limits(-0.02, 1.05);
    right.title("Acceptance rate").x_label("iteration").y_label(std::format("share accepted (trailing {}-step mean)", w));
    right.subtitle(std::format("overall {}%; last {} steps {}%", g::format_value(100.0 * double(ax.size()) / double(steps.size()), 1), w,
                               g::format_value(100.0 * rate.back(), 1)));
  }
  auto layout = g::RLayout::create(1, 2);
  layout.add(left).add(right).title(title).size(1150, 460).fit_panels();
  return layout;
}

g::RLayout plot_annealing(const AnnealingHistory& h, std::size_t window, const std::string& title) {
  const std::size_t n = h.temperature.size();
  if (n == 0 || h.accepted.size() != n || h.current_value.size() != n || h.best_value.size() != n)
    throw std::invalid_argument("plot_annealing: empty or inconsistent history");
  if (window == 0) throw std::invalid_argument("plot_annealing: window must be positive");
  std::vector<double> x(n), lt(n), acc(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!(h.temperature[i] > 0)) throw std::invalid_argument("plot_annealing: temperatures must be positive");
    x[i] = double(i + 1), lt[i] = std::log10(h.temperature[i]), acc[i] = h.accepted[i] ? 1.0 : 0.0;
  }
  const std::size_t w = std::min(window, n);
  const auto rate = g::moving_average(acc, w);
  // Long runs: draw at most ~1500 points per curve.
  const std::size_t stride = (n + 1499) / 1500;
  const auto thin = [&](const std::vector<double>& v) {
    std::vector<double> out;
    for (std::size_t i = 0; i < n; ++i)
      if (i % stride == 0 || i + 1 == n) out.push_back(v[i]);
    return out;
  };
  const auto tx = thin(x);
  auto temp = g::RPlot::create();
  temp.lines(tx, thin(lt), "", g::class_color(4), 2.0);
  const auto [tlo, thi] = std::ranges::minmax(lt);
  const auto tt = thinned_log_ticks(tlo, std::max(thi, tlo + 1e-9));
  temp.y_ticks(tt.positions, tt.labels).title("Temperature").x_label("iteration").y_label("temperature (log scale)");
  temp.subtitle(std::format("{} → {}", compact(h.temperature.front()), compact(h.temperature.back())));
  auto ar = g::RPlot::create();
  ar.lines(tx, thin(rate), "", g::class_color(0), 2.0).y_limits(-0.02, 1.05);
  double first = 0;
  for (std::size_t i = 0; i < w; ++i) first += acc[i] / double(w);
  ar.title("Acceptance rate").x_label("iteration").y_label(std::format("share accepted (trailing {}-iteration mean)", w));
  ar.subtitle(std::format("first {}: {}%; last {}: {}%; overall {}%", w, g::format_value(100 * first, 1), w, g::format_value(100 * rate.back(), 1),
                          g::format_value(100 * std::accumulate(acc.begin(), acc.end(), 0.0) / double(n), 1)));
  auto val = g::RPlot::create();
  val.lines(tx, thin(h.current_value), "current", g::RGBA{148, 163, 184}, 1.0).lines(tx, thin(h.best_value), "best so far", g::class_color(1), 2.0);
  const auto [vlo, vhi] = std::ranges::minmax(h.current_value);
  val.y_limits(vlo - 0.05 * std::max(vhi - vlo, 1e-9), vhi + 0.3 * std::max(vhi - vlo, 1e-9));
  val.title("Objective").x_label("iteration").y_label("objective")
      .subtitle(std::format("final current {}, best {}", compact(h.current_value.back()), compact(h.best_value.back())));
  auto layout = g::RLayout::create(1, 3);
  layout.add(temp).add(ar).add(val).title(title).size(1400, 440).fit_panels();
  return layout;
}

g::RLayout plot_tempering(const TemperingHistory& h, const std::vector<std::size_t>& walkers, const std::string& title) {
  const std::size_t R = h.temperatures.size(), S = h.accepted.size();
  if (R < 2 || S == 0 || h.value.size() != S || h.replica.size() != S || h.best_value.size() != S)
    throw std::invalid_argument("plot_tempering: empty or inconsistent history");
  for (std::size_t s = 0; s < S; ++s)
    if (h.accepted[s].size() != R || h.value[s].size() != R || h.replica[s].size() != R)
      throw std::invalid_argument("plot_tempering: one entry per slot per sweep");
  // 1. Proposal acceptance per slot against temperature.
  std::vector<double> lx(R), rate(R, 0);
  for (std::size_t k = 0; k < R; ++k) {
    lx[k] = std::log10(h.temperatures[k]);
    for (std::size_t s = 0; s < S; ++s) rate[k] += h.accepted[s][k] / double(S);
  }
  auto pa = g::RPlot::create();
  pa.lines(lx, rate, "", g::class_color(0), 1.6).points(lx, rate, "", g::class_color(0), 4.0).y_limits(-0.02, 1.05);
  const auto lt = thinned_log_ticks(std::ranges::min(lx), std::ranges::max(lx));
  pa.x_ticks(lt.positions, lt.labels).title("Proposal acceptance by temperature").x_label("slot temperature (log scale)").y_label("share accepted");
  pa.subtitle(std::format("hottest {}%, coldest {}%", g::format_value(100 * rate.front(), 1), g::format_value(100 * rate.back(), 1)));
  // 2. Exchange acceptance per adjacent pair.
  std::vector<double> px(R - 1), tried(R - 1, 0), took(R - 1, 0), mean_p(R - 1, 0);
  for (const auto& sw : h.swaps) {
    if (sw.slot + 1 >= R) throw std::invalid_argument("plot_tempering: swap slot out of range");
    tried[sw.slot] += 1, took[sw.slot] += sw.accepted, mean_p[sw.slot] += sw.probability;
  }
  std::vector<double> share(R - 1, 0);
  std::vector<std::string> pair_names;
  for (std::size_t k = 0; k + 1 < R; ++k) {
    px[k] = double(k);
    share[k] = tried[k] > 0 ? took[k] / tried[k] : 0;
    pair_names.push_back(std::format("{}–{}", k, k + 1));
  }
  auto ex = g::RPlot::create();
  ex.bars(px, share, "", g::class_color(2), 0.7).y_limits(0, 1.05).x_ticks(px, pair_names);
  const auto [smin, smax] = std::ranges::minmax(share);
  ex.title("Exchange acceptance by slot pair").x_label("slots (0 is hottest)").y_label("share of attempts accepted");
  ex.subtitle(std::format("{} attempts; per pair {}% to {}%", h.swaps.size(), g::format_value(100 * smin, 1), g::format_value(100 * smax, 1)));
  // 3. Slot occupied by chosen walkers.
  auto ws = walkers;
  if (ws.empty()) {
    const std::size_t m = std::min<std::size_t>(4, R);
    for (std::size_t i = 0; i < m; ++i) ws.push_back(i * (R - 1) / std::max<std::size_t>(m - 1, 1));
  }
  auto tr = g::RPlot::create();
  std::size_t round_trips = 0;
  for (std::size_t w = 0; w < R; ++w) {
    // Round trips: hottest slot → coldest slot → hottest slot.
    int stage = 0;
    for (std::size_t s = 0; s < S; ++s) {
      const auto slot = std::size_t(std::ranges::find(h.replica[s], w) - h.replica[s].begin());
      if (stage == 0 && slot == 0) stage = 1;
      else if (stage == 1 && slot == R - 1) stage = 2;
      else if (stage == 2 && slot == 0) ++round_trips, stage = 1;
    }
  }
  const std::size_t stride = (S + 1499) / 1500;
  for (std::size_t k = 0; k < ws.size(); ++k) {
    if (ws[k] >= R) throw std::invalid_argument("plot_tempering: unknown walker");
    std::vector<double> x, y;
    for (std::size_t s = 0; s < S; s += stride) {
      x.push_back(double(s + 1));
      y.push_back(double(std::ranges::find(h.replica[s], ws[k]) - h.replica[s].begin()));
    }
    tr.lines(x, y, std::format("walker {}", ws[k]), g::class_color(k), 1.4);
  }
  tr.y_limits(-0.5, double(R - 1) + 0.3 * double(R)).title("Walkers moving through the ladder").x_label("sweep").y_label("slot (0 hottest)");
  tr.subtitle(std::format("{} hot→cold→hot round trip{} by all {} walkers", round_trips, round_trips == 1 ? "" : "s", R));
  // 4. Coldest slot's objective and best so far.
  std::vector<double> x, cold;
  for (std::size_t s = 0; s < S; s += stride) x.push_back(double(s + 1)), cold.push_back(h.value[s][R - 1]);
  std::vector<double> best;
  for (std::size_t s = 0; s < S; s += stride) best.push_back(h.best_value[s]);
  auto cv = g::RPlot::create();
  cv.lines(x, cold, "coldest slot", g::RGBA{148, 163, 184}, 1.2).lines(x, best, "best so far", g::class_color(1), 2.0);
  const auto [vlo, vhi] = std::ranges::minmax(cold);
  const double blo = std::min(vlo, std::ranges::min(best));
  cv.y_limits(blo - 0.05 * std::max(vhi - blo, 1e-9), vhi + 0.3 * std::max(vhi - blo, 1e-9));
  cv.title("Coldest slot").x_label("sweep").y_label("objective")
      .subtitle(std::format("final coldest {}, best {}", compact(h.value.back()[R - 1]), compact(h.best_value.back())));
  auto layout = g::RLayout::create(2, 2);
  layout.add(pa).add(ex).add(tr).add(cv).title(title).size(1200, 880).fit_panels();
  return layout;
}

namespace {
void check_permutation(const std::vector<std::size_t>& t, std::size_t n, const char* what) {
  if (t.size() != n) throw std::invalid_argument(std::string("plot_tour: ") + what + " must visit every city once");
  std::vector<char> seen(n, 0);
  for (auto c : t) {
    if (c >= n || seen[c]) throw std::invalid_argument(std::string("plot_tour: ") + what + " must visit every city once");
    seen[c] = 1;
  }
}
double tour_length(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::size_t>& t) {
  double d = 0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    const auto a = t[i], b = t[(i + 1) % t.size()];
    d += std::hypot(x[a] - x[b], y[a] - y[b]);
  }
  return d;
}
}  // namespace

g::RLayout plot_tour(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::size_t>& tour, const TourPlotOptions& o) {
  const std::size_t n = x.size();
  if (n < 3 || y.size() != n) throw std::invalid_argument("plot_tour: need at least three cities with matching coordinates");
  check_permutation(tour, n, "tour");
  if (!o.initial.empty()) check_permutation(o.initial, n, "initial tour");
  if (!o.history_x.empty() && o.history_x.size() != o.history.size()) throw std::invalid_argument("plot_tour: history_x and history differ in size");
  const auto closed = [&](const std::vector<std::size_t>& t, std::vector<double>& cx, std::vector<double>& cy) {
    for (std::size_t i = 0; i <= t.size(); ++i) cx.push_back(x[t[i % t.size()]]), cy.push_back(y[t[i % t.size()]]);
  };
  auto p = g::RPlot::create();
  const double len = tour_length(x, y, tour);
  std::string sub = std::format("{} cities; length {}", n, compact(len));
  if (!o.initial.empty()) {
    std::vector<double> ix, iy;
    closed(o.initial, ix, iy);
    p.lines(ix, iy, "start", g::RGBA{203, 213, 225}, 1.0);
    sub += std::format(" (start {})", compact(tour_length(x, y, o.initial)));
  }
  std::vector<double> tx, ty;
  closed(tour, tx, ty);
  p.lines(tx, ty, o.initial.empty() ? "" : "tour", g::class_color(0), 2.0).points(x, y, g::RGBA{17, 24, 39}, 4.0);
  const auto [xlo, xhi] = std::ranges::minmax(x);
  const auto [ylo, yhi] = std::ranges::minmax(y);
  const double sx = std::max(xhi - xlo, 1e-9), sy = std::max(yhi - ylo, 1e-9);
  if (o.label_cities && n <= 30)
    for (std::size_t i = 0; i < n; ++i) p.text(x[i] + 0.02 * sx, y[i] + 0.03 * sy, std::to_string(i), g::RGBA{71, 85, 105}, 10.0);
  p.x_limits(xlo - 0.05 * sx, xhi + 0.08 * sx).y_limits(ylo - 0.05 * sy, yhi + (o.initial.empty() ? 0.08 : 0.25) * sy);
  p.title("Tour").x_label("x").y_label("y").subtitle(sub);
  if (o.history.empty()) {
    auto layout = g::RLayout::create(1, 1);
    layout.add(p).title(o.title).size(620, 560).fit_panels();
    return layout;
  }
  std::vector<double> hx = o.history_x;
  if (hx.empty())
    for (std::size_t i = 0; i < o.history.size(); ++i) hx.push_back(double(i + 1));
  if (o.log_history_x) {
    for (double v : hx)
      if (!(v > 0)) throw std::invalid_argument("plot_tour: log_history_x needs positive history_x");
    for (auto& v : hx) v = std::log10(v);
  }
  auto h = g::RPlot::create();
  if (o.log_history_x) {
    const auto t = thinned_log_ticks(hx.front(), std::max(hx.back(), hx.front() + 1e-9));
    h.x_ticks(t.positions, t.labels);
  }
  h.lines(hx, o.history, "incumbent", g::class_color(1), 2.0).points(hx, o.history, g::class_color(1), 3.0);
  double lo = std::ranges::min(o.history), hi = std::ranges::max(o.history);
  std::string hs = std::format("final {}", compact(o.history.back()));
  if (std::isfinite(o.optimum)) {
    h.lines({hx.front(), hx.back()}, {o.optimum, o.optimum}, "optimum", g::RGBA{100, 116, 139}, 1.2);
    lo = std::min(lo, o.optimum);
    hs += std::format(" ({}% above the optimum {})", g::format_value(100 * (o.history.back() / o.optimum - 1), 2), compact(o.optimum));
  }
  h.y_limits(lo - 0.05 * std::max(hi - lo, 1e-9), hi + 0.25 * std::max(hi - lo, 1e-9));
  h.title("Incumbent length").x_label(o.log_history_x ? o.history_label + " (log scale)" : o.history_label).y_label("tour length").subtitle(hs);
  auto layout = g::RLayout::create(1, 2);
  layout.add(p).add(h).title(o.title).size(1200, 540).fit_panels();
  return layout;
}

g::RPlot plot_assignment(const std::vector<std::vector<double>>& cost, const std::vector<std::size_t>& assignment, const AssignmentPlotOptions& o) {
  const std::size_t n = cost.size();
  if (n == 0 || cost[0].empty()) throw std::invalid_argument("plot_assignment: empty cost matrix");
  const std::size_t m = cost[0].size();
  double lo = INFINITY, hi = -INFINITY;
  for (const auto& r : cost) {
    if (r.size() != m) throw std::invalid_argument("plot_assignment: ragged cost matrix");
    for (double v : r) {
      if (!std::isfinite(v)) throw std::invalid_argument("plot_assignment: costs must be finite");
      lo = std::min(lo, v), hi = std::max(hi, v);
    }
  }
  if (assignment.size() != n) throw std::invalid_argument("plot_assignment: one assignment entry per row");
  std::vector<char> used(m, 0);
  for (auto c : assignment)
    if (c < m) {
      if (used[c]) throw std::invalid_argument("plot_assignment: a column is assigned twice");
      used[c] = 1;
    }
  // Cell centres; image() needs at least two along each axis, so pad a single row/column with a blank.
  std::vector<double> xs, ys;
  for (std::size_t j = 0; j < std::max<std::size_t>(m, 2); ++j) xs.push_back(double(j));
  for (std::size_t i = 0; i < std::max<std::size_t>(n, 2); ++i) ys.push_back(double(i));
  std::vector<std::vector<double>> z(xs.size(), std::vector<double>(ys.size(), NAN));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < m; ++j) z[j][n - 1 - i + (n == 1)] = cost[i][j];  // row 0 at the top
  const std::size_t levels = 9;
  const auto scale = g::ColorScale::sequential(0, double(levels - 1));
  std::vector<g::RGBA> pal;
  for (std::size_t k = 0; k < levels; ++k) pal.push_back(scale(double(k)));  // darker is cheaper
  auto p = g::RPlot::create();
  p.image(xs, ys, z, pal, lo, hi > lo ? hi : lo + 1);
  const auto row_y = [&](std::size_t i) { return double(n - 1 - i + (n == 1)); };
  if (o.show_values && n * m <= 225)
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < m; ++j) {
        const double t = hi > lo ? (cost[i][j] - lo) / (hi - lo) : 0;
        p.text(double(j) - 0.18, row_y(i) - 0.08, compact(cost[i][j]), t < 0.5 ? g::RGBA{255, 255, 255} : g::RGBA{17, 24, 39}, 10.0);
      }
  double total = 0;
  std::size_t matched = 0, cheapest = 0;
  std::vector<double> x0, y0, x1, y1;
  for (std::size_t i = 0; i < n; ++i) {
    const auto c = assignment[i];
    if (c >= m) continue;
    ++matched, total += cost[i][c];
    cheapest += cost[i][c] <= std::ranges::min(cost[i]);
    const double l = double(c) - 0.45, r = double(c) + 0.45, b = row_y(i) - 0.45, t = row_y(i) + 0.45;
    x0.insert(x0.end(), {l, r, r, l}), y0.insert(y0.end(), {b, b, t, t});
    x1.insert(x1.end(), {r, r, l, l}), y1.insert(y1.end(), {b, t, t, b});
  }
  if (!x0.empty()) {
    p.segments(x0, y0, x1, y1, g::RGBA{255, 255, 255}, 4.0);
    p.segments(x0, y0, x1, y1, g::class_color(1), 2.2);
  }
  std::vector<std::string> cn, rn;
  std::vector<double> cx, ry;
  for (std::size_t j = 0; j < m; ++j) cx.push_back(double(j)), cn.push_back(j < o.column_names.size() ? o.column_names[j] : std::to_string(j));
  for (std::size_t i = 0; i < n; ++i) ry.push_back(row_y(i)), rn.push_back(i < o.row_names.size() ? o.row_names[i] : std::to_string(i));
  p.x_ticks(cx, cn).y_ticks(ry, rn).x_limits(-0.5, double(xs.size()) - 0.5).y_limits(-0.5, double(ys.size()) - 0.5);
  p.title(o.title).x_label("column (task)").y_label("row (worker)");
  p.subtitle(std::format("total cost {}; {} of {} rows matched; {} at their cheapest column", compact(total), matched, n, cheapest));
  p.size(std::min<int>(1000, 160 + 60 * int(m)), std::min<int>(900, 200 + 50 * int(n)));
  return p;
}

std::vector<std::vector<double>> performance_ratios(const std::vector<std::vector<double>>& costs) {
  if (costs.empty() || costs[0].empty()) throw std::invalid_argument("performance_ratios: need at least one problem and one solver");
  const std::size_t S = costs[0].size();
  std::vector<std::vector<double>> r(costs.size(), std::vector<double>(S, INFINITY));
  for (std::size_t p = 0; p < costs.size(); ++p) {
    if (costs[p].size() != S) throw std::invalid_argument("performance_ratios: ragged cost rows");
    double best = INFINITY;
    for (double c : costs[p])
      if (std::isfinite(c) && c > 0) best = std::min(best, c);
    if (!std::isfinite(best)) continue;
    for (std::size_t s = 0; s < S; ++s)
      if (std::isfinite(costs[p][s]) && costs[p][s] > 0) r[p][s] = costs[p][s] / best;
  }
  return r;
}

g::RPlot plot_performance_profile(const std::vector<std::string>& solvers, const std::vector<std::vector<double>>& costs, const PerformanceProfileOptions& o) {
  const auto r = performance_ratios(costs);
  const std::size_t S = solvers.size(), P = r.size();
  if (S != r[0].size()) throw std::invalid_argument("plot_performance_profile: one name per solver column");
  double top = 2;
  for (const auto& row : r)
    for (double v : row)
      if (std::isfinite(v)) top = std::max(top, v);
  if (std::isfinite(o.tau_max)) {
    if (!(o.tau_max > 1)) throw std::invalid_argument("plot_performance_profile: tau_max must exceed 1");
    top = o.tau_max;
  }
  const double xmax = std::log2(top) * 1.02;
  auto p = g::RPlot::create();
  std::string sub = "best / solved: ";
  for (std::size_t s = 0; s < S; ++s) {
    std::vector<double> ratios;
    for (std::size_t q = 0; q < P; ++q)
      if (std::isfinite(r[q][s])) ratios.push_back(r[q][s]);
    std::ranges::sort(ratios);
    // Step function: value at τ = share of ratios ≤ τ.
    std::vector<double> x{0}, y{0};
    std::size_t k = 0;
    while (k < ratios.size() && ratios[k] <= 1) ++k;
    y[0] = double(k) / double(P);
    const double at_one = y[0];
    while (k < ratios.size()) {
      const double t = ratios[k];
      while (k < ratios.size() && ratios[k] == t) ++k;
      const double lx = std::log2(t);
      if (lx > xmax) break;
      x.push_back(lx), y.push_back(double(k) / double(P));
    }
    x.push_back(xmax), y.push_back(y.back());
    p.steps(x, y, solvers[s], g::class_color(s), 2.2);
    sub += std::format("{}{} {}% / {}%", s ? ", " : "", solvers[s], g::format_value(100 * at_one, 1), g::format_value(100 * double(ratios.size()) / double(P), 1));
  }
  std::vector<double> tp;
  std::vector<std::string> tl;
  for (int e = 0; double(e) <= xmax; e += std::max(1, int(xmax / 8)))
    tp.push_back(e), tl.push_back(compact(std::pow(2.0, e)));
  p.x_ticks(tp, tl).x_limits(0, xmax).y_limits(0, 1.0 + 0.1 * double(S + 1));  // legend headroom
  p.y_ticks({0, 0.2, 0.4, 0.6, 0.8, 1}, {"0", "0.2", "0.4", "0.6", "0.8", "1"});
  p.title(o.title).subtitle(sub).x_label(std::format("τ: within this factor of the best {} (log2 scale)", o.cost_label))
      .y_label(std::format("share of the {} problems", P)).size(820, 520);
  return p;
}

g::RLayout plot_sensitivity(const std::function<double(const std::vector<double>&)>& f, const std::vector<double>& x, const SensitivityOptions& o) {
  const std::size_t d = x.size();
  if (d == 0) throw std::invalid_argument("plot_sensitivity: empty point");
  if (!o.half_widths.empty() && o.half_widths.size() != d) throw std::invalid_argument("plot_sensitivity: one half-width per coordinate");
  if (!o.names.empty() && o.names.size() != d) throw std::invalid_argument("plot_sensitivity: one name per coordinate");
  if (o.points < 5) throw std::invalid_argument("plot_sensitivity: need at least 5 points per slice");
  const double f0 = f(x);
  if (!std::isfinite(f0)) throw std::invalid_argument("plot_sensitivity: f(x) is not finite");
  const std::size_t cols = o.columns ? o.columns : std::min<std::size_t>(d, 3), rows = (d + cols - 1) / cols;
  auto layout = g::RLayout::create(rows, cols);
  for (std::size_t i = 0; i < d; ++i) {
    const double w = o.half_widths.empty() ? std::max(0.5 * std::abs(x[i]), 0.5) : o.half_widths[i];
    if (!(w > 0) || !std::isfinite(w)) throw std::invalid_argument("plot_sensitivity: half-widths must be positive");
    const auto at = [&](double t) {
      auto y = x;
      y[i] += t;
      return f(y);
    };
    std::vector<double> ts, vs;
    double low = f0, low_t = 0;
    for (std::size_t k = 0; k < o.points; ++k) {
      const double t = -w + 2 * w * double(k) / double(o.points - 1);
      const double v = at(t);
      ts.push_back(x[i] + t), vs.push_back(v);
      if (std::isfinite(v) && v < low) low = v, low_t = t;
    }
    const double h = w / 100, c = (at(h) - 2 * f0 + at(-h)) / (h * h);
    const std::string name = o.names.empty() ? "x" + std::to_string(i) : o.names[i];
    auto p = g::RPlot::create();
    double lo = INFINITY, hi = -INFINITY;
    for (double v : vs)
      if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    if (o.quadratic && std::isfinite(c)) {
      std::vector<double> qx, qy;
      for (std::size_t k = 0; k < ts.size(); ++k) {
        const double t = ts[k] - x[i], q = f0 + 0.5 * c * t * t;
        if (q >= lo - 0.05 * (hi - lo) && q <= hi + 0.05 * (hi - lo)) qx.push_back(ts[k]), qy.push_back(q);  // no clipping in the core: keep inside the window
      }
      if (qx.size() >= 2) p.lines(qx, qy, "quadratic", g::RGBA{148, 163, 184}, 1.6);
    }
    p.lines(ts, vs, "f along " + name, g::class_color(0), 2.2).points({x[i]}, {f0}, g::class_color(1), 6.0);
    const double span = std::max(hi - lo, 1e-12 * std::max(1.0, std::abs(f0)));
    p.y_limits(lo - 0.05 * span, hi + 0.35 * span).x_label(name).y_label("objective").title(name);
    std::string sub = std::format("curvature {}; rise {} at −{}, {} at +{}", compact(c), compact(vs.front() - f0), compact(w), compact(vs.back() - f0), compact(w));
    if (low < f0) sub += std::format("; lower value {} at {}", compact(low), compact(x[i] + low_t));
    p.subtitle(sub);
    layout.add(p);
  }
  layout.title(o.title).size(int(430 * cols), int(380 * rows + 60)).fit_panels();
  return layout;
}

}  // namespace datamunge::optim
