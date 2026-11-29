/// @file ode_plots.cpp
/// @brief Implementation of the ODE figures.

#include <datamunge/ode/ode_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::ode {

namespace g = graphics;

namespace {
std::string compact(double v) {
  const double a = std::abs(v);
  return a != 0 && (a < 1e-3 || a >= 1e6) ? std::format("{:.2e}", v) : g::format_value(v, 3);
}
void log_axis(g::RPlot& p, bool x, double lo, double hi) {
  const auto t = g::log10_ticks(std::pow(10.0, lo), std::pow(10.0, std::max(hi, lo + 1e-9)));
  std::size_t step = (t.positions.size() + 7) / 8;
  g::AxisTicks out;
  for (std::size_t i = 0; i < t.positions.size(); ++i)
    if (step <= 1 || std::abs(std::fmod(std::round(t.positions[i]), double(step))) < 0.5) out.positions.push_back(t.positions[i]), out.labels.push_back(t.labels[i]);
  if (out.positions.size() < 2) out = t;
  if (x) p.x_ticks(out.positions, out.labels);
  else p.y_ticks(out.positions, out.labels);
}
}  // namespace

g::RPlot plot_ode_solution(const ODESolution& s, const ODESolutionPlotOptions& o) {
  const std::size_t n = s.t.size();
  if (n < 2 || s.y.size() != n) throw std::invalid_argument("plot_ode_solution: need at least two samples");
  const std::size_t d = s.y[0].size();
  for (const auto& y : s.y)
    if (y.size() != d || d == 0) throw std::invalid_argument("plot_ode_solution: ragged states");
  if (!o.names.empty() && o.names.size() != d) throw std::invalid_argument("plot_ode_solution: one name per component");
  const auto name = [&](std::size_t i) { return o.names.empty() ? "y" + std::to_string(i) : o.names[i]; };
  auto p = g::RPlot::create();
  double lo = INFINITY, hi = -INFINITY, worst = -1, worst_t = 0;
  std::size_t worst_i = 0;
  std::vector<std::vector<double>> ex;
  if (o.exact) {
    ex.assign(d, std::vector<double>(n));
    for (std::size_t k = 0; k < n; ++k) {
      const auto e = o.exact(s.t[k]);
      if (e.size() != d) throw std::invalid_argument("plot_ode_solution: exact solution has the wrong dimension");
      for (std::size_t i = 0; i < d; ++i) {
        ex[i][k] = e[i];
        const double err = std::abs(e[i] - s.y[k][i]);
        if (err > worst) worst = err, worst_t = s.t[k], worst_i = i;
      }
    }
  }
  for (std::size_t i = 0; i < d; ++i) {
    std::vector<double> v(n);
    for (std::size_t k = 0; k < n; ++k) v[k] = s.y[k][i], lo = std::min(lo, v[k]), hi = std::max(hi, v[k]);
    if (o.exact) p.lines(s.t, ex[i], "", g::RGBA{148, 163, 184}, 4.0);
    p.lines(s.t, v, name(i), g::class_color(i), 1.8);
  }
  if (o.exact) p.lines({s.t[0]}, {ex[0][0]}, "exact", g::RGBA{148, 163, 184}, 4.0);
  p.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.3 * (hi - lo + 1e-12)).title(o.title).x_label("t").y_label("state");
  p.subtitle(o.exact ? std::format("{} samples; largest error {} ({} at t = {})", n, compact(worst), name(worst_i), compact(worst_t)) : std::format("{} samples", n));
  p.size(900, 480);
  return p;
}

g::RPlot plot_phase_portrait(RHS& rhs, const PhasePortraitOptions& o) {
  if (!(o.x_range[1] > o.x_range[0]) || !(o.y_range[1] > o.y_range[0])) throw std::invalid_argument("plot_phase_portrait: window must be increasing");
  if (o.arrows < 2) throw std::invalid_argument("plot_phase_portrait: need at least 2 arrows per side");
  const auto field = [&](double x, double y) {
    const auto v = rhs.evaluate(o.time, {x, y});
    if (v.size() != 2 || !std::isfinite(v[0]) || !std::isfinite(v[1])) throw std::invalid_argument("plot_phase_portrait: the field must be two-dimensional and finite");
    return v;
  };
  auto p = g::RPlot::create();
  // Nullclines on a fine grid; contour() takes z[y][x].
  const std::size_t G = 121;
  std::vector<double> gx(G), gy(G);
  for (std::size_t i = 0; i < G; ++i)
    gx[i] = o.x_range[0] + (o.x_range[1] - o.x_range[0]) * double(i) / double(G - 1), gy[i] = o.y_range[0] + (o.y_range[1] - o.y_range[0]) * double(i) / double(G - 1);
  std::vector<std::vector<double>> f0(G, std::vector<double>(G)), f1(G, std::vector<double>(G));
  for (std::size_t j = 0; j < G; ++j)
    for (std::size_t i = 0; i < G; ++i) {
      const auto v = field(gx[i], gy[j]);
      f0[j][i] = v[0], f1[j][i] = v[1];
    }
  // Cells where both components change sign; touching cells count as one candidate equilibrium.
  std::vector<std::vector<char>> both(G - 1, std::vector<char>(G - 1, 0));
  for (std::size_t j = 0; j + 1 < G; ++j)
    for (std::size_t i = 0; i + 1 < G; ++i) {
      const auto changes = [&](const std::vector<std::vector<double>>& z) {
        const double a = z[j][i], b = z[j][i + 1], c = z[j + 1][i], e = z[j + 1][i + 1];
        const double mn = std::min({a, b, c, e}), mx = std::max({a, b, c, e});
        return mn <= 0 && mx >= 0 && mx > mn;
      };
      both[j][i] = changes(f0) && changes(f1);
    }
  std::size_t crossings = 0;
  for (std::size_t j = 0; j + 1 < G; ++j)
    for (std::size_t i = 0; i + 1 < G; ++i) {
      if (!both[j][i]) continue;
      ++crossings;
      std::vector<std::pair<std::size_t, std::size_t>> stack{{j, i}};
      both[j][i] = 0;
      while (!stack.empty()) {
        const auto [a, b] = stack.back();
        stack.pop_back();
        for (int da = -1; da <= 1; ++da)
          for (int db = -1; db <= 1; ++db) {
            const auto na = std::ptrdiff_t(a) + da, nb = std::ptrdiff_t(b) + db;
            if (na < 0 || nb < 0 || na >= std::ptrdiff_t(G - 1) || nb >= std::ptrdiff_t(G - 1) || !both[na][nb]) continue;
            both[na][nb] = 0, stack.push_back({std::size_t(na), std::size_t(nb)});
          }
      }
    }
  const auto c0 = g::RGBA{217, 119, 6}, c1 = g::RGBA{124, 58, 237};
  if (o.nullclines) {
    p.contour(gx, gy, f0, 0.0, c0, 2.0).contour(gx, gy, f1, 0.0, c1, 2.0);
    p.lines({gx[0]}, {gy[0]}, std::format("{}' = 0", o.names[0]), c0, 2.0).lines({gx[0]}, {gy[0]}, std::format("{}' = 0", o.names[1]), c1, 2.0);
  }
  // Arrows of equal length; shade by speed (darker is faster).
  const std::size_t A = o.arrows;
  const double cell = std::min((o.x_range[1] - o.x_range[0]), (o.y_range[1] - o.y_range[0])) / double(A);
  double smin = INFINITY, smax = 0;
  std::vector<std::array<double, 5>> arrows;
  for (std::size_t j = 0; j < A; ++j)
    for (std::size_t i = 0; i < A; ++i) {
      const double x = o.x_range[0] + (o.x_range[1] - o.x_range[0]) * (double(i) + 0.5) / double(A);
      const double y = o.y_range[0] + (o.y_range[1] - o.y_range[0]) * (double(j) + 0.5) / double(A);
      const auto v = field(x, y);
      const double sp = std::hypot(v[0], v[1]);
      smin = std::min(smin, sp), smax = std::max(smax, sp);
      arrows.push_back({x, y, v[0], v[1], sp});
    }
  // Grid speeds include the arrow grid only; also check the fine grid for the range.
  for (std::size_t j = 0; j < G; ++j)
    for (std::size_t i = 0; i < G; ++i) {
      const double sp = std::hypot(f0[j][i], f1[j][i]);
      smin = std::min(smin, sp), smax = std::max(smax, sp);
    }
  for (const auto& a : arrows) {
    if (a[4] == 0) continue;
    const double t = smax > smin ? (a[4] - smin) / (smax - smin) : 1;
    const double shade = 0.35 + 0.65 * t;
    const auto c = g::RGBA{std::uint8_t(203 - 133 * shade), std::uint8_t(213 - 128 * shade), std::uint8_t(225 - 120 * shade)};
    const double L = 0.75 * cell / a[4];
    p.arrows({a[0] - 0.5 * a[2] * L}, {a[1] - 0.5 * a[3] * L}, {a[2] * L}, {a[3] * L}, 0.3, c, 1.3);
  }
  for (std::size_t k = 0; k < o.trajectories.size(); ++k) {
    const auto& tr = o.trajectories[k];
    if (tr.y.size() < 2 || tr.y[0].size() < 2) throw std::invalid_argument("plot_phase_portrait: trajectories need at least two two-dimensional states");
    std::vector<double> x, y;
    for (const auto& s : tr.y) x.push_back(std::clamp(s[0], o.x_range[0], o.x_range[1])), y.push_back(std::clamp(s[1], o.y_range[0], o.y_range[1]));
    p.lines(x, y, k == 0 ? "trajectories" : "", g::class_color(0), 2.0).points({x[0]}, {y[0]}, g::class_color(0), 4.0);
  }
  const double sy = o.y_range[1] - o.y_range[0];
  p.x_limits(o.x_range[0], o.x_range[1]).y_limits(o.y_range[0], o.y_range[1] + 0.25 * sy);
  p.title(o.title).x_label(o.names[0]).y_label(o.names[1]);
  p.subtitle(std::format("speed {} to {}; nullclines cross in {} place{}", compact(smin), compact(smax), crossings, crossings == 1 ? "" : "s"));
  p.size(720, 680);
  return p;
}

g::RLayout plot_step_history(const ODETrace& tr, const std::string& title) {
  if (tr.attempts.empty()) throw std::invalid_argument("plot_step_history: the trace has no attempts");
  std::vector<double> ax, ay, rx, ry, ex, ey;
  double lo = INFINITY, hi = -INFINITY;
  bool any_error = false;
  for (const auto& a : tr.attempts) {
    const double ls = std::log10(a.step);
    (a.accepted ? ax : rx).push_back(a.time_before), (a.accepted ? ay : ry).push_back(ls);
    lo = std::min(lo, ls), hi = std::max(hi, ls);
    if (a.kind == ODEAttemptKind::rk45_trial) {
      any_error = true;
      ex.push_back(a.time_before), ey.push_back(std::log10(std::clamp(a.error_norm, 1e-12, 1e12)));
    }
  }
  auto p = g::RPlot::create();
  if (!ax.empty()) p.lines(ax, ay, "", g::class_color(0), 1.0).points(ax, ay, "accepted", g::class_color(2), 3.0);
  if (!rx.empty()) p.points(rx, ry, "rejected", g::class_color(1), 4.0);
  log_axis(p, false, lo, hi);
  p.y_limits(lo - 0.1 * (hi - lo + 1e-9) - 0.05, hi + 0.4 * (hi - lo + 1e-9) + 0.05).title("Step size").x_label("t at the start of the step").y_label("step (log scale)");
  p.subtitle(std::format("{} accepted, {} rejected; steps {} to {}; {} callbacks", ax.size(), rx.size(), compact(std::pow(10.0, lo)), compact(std::pow(10.0, hi)),
                         tr.solution.function_evaluations));
  auto layout = g::RLayout::create(1, any_error ? 2 : 1);
  layout.add(p);
  if (any_error) {
    auto e = g::RPlot::create();
    const auto [elo, ehi] = std::ranges::minmax(ey);
    const double top = std::max(ehi, 0.0), bottom = std::min(elo, 0.0);
    e.lines({tr.start, tr.end}, {0, 0}, "accept if ≤ 1", g::RGBA{220, 38, 38}, 1.2).points(ex, ey, "", g::class_color(0), 3.0);
    log_axis(e, false, bottom, top);
    e.y_limits(bottom - 0.1 * (top - bottom + 1e-9), top + 0.4 * (top - bottom + 1e-9)).title("Scaled error estimate").x_label("t at the start of the step").y_label("error norm (log scale)");
    std::size_t near = 0;
    for (double v : ey) near += v > std::log10(0.1) && v <= 0;
    e.subtitle(std::format("{} of {} trials between 0.1 and 1", near, ey.size()));
    layout.add(e);
  }
  layout.title(title).size(any_error ? 1250 : 700, 460).fit_panels();
  return layout;
}

g::RPlot plot_work_precision(const std::vector<WorkPrecisionSeries>& series, const std::string& title) {
  if (series.empty()) throw std::invalid_argument("plot_work_precision: no series");
  auto p = g::RPlot::create();
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  std::string sub = "work to reach 1e-6: ";
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& s = series[k];
    if (s.work.empty() || s.work.size() != s.error.size()) throw std::invalid_argument("plot_work_precision: work and error must match");
    std::vector<std::pair<double, double>> pts;
    double reach = INFINITY;
    for (std::size_t i = 0; i < s.work.size(); ++i) {
      if (!(s.work[i] > 0) || !(s.error[i] > 0)) throw std::invalid_argument("plot_work_precision: values must be positive");
      pts.push_back({std::log10(s.work[i]), std::log10(s.error[i])});
      if (s.error[i] < 1e-6) reach = std::min(reach, s.work[i]);
    }
    std::ranges::sort(pts);
    std::vector<double> x, y;
    for (const auto& [a, b] : pts) x.push_back(a), y.push_back(b), xlo = std::min(xlo, a), xhi = std::max(xhi, a), ylo = std::min(ylo, b), yhi = std::max(yhi, b);
    p.lines(x, y, s.name, g::class_color(k), 2.0).points(x, y, g::class_color(k), 4.0);
    sub += std::format("{}{} {}", k ? ", " : "", s.name, std::isfinite(reach) ? compact(reach) : "never");
  }
  log_axis(p, true, xlo, xhi);
  log_axis(p, false, ylo, yhi);
  p.x_limits(xlo - 0.05 * (xhi - xlo + 1e-9), xhi + 0.05 * (xhi - xlo + 1e-9)).y_limits(ylo - 0.05 * (yhi - ylo + 1e-9), yhi + 0.35 * (yhi - ylo + 1e-9));
  p.title(title).subtitle(sub).x_label("work (log scale)").y_label("error (log scale)").size(820, 540);
  return p;
}

double observed_order(const std::vector<double>& h, const std::vector<double>& e) {
  if (h.size() < 2 || h.size() != e.size()) throw std::invalid_argument("observed_order: need at least two matching points");
  double mx = 0, my = 0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    if (!(h[i] > 0) || !(e[i] > 0)) throw std::invalid_argument("observed_order: values must be positive");
    mx += std::log(h[i]) / double(h.size()), my += std::log(e[i]) / double(h.size());
  }
  double sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < h.size(); ++i) {
    const double dx = std::log(h[i]) - mx;
    sxx += dx * dx, sxy += dx * (std::log(e[i]) - my);
  }
  if (!(sxx > 0)) throw std::invalid_argument("observed_order: step sizes must differ");
  return sxy / sxx;
}

g::RPlot plot_convergence_order(const std::vector<ConvergenceSeries>& series, const std::string& title) {
  if (series.empty()) throw std::invalid_argument("plot_convergence_order: no series");
  auto p = g::RPlot::create();
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  std::string sub = "fitted (expected) order: ";
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& s = series[k];
    const double q = observed_order(s.step, s.error);
    std::vector<std::pair<double, double>> pts;
    for (std::size_t i = 0; i < s.step.size(); ++i) pts.push_back({std::log10(s.step[i]), std::log10(s.error[i])});
    std::ranges::sort(pts);
    std::vector<double> x, y;
    for (const auto& [a, b] : pts) x.push_back(a), y.push_back(b), xlo = std::min(xlo, a), xhi = std::max(xhi, a), ylo = std::min(ylo, b), yhi = std::max(yhi, b);
    p.lines(x, y, std::format("{} (order {})", s.name, g::format_value(q, 2)), g::class_color(k), 2.0).points(x, y, g::class_color(k), 4.0);
    if (s.expected_order > 0) {
      // Reference slope through the finest point, offset down by half a decade.
      const double x0 = x.front(), y0 = y.front() - 0.5;
      const auto c = g::class_color(k);
      p.lines({x0, x.back()}, {y0, y0 + s.expected_order * (x.back() - x0)}, "", g::RGBA{c.r, c.g, c.b, 0.45}, 1.2);
      ylo = std::min(ylo, y0);
    }
    sub += std::format("{}{} {}", k ? ", " : "", s.name, g::format_value(q, 2));
    if (s.expected_order > 0) sub += std::format(" ({})", g::format_value(s.expected_order, 2));
  }
  log_axis(p, true, xlo, xhi);
  log_axis(p, false, ylo, yhi);
  p.x_limits(xlo - 0.05 * (xhi - xlo + 1e-9), xhi + 0.05 * (xhi - xlo + 1e-9)).y_limits(ylo - 0.05 * (yhi - ylo + 1e-9), yhi + 0.35 * (yhi - ylo + 1e-9));
  p.title(title).subtitle(sub).x_label("step size h (log scale)").y_label("error (log scale)").size(900, 560);
  return p;
}

std::function<std::complex<double>(std::complex<double>)> stability_function(StepMethod m) {
  using C = std::complex<double>;
  switch (m) {
    case StepMethod::Euler: return [](C z) { return 1.0 + z; };
    case StepMethod::Midpoint: return [](C z) { return 1.0 + z + z * z / 2.0; };
    case StepMethod::RK4: return [](C z) { return 1.0 + z + z * z / 2.0 + z * z * z / 6.0 + z * z * z * z / 24.0; };
    case StepMethod::RK45:
      return [](C z) {
        const C z2 = z * z, z3 = z2 * z, z4 = z3 * z, z5 = z4 * z, z6 = z5 * z;
        return 1.0 + z + z2 / 2.0 + z3 / 6.0 + z4 / 24.0 + z5 / 120.0 + z6 / 600.0;
      };
    default: throw std::invalid_argument("stability_function: only one-step methods have a stability function here");
  }
}

g::RPlot plot_stability_regions(const std::vector<StabilityFunction>& methods, std::array<double, 2> rr, std::array<double, 2> ir, std::size_t grid,
                                const std::string& title) {
  if (methods.empty()) throw std::invalid_argument("plot_stability_regions: no methods");
  if (!(rr[1] > rr[0]) || !(ir[1] > ir[0])) throw std::invalid_argument("plot_stability_regions: window must be increasing");
  if (grid < 20) throw std::invalid_argument("plot_stability_regions: need at least 20 samples per side");
  std::vector<double> xs(grid), ys(grid);
  for (std::size_t i = 0; i < grid; ++i)
    xs[i] = rr[0] + (rr[1] - rr[0]) * double(i) / double(grid - 1), ys[i] = ir[0] + (ir[1] - ir[0]) * double(i) / double(grid - 1);
  auto p = g::RPlot::create();
  std::string sub = "stable on [−a, 0] up to a = ";
  for (std::size_t k = 0; k < methods.size(); ++k) {
    const auto& R = methods[k].R;
    std::vector<std::vector<double>> z(grid, std::vector<double>(grid));  // z[y][x] for contour
    for (std::size_t j = 0; j < grid; ++j)
      for (std::size_t i = 0; i < grid; ++i) z[j][i] = std::abs(R({xs[i], ys[j]}));
    if (k == 0) {
      // Shade the first region: opaque cells (image takes z[x][y]).
      std::vector<std::vector<double>> in(grid, std::vector<double>(grid));
      for (std::size_t i = 0; i < grid; ++i)
        for (std::size_t j = 0; j < grid; ++j) in[i][j] = z[j][i] <= 1 ? 1 : 0;
      p.image(xs, ys, in, {g::RGBA{255, 255, 255, 0}, g::RGBA{219, 234, 254}}, 0, 1);  // outside fully transparent
    }
    p.contour(xs, ys, z, 1.0, g::class_color(k), 2.2);
    p.lines({xs[0]}, {ys[0]}, methods[k].name, g::class_color(k), 2.2);
    // Stability interval on the negative real axis: scan, then refine by bisection.
    double a = 0;
    const double dx = 1e-3;
    while (a < 100 && std::abs(R({-(a + dx), 0})) <= 1 + 1e-12) a += dx;
    double lo = a, hi = a + dx;
    for (int it = 0; it < 60; ++it) {
      const double mid = 0.5 * (lo + hi);
      (std::abs(R({-mid, 0})) <= 1 + 1e-12 ? lo : hi) = mid;
    }
    sub += std::format("{}{} {}", k ? ", " : "", compact(lo), methods[k].name);
  }
  p.lines({rr[0], rr[1]}, {0, 0}, "", g::RGBA{100, 116, 139}, 0.8).lines({0, 0}, {ir[0], ir[1]}, "", g::RGBA{100, 116, 139}, 0.8);
  p.x_limits(rr[0], rr[1]).y_limits(ir[0], ir[1] + 0.3 * (ir[1] - ir[0])).title(title).subtitle(sub).x_label("Re(hλ)").y_label("Im(hλ)").size(760, 640);
  return p;
}

}  // namespace datamunge::ode
