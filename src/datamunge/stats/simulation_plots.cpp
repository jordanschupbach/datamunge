/// @file simulation_plots.cpp
/// @brief Implementation of the Monte Carlo summary plots.

#include <datamunge/stats/simulation_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

namespace g = graphics;

namespace {
std::string compact(double v) { return std::format("{:.4g}", v); }
void check_finite(const std::vector<double>& v, const char* who) {
  for (double x : v)
    if (!std::isfinite(x)) throw std::invalid_argument(std::string(who) + ": values must be finite");
}
g::RGBA faded(g::RGBA c, double a) { return g::RGBA{c.r, c.g, c.b, a}; }
}  // namespace

RunningMean running_mean(const std::vector<double>& v) {
  if (v.empty()) throw std::invalid_argument("running_mean: no values");
  check_finite(v, "running_mean");
  RunningMean r;
  double mean = 0, m2 = 0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const double n = double(i + 1), d = v[i] - mean;
    mean += d / n;
    m2 += d * (v[i] - mean);
    r.n.push_back(n), r.mean.push_back(mean), r.se.push_back(i ? std::sqrt(m2 / (n - 1) / n) : 0.0);
  }
  return r;
}

g::RPlot plot_running_mean(const std::vector<SimulationSeries>& series, const RunningMeanPlotOptions& o) {
  if (series.empty()) throw std::invalid_argument("plot_running_mean: no series");
  if (!(o.z > 0)) throw std::invalid_argument("plot_running_mean: z must be positive");
  const std::size_t burn = std::max<std::size_t>(o.burn_in, 2);
  auto p = g::RPlot::create();
  std::string sub = o.truth ? "final ± se (truth in band): " : "final: ";
  double nmax = 0, lo = INFINITY, hi = -INFINITY;
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& s = series[k];
    if (s.values.size() < burn) throw std::invalid_argument("plot_running_mean: a series is shorter than the burn-in");
    const auto r = running_mean(s.values);
    const std::size_t n = r.n.size();
    nmax = std::max(nmax, double(n));
    // Thin to at most about 600 points, geometrically spaced on a log axis.
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < n;) {
      idx.push_back(i);
      const std::size_t step = o.log_x ? std::max<std::size_t>(1, std::size_t(double(i + 1) * 0.012)) : std::max<std::size_t>(1, n / 600);
      i += step;
    }
    if (idx.back() != n - 1) idx.push_back(n - 1);
    std::vector<double> x, m, bx, bl, bh;
    for (auto i : idx) {
      if (o.log_x && i + 1 < burn) continue;  // nothing is drawn left of the axis
      const double xi = o.log_x ? std::log10(r.n[i]) : r.n[i];
      x.push_back(xi), m.push_back(r.mean[i]);
      if (i + 1 >= burn) {
        bx.push_back(xi), bl.push_back(r.mean[i] - o.z * r.se[i]), bh.push_back(r.mean[i] + o.z * r.se[i]);
        lo = std::min(lo, bl.back()), hi = std::max(hi, bh.back());
      }
    }
    const auto c = g::class_color(k);
    p.ribbon(bx, bl, bh, faded(c, 0.18));
    p.line(x, m, s.name, c, 1.6);
    sub += std::format("{}{} {} ± {:.2g}", k ? ", " : "", s.name, compact(r.mean.back()), r.se.back());
    if (o.truth) {
      std::size_t in = 0;
      for (std::size_t i = burn - 1; i < n; ++i) in += std::abs(r.mean[i] - *o.truth) <= o.z * r.se[i];
      sub += std::format(" ({:.0f}%)", 100.0 * in / double(n - burn + 1));
    }
  }
  if (o.truth) {
    p.line({o.log_x ? std::log10(double(burn)) : 1.0, o.log_x ? std::log10(nmax) : nmax}, {*o.truth, *o.truth}, "truth", g::RGBA{17, 24, 39}, 1.2);
    lo = std::min(lo, *o.truth), hi = std::max(hi, *o.truth);
  }
  const double pad = std::max(hi - lo, 1e-12);
  p.y_limits(lo - 0.1 * pad, hi + 0.35 * pad);
  if (o.log_x) {
    p.x_limits(std::log10(double(burn)) - 0.05, std::log10(nmax) + 0.05);
    const auto t = g::log10_ticks(double(burn), nmax);
    p.x_ticks(t.positions, t.labels);
  }
  p.title(o.title).subtitle(sub).x_label(o.log_x ? "draws (log scale)" : "draws").y_label(o.value_label).size(std::max(900, int(8.0 * double(sub.size()))), 560);  // room for the subtitle
  return p;
}

g::RPlot plot_replicates(const std::vector<SimulationSeries>& series, const ReplicatePlotOptions& o) {
  if (series.empty()) throw std::invalid_argument("plot_replicates: no series");
  if (o.bins < 2) throw std::invalid_argument("plot_replicates: need at least two bins");
  double lo = INFINITY, hi = -INFINITY;
  for (const auto& s : series) {
    if (s.values.size() < 2) throw std::invalid_argument("plot_replicates: each series needs at least two values");
    check_finite(s.values, "plot_replicates");
    const auto [a, b] = std::ranges::minmax(s.values);
    lo = std::min(lo, a), hi = std::max(hi, b);
  }
  if (o.truth) lo = std::min(lo, *o.truth), hi = std::max(hi, *o.truth);
  if (!(hi > lo)) lo -= 0.5, hi += 0.5;
  const double w = (hi - lo) / o.bins;
  auto p = g::RPlot::create();
  std::string sub;
  double top = 0;
  for (std::size_t k = 0; k < series.size(); ++k) {
    const auto& v = series[k].values;
    const double n = double(v.size());
    double mean = 0;
    for (double x : v) mean += x / n;
    double ss = 0, mse = 0;
    for (double x : v) ss += (x - mean) * (x - mean);
    const double sd = std::sqrt(ss / (n - 1));
    std::vector<double> dens(o.bins, 0), mid, ex, ey;
    for (double x : v) dens[std::min(o.bins - 1, std::size_t((x - lo) / w))] += 1 / (n * w);
    for (std::size_t b = 0; b < o.bins; ++b) mid.push_back(lo + (b + 0.5) * w);
    ex.push_back(lo), ey.push_back(0);
    for (std::size_t b = 0; b < o.bins; ++b) ex.push_back(lo + b * w), ey.push_back(dens[b]), ex.push_back(lo + (b + 1) * w), ey.push_back(dens[b]);
    ex.push_back(hi), ey.push_back(0);
    const auto c = g::class_color(k);
    p.bars(mid, dens, "", faded(c, 0.2), w);
    p.line(ex, ey, series[k].name, c, 1.6);
    top = std::max(top, *std::ranges::max_element(dens));
    if (o.normal_fit && sd > 0) {
      std::vector<double> gx, gy;
      for (int i = 0; i <= 200; ++i) {
        const double x = lo + (hi - lo) * i / 200.0;
        gx.push_back(x), gy.push_back(std::exp(-0.5 * std::pow((x - mean) / sd, 2)) / (sd * std::sqrt(2 * std::numbers::pi)));
      }
      top = std::max(top, *std::ranges::max_element(gy));
      p.line(gx, gy, "", faded(c, 0.8), 1.0);
    }
    sub += std::format("{}{}: mean {}, sd {}", k ? "; " : "", series[k].name, compact(mean), compact(sd));
    if (o.truth) {
      for (double x : v) mse += (x - *o.truth) * (x - *o.truth) / n;
      sub += std::format(", bias {}, RMSE {}", compact(mean - *o.truth), compact(std::sqrt(mse)));
    }
  }
  if (o.truth) p.line({*o.truth, *o.truth}, {0, top * 1.05}, "truth", g::RGBA{17, 24, 39}, 1.2);
  p.x_limits(lo - w, hi + w).y_limits(0, top * 1.35);
  p.title(o.title).subtitle(sub).x_label(o.value_label).y_label("density");
  return p;
}

}  // namespace datamunge::stats
