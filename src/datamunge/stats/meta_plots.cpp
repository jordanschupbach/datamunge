/// @file meta_plots.cpp
/// @brief Forest, funnel, Baujat, Galbraith and L'Abbé plots.

#include <datamunge/stats/meta_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

void check(const std::vector<double>& y, const std::vector<double>& v, std::size_t min, const char* who) {
  if (y.size() != v.size()) throw std::invalid_argument(std::format("{}: one variance per effect", who));
  if (y.size() < min) throw std::invalid_argument(std::format("{}: need at least {} studies", who, min));
  for (std::size_t i = 0; i < y.size(); ++i)
    if (!std::isfinite(y[i]) || !(v[i] > 0) || !std::isfinite(v[i]))
      throw std::invalid_argument(std::format("{}: effects must be finite and variances positive", who));
}

std::string ratio_text(double r) { return r >= 1 ? std::format("{:g}", r) : std::format("{:.2g}", r); }

/// Ratio tick positions (log scale) within [lo, hi].
void ratio_ticks(RPlot& p, double lo, double hi, bool x_axis) {
  std::vector<double> pos;
  std::vector<std::string> lab;
  for (double r : {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0})
    if (std::log(r) >= lo && std::log(r) <= hi) pos.push_back(std::log(r)), lab.push_back(ratio_text(r));
  if (pos.size() < 3)
    for (double r : {0.25, 0.75, 1.5, 3.0, 4.0})
      if (std::log(r) >= lo && std::log(r) <= hi) pos.push_back(std::log(r)), lab.push_back(ratio_text(r));
  std::vector<std::size_t> idx(pos.size());
  for (std::size_t i = 0; i < idx.size(); ++i) idx[i] = i;
  std::ranges::sort(idx, [&](std::size_t a, std::size_t b) { return pos[a] < pos[b]; });
  std::vector<double> sp;
  std::vector<std::string> sl;
  for (auto i : idx) sp.push_back(pos[i]), sl.push_back(lab[i]);
  if (x_axis) p.x_ticks(sp, sl);
  else p.y_ticks(sp, sl);
}

std::string label_of(const std::vector<std::string>& labels, std::size_t i, const char* prefix) {
  return labels.empty() ? std::format("{}{}", prefix, i + 1) : labels[i];
}

} // namespace

RPlot plot_forest(const std::vector<double>& effects, const std::vector<double>& variances, const MetaAnalysis& fit,
                  const std::vector<std::string>& labels, bool ratio_scale, const std::string& x_label,
                  double confidence) {
  check(effects, variances, 1, "plot_forest");
  const std::size_t k = effects.size();
  if (fit.weights.size() != k) throw std::invalid_argument("plot_forest: the fit is for a different number of studies");
  if (!labels.empty() && labels.size() != k) throw std::invalid_argument("plot_forest: one label per study");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_forest: confidence must lie in (0, 1)");
  const double z = random::normal_quantile(0.5 + confidence / 2);
  const double wmax = *std::ranges::max_element(fit.weights);
  const bool pi = fit.tau2 > 0;
  auto p = RPlot::create();
  double lo = std::min(fit.lower, pi ? fit.prediction_lower : fit.lower), hi = std::max(fit.upper, pi ? fit.prediction_upper : fit.upper);
  std::vector<double> ticks;
  std::vector<std::string> names;
  const double top = static_cast<double>(k);
  for (std::size_t i = 0; i < k; ++i) {
    const double y = top - static_cast<double>(i), se = std::sqrt(variances[i]);
    const double a = effects[i] - z * se, b = effects[i] + z * se;
    lo = std::min(lo, a), hi = std::max(hi, b);
    p.segments({a}, {y}, {b}, {y}, kInk, 1.3);
    p.points({effects[i]}, {y}, kBlue, 2.5 + 7.5 * std::sqrt(fit.weights[i] / wmax));
    ticks.push_back(y), names.push_back(std::format("{} ({:.1f}%)", label_of(labels, i, "Study "), 100 * fit.weights[i]));
  }
  const double yd = -0.2, h = 0.38;
  p.polygon({fit.lower, fit.estimate, fit.upper, fit.estimate}, {yd, yd + h, yd, yd - h}, kRed, true);
  ticks.push_back(yd), names.push_back(fit.tau2 > 0 || !std::isnan(fit.tau2_lower) ? "Random effects" : "Common effect");
  double bottom = yd - 0.8;
  if (pi) {
    const double yp = yd - 0.9;
    p.segments({fit.prediction_lower}, {yp}, {fit.prediction_upper}, {yp}, kRed, 2.2);
    p.segments({fit.prediction_lower, fit.prediction_upper}, {yp - 0.15, yp - 0.15}, {fit.prediction_lower, fit.prediction_upper},
               {yp + 0.15, yp + 0.15}, kRed, 2.2);
    ticks.push_back(yp), names.push_back("Prediction interval");
    bottom = yp - 0.7;
  }
  p.segments({0}, {bottom}, {0}, {top + 0.7}, kGrey, 1.0);
  p.segments({fit.estimate}, {bottom}, {fit.estimate}, {top + 0.7}, RGBA{220, 38, 38, 0.35}, 1.0);
  std::vector<double> pos;
  std::vector<std::string> lab;
  for (std::size_t i = ticks.size(); i-- > 0;) pos.push_back(ticks[i]), lab.push_back(names[i]);
  std::size_t longest = 0;
  for (const auto& l : lab) longest = std::max(longest, l.size());
  p.y_ticks(pos, lab).margins(std::max(110.0, 6.5 * static_cast<double>(longest) + 30.0), 24, 72, 72);
  const auto show = [&](double v) { return ratio_scale ? std::exp(v) : v; };
  std::string sub = std::format("pooled {:.3g} [{:.3g}, {:.3g}]", show(fit.estimate), show(fit.lower), show(fit.upper));
  if (pi) sub += std::format("; τ² = {:.3g}, I² = {:.0f}%", fit.tau2, fit.i2);
  const double pad = 0.05 * (hi - lo);
  p.title("Forest plot")
      .subtitle(sub)
      .x_label(!x_label.empty() ? x_label : ratio_scale ? "Ratio (log scale)" : "Effect")
      .y_label("")
      .x_limits(lo - pad, hi + pad)
      .y_limits(bottom, top + 0.7);
  if (ratio_scale) ratio_ticks(p, lo - pad, hi + pad, true);
  return p;
}

RPlot plot_funnel(const std::vector<double>& effects, const std::vector<double>& variances, const MetaAnalysis& fit,
                  bool ratio_scale) {
  check(effects, variances, 1, "plot_funnel");
  double smax = 0;
  for (double v : variances) smax = std::max(smax, std::sqrt(v));
  smax *= 1.08;
  const double z10 = 1.6448536269514722, z05 = 1.959963984540054, z01 = 2.5758293035489004;
  double lo = std::min({fit.estimate - z05 * smax, -z01 * smax}), hi = std::max({fit.estimate + z05 * smax, z01 * smax});
  for (double e : effects) lo = std::min(lo, e), hi = std::max(hi, e);
  const double pad = 0.04 * (hi - lo);
  lo -= pad, hi += pad;
  auto p = RPlot::create();
  const RGBA c10{203, 213, 225}, c05{148, 163, 184}, c01{100, 116, 139};
  for (int s : {-1, 1}) {
    const double edge = s > 0 ? hi : lo;
    p.polygon({0, s * z10 * smax, s * z05 * smax}, {0, -smax, -smax}, c10, true);
    p.polygon({0, s * z05 * smax, s * z01 * smax}, {0, -smax, -smax}, c05, true);
    p.polygon({0, s * z01 * smax, edge, edge}, {0, -smax, -smax, 0}, c01, true);
  }
  p.lines({fit.estimate - z05 * smax, fit.estimate, fit.estimate + z05 * smax}, {-smax, 0, -smax}, kRed, 1.4);
  p.segments({fit.estimate}, {-smax}, {fit.estimate}, {0}, kRed, 1.4);
  std::vector<double> se;
  for (double v : variances) se.push_back(-std::sqrt(v));
  p.points(effects, se, RGBA{17, 24, 39, 0.85}, 4.5);
  // Standard-error ticks, increasing downwards.
  std::vector<double> pos;
  std::vector<std::string> lab;
  const double step = std::pow(10.0, std::floor(std::log10(smax / 4)));
  const double nice = smax / step > 20 ? 5 * step : smax / step > 8 ? 2 * step : step;
  for (double t = 0; t <= smax + 1e-12; t += nice) pos.push_back(-t), lab.push_back(std::format("{:g}", t));
  p.y_ticks(pos, lab);
  p.title("Contour-enhanced funnel plot")
      .subtitle("shading: p < 0.10, < 0.05, < 0.01 against 0; red: pooled ± 1.96 SE")
      .x_label(ratio_scale ? "Ratio (log scale)" : "Effect")
      .y_label("Standard error")
      .x_limits(lo, hi)
      .y_limits(-smax, 0.04 * smax);
  if (ratio_scale) ratio_ticks(p, lo, hi, true);
  return p;
}

RPlot plot_baujat(const std::vector<double>& effects, const std::vector<double>& variances,
                  const std::vector<std::string>& labels) {
  check(effects, variances, 3, "plot_baujat");
  if (!labels.empty() && labels.size() != effects.size()) throw std::invalid_argument("plot_baujat: one label per study");
  const std::size_t k = effects.size();
  double sw = 0, swy = 0;
  for (std::size_t i = 0; i < k; ++i) sw += 1 / variances[i], swy += effects[i] / variances[i];
  const double theta = swy / sw;
  std::vector<double> x, y;
  for (std::size_t i = 0; i < k; ++i) {
    const double w = 1 / variances[i];
    const double t_i = (swy - w * effects[i]) / (sw - w), var_i = 1 / (sw - w);
    x.push_back(w * (effects[i] - theta) * (effects[i] - theta));
    y.push_back((theta - t_i) * (theta - t_i) / var_i);
  }
  auto p = RPlot::create();
  p.points(x, y, kBlue, 5);
  const double xr = *std::ranges::max_element(x), yr = *std::ranges::max_element(y);
  // Label only the studies that stand out on either axis.
  for (std::size_t i = 0; i < k; ++i)
    if (x[i] > 0.15 * xr || y[i] > 0.15 * yr) p.text(x[i], y[i] + 0.05 * yr, label_of(labels, i, ""), kInk, 10);
  double q = 0;
  for (double v : x) q += v;
  p.title("Baujat plot")
      .subtitle(std::format("common-effect fit; Q = {:.3g} on {} df; labelled: above 15% of either maximum", q, k - 1))
      .x_label("Contribution to Cochran's Q")
      .y_label("Influence on the pooled effect")
      .x_limits(-0.04 * xr, xr * 1.1)
      .y_limits(-0.04 * yr, yr * 1.15);
  return p;
}

RPlot plot_galbraith(const std::vector<double>& effects, const std::vector<double>& variances,
                     const std::vector<std::string>& labels) {
  check(effects, variances, 2, "plot_galbraith");
  if (!labels.empty() && labels.size() != effects.size()) throw std::invalid_argument("plot_galbraith: one label per study");
  const std::size_t k = effects.size();
  double sw = 0, swy = 0;
  for (std::size_t i = 0; i < k; ++i) sw += 1 / variances[i], swy += effects[i] / variances[i];
  const double theta = swy / sw;
  std::vector<double> x, y;
  for (std::size_t i = 0; i < k; ++i) x.push_back(1 / std::sqrt(variances[i])), y.push_back(effects[i] / std::sqrt(variances[i]));
  const double xm = *std::ranges::max_element(x) * 1.08;
  auto p = RPlot::create();
  p.polygon({0, xm, xm, 0}, {-2, theta * xm - 2, theta * xm + 2, 2}, RGBA{37, 99, 235, 0.12}, true);
  p.lines({0, xm}, {0, theta * xm}, std::format("common effect {:.3g}", theta), kBlue, 2.0);
  p.abline_h(0, kLight, 1.0);
  std::vector<double> ix, iy, ox, oy;
  std::size_t outside = 0;
  for (std::size_t i = 0; i < k; ++i) {
    const bool out = std::abs(y[i] - theta * x[i]) > 2;
    outside += out;
    (out ? ox : ix).push_back(x[i]), (out ? oy : iy).push_back(y[i]);
    if (out && !labels.empty()) {
      // Alternate label sides to reduce collisions between nearby studies.
      const double side = (outside % 2 ? 1.0 : -1.0) * 0.06 * xm;
      p.text(std::clamp(x[i] + side, 0.1 * xm, 0.9 * xm), y[i] + (y[i] > theta * x[i] ? 0.9 : -0.9), labels[i], kRed, 10);
    }
  }
  if (!ix.empty()) p.points(ix, iy, kInk, 4.5);
  if (!ox.empty()) p.points(ox, oy, kRed, 5);
  double ylo = std::min({0.0, theta * xm - 2}), yhi = std::max({0.0, theta * xm + 2});
  for (double v : y) ylo = std::min(ylo, v), yhi = std::max(yhi, v);
  p.title("Galbraith plot")
      .subtitle(std::format("{} of {} studies outside ±2 of the common-effect line", outside, k))
      .x_label("Precision 1/SE")
      .y_label("Standardized effect y/SE")
      .x_limits(0, xm)
      .y_limits(ylo - 0.1 * (yhi - ylo), yhi + 0.15 * (yhi - ylo));
  return p;
}

RPlot plot_labbe(const std::vector<double>& treatment_events, const std::vector<double>& treatment_size,
                 const std::vector<double>& control_events, const std::vector<double>& control_size, double pooled_ratio,
                 bool log_scale) {
  const std::size_t k = treatment_events.size();
  if (treatment_size.size() != k || control_events.size() != k || control_size.size() != k || k == 0)
    throw std::invalid_argument("plot_labbe: four columns of equal, positive length");
  std::vector<double> x, y, r;
  double nmax = 0;
  for (std::size_t i = 0; i < k; ++i) nmax = std::max(nmax, treatment_size[i] + control_size[i]);
  for (std::size_t i = 0; i < k; ++i) {
    if (!(treatment_size[i] > 0 && control_size[i] > 0)) throw std::invalid_argument("plot_labbe: arm sizes must be positive");
    if (!(treatment_events[i] >= 0 && treatment_events[i] <= treatment_size[i] && control_events[i] >= 0 &&
          control_events[i] <= control_size[i]))
      throw std::invalid_argument("plot_labbe: events must lie in [0, size]");
    const double pt = treatment_events[i] / treatment_size[i], pc = control_events[i] / control_size[i];
    if (log_scale && (pt <= 0 || pc <= 0)) throw std::invalid_argument("plot_labbe: zero risk on a log scale");
    x.push_back(log_scale ? std::log10(pc) : pc), y.push_back(log_scale ? std::log10(pt) : pt);
    r.push_back(3 + 15 * std::sqrt((treatment_size[i] + control_size[i]) / nmax));
  }
  double lo = std::min(*std::ranges::min_element(x), *std::ranges::min_element(y));
  double hi = std::max(*std::ranges::max_element(x), *std::ranges::max_element(y));
  if (!log_scale) lo = 0;
  const double pad = 0.06 * (hi - lo);
  lo -= log_scale ? pad : 0, hi += pad;
  auto p = RPlot::create();
  p.lines({lo, hi}, {lo, hi}, "no effect", kGrey, 1.4);
  if (std::isfinite(pooled_ratio) && pooled_ratio > 0) {
    if (log_scale) p.lines({lo, hi}, {lo + std::log10(pooled_ratio), hi + std::log10(pooled_ratio)}, std::format("pooled risk ratio {:.3g}", pooled_ratio), kRed, 1.8);
    else p.lines({0, std::min(hi, hi / pooled_ratio)}, {0, std::min(hi, hi * pooled_ratio)}, std::format("pooled risk ratio {:.3g}", pooled_ratio), kRed, 1.8);
  }
  p.bubbles(x, y, r, "", RGBA{37, 99, 235, 0.35});
  p.title("L'Abbé plot")
      .subtitle("circle area proportional to study size; below the diagonal: fewer events with treatment")
      .x_label(log_scale ? "Control risk (log10)" : "Control risk")
      .y_label(log_scale ? "Treatment risk (log10)" : "Treatment risk")
      .x_limits(lo, hi)
      .y_limits(lo, hi);
  if (log_scale) {
    std::vector<double> pos;
    std::vector<std::string> lab;
    for (double v : {0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0})
      if (std::log10(v) >= lo && std::log10(v) <= hi) pos.push_back(std::log10(v)), lab.push_back(std::format("{:g}", v));
    p.x_ticks(pos, lab).y_ticks(pos, lab);
  }
  return p;
}

namespace {

struct Row {
  std::string label;
  double estimate, lower, upper;
};

/// Interval rows from top to bottom, a reference line at the full estimate (NaN: none).
RPlot interval_rows(const std::vector<Row>& rows, std::size_t highlight, double reference, bool ratio_scale) {
  auto p = RPlot::create();
  const double top = static_cast<double>(rows.size());
  double lo = 0, hi = 0;
  std::vector<double> pos;
  std::vector<std::string> lab;
  std::size_t longest = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const double y = top - static_cast<double>(i);
    const RGBA c = i == highlight ? kRed : kBlue;
    p.segments({rows[i].lower}, {y}, {rows[i].upper}, {y}, c, 2.0).points({rows[i].estimate}, {y}, c, 5);
    lo = std::min(lo, rows[i].lower), hi = std::max(hi, rows[i].upper);
    pos.insert(pos.begin(), y), lab.insert(lab.begin(), rows[i].label);
    longest = std::max(longest, rows[i].label.size());
  }
  p.segments({0}, {0.3}, {0}, {top + 0.7}, kGrey, 1.0);
  if (std::isfinite(reference)) {
    p.segments({reference}, {0.3}, {reference}, {top + 0.7}, RGBA{220, 38, 38, 0.45}, 1.2);
    lo = std::min(lo, reference), hi = std::max(hi, reference);
  }
  const double pad = 0.05 * (hi - lo);
  p.y_ticks(pos, lab)
      .margins(std::max(110.0, 6.5 * static_cast<double>(longest) + 30.0), 24, 72, 72)
      .x_label(ratio_scale ? "Ratio (log scale)" : "Effect")
      .y_label("")
      .x_limits(lo - pad, hi + pad)
      .y_limits(0.3, top + 0.7);
  if (ratio_scale) ratio_ticks(p, lo - pad, hi + pad, true);
  return p;
}

void check_labels(const std::vector<std::string>& labels, std::size_t k, const char* who) {
  if (!labels.empty() && labels.size() != k) throw std::invalid_argument(std::format("{}: one label per study", who));
}

} // namespace

RPlot plot_leave_one_out(const std::vector<double>& effects, const std::vector<double>& variances,
                         const RandomEffectsOptions& options, const std::vector<std::string>& labels, bool ratio_scale) {
  check(effects, variances, 3, "plot_leave_one_out");
  const std::size_t k = effects.size();
  check_labels(labels, k, "plot_leave_one_out");
  const auto all = random_effects_meta(effects, variances, options);
  std::vector<Row> rows;
  std::size_t worst = 0;
  double shift = 0, emin = 1e300, emax = -1e300;
  for (std::size_t i = 0; i < k; ++i) {
    std::vector<double> y, v;
    for (std::size_t j = 0; j < k; ++j)
      if (j != i) y.push_back(effects[j]), v.push_back(variances[j]);
    const auto m = random_effects_meta(y, v, options);
    rows.push_back({"without " + label_of(labels, i, "Study "), m.estimate, m.lower, m.upper});
    if (std::abs(m.estimate - all.estimate) > shift) shift = std::abs(m.estimate - all.estimate), worst = i;
    emin = std::min(emin, m.estimate), emax = std::max(emax, m.estimate);
  }
  auto p = interval_rows(rows, worst, all.estimate, ratio_scale);
  const auto show = [&](double v) { return ratio_scale ? std::exp(v) : v; };
  p.title("Leave-one-out meta-analysis")
      .subtitle(std::format("all studies {:.3g}; estimates range {:.3g} to {:.3g}; red: largest shift", show(all.estimate),
                            show(emin), show(emax)));
  return p;
}

RPlot plot_cumulative_meta(const std::vector<double>& effects, const std::vector<double>& variances,
                           const RandomEffectsOptions& options, const std::vector<std::string>& labels, bool ratio_scale) {
  check(effects, variances, 2, "plot_cumulative_meta");
  const std::size_t k = effects.size();
  check_labels(labels, k, "plot_cumulative_meta");
  const double z = random::normal_quantile(0.5 + options.confidence / 2);
  std::vector<Row> rows;
  for (std::size_t j = 0; j < k; ++j) {
    const std::string name = (j == 0 ? "" : "+ ") + label_of(labels, j, "Study ");
    if (j == 0) {
      const double se = std::sqrt(variances[0]);
      rows.push_back({name, effects[0], effects[0] - z * se, effects[0] + z * se});
      continue;
    }
    const std::vector<double> y(effects.begin(), effects.begin() + static_cast<std::ptrdiff_t>(j + 1));
    const std::vector<double> v(variances.begin(), variances.begin() + static_cast<std::ptrdiff_t>(j + 1));
    const auto m = random_effects_meta(y, v, options);
    rows.push_back({name, m.estimate, m.lower, m.upper});
  }
  // First row from which every interval excludes zero.
  std::size_t settled = k;
  for (std::size_t j = k; j-- > 0;) {
    if (rows[j].lower > 0 || rows[j].upper < 0) settled = j;
    else break;
  }
  auto p = interval_rows(rows, settled, kNaN, ratio_scale);
  p.title("Cumulative meta-analysis")
      .subtitle(settled < k ? std::format("red: interval excludes {} from study {} onwards", ratio_scale ? "1" : "0", settled + 1)
                            : std::string(ratio_scale ? "the final interval includes 1" : "the final interval includes 0"));
  return p;
}

} // namespace datamunge::stats
