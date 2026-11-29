/// @file survival_plots.cpp
/// @brief Survival, cumulative-hazard, Cox diagnostic, competing-risk, multistate, AFT, RMST and
/// Turnbull figures.

#include <datamunge/stats/survival_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/interval_layers.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/lowess.hpp>
#include <datamunge/stats/nelson_aalen.hpp>
#include <datamunge/stats/rmst.hpp>
#include <datamunge/stats/survival_accuracy.hpp>
#include <datamunge/stats/survival_tests.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

std::string p_text(double p) { return p < 1e-4 ? "p < 0.0001" : std::format("p = {:.4f}", p); }

/// Sorted distinct group labels (a single 0 when groups is empty).
std::vector<int> levels_of(const std::vector<int>& groups, std::size_t n, const char* who) {
  if (!groups.empty() && groups.size() != n) throw std::invalid_argument(std::string(who) + ": one group per observation");
  if (groups.empty()) return {0};
  const std::set<int> s(groups.begin(), groups.end());
  return {s.begin(), s.end()};
}

template <class T>
std::vector<T> subset(const std::vector<T>& v, const std::vector<int>& groups, int level) {
  if (groups.empty()) return v;
  std::vector<T> out;
  for (std::size_t i = 0; i < v.size(); ++i)
    if (groups[i] == level) out.push_back(v[i]);
  return out;
}

std::string level_label(const std::vector<std::string>& labels, const std::vector<int>& levels, std::size_t g,
                        const char* who) {
  if (!labels.empty() && labels.size() != levels.size())
    throw std::invalid_argument(std::string(who) + ": one label per group");
  return labels.empty() ? (levels.size() == 1 ? std::string("All") : "Group " + std::to_string(levels[g])) : labels[g];
}

/// Right-continuous step function through (times, values) starting at (x0, start) and ending at x_end.
std::pair<std::vector<double>, std::vector<double>> step_xy(const std::vector<double>& times,
                                                           const std::vector<double>& values, double start,
                                                           double x_end, double x0 = 0) {
  std::vector<double> x{x0}, y{start};
  for (std::size_t i = 0; i < times.size(); ++i) {
    if (times[i] > x_end) break;
    x.insert(x.end(), 2, times[i]);
    y.push_back(y.back());
    y.push_back(values[i]);
  }
  x.push_back(x_end);
  y.push_back(y.back());
  return {x, y};
}

/// add_step_ribbon() with the last step extended slightly when it ends at x_end.
void step_band(RPlot& plot, const std::vector<double>& x, const std::vector<double>& lo, const std::vector<double>& hi,
               double x_end, RGBA color) {
  const double end = x_end > x.back() ? x_end : x.back() + 1e-9 * std::max(1.0, std::abs(x.back()));
  graphics::add_step_ribbon(plot, x, lo, hi, end, color);
}

double max_time(const std::vector<SurvivalObservation>& o) {
  double t = 0;
  for (const auto& s : o) t = std::max(t, s.time);
  return t > 0 ? t : 1.0;
}

/// Ticks at 1, 2, 2.5 or 5 times a power of ten covering [lo, hi] on the log scale.
std::pair<std::vector<double>, std::vector<std::string>> ratio_ticks(double lo, double hi) {
  std::vector<double> at;
  std::vector<std::string> text;
  for (int e = -3; e <= 3; ++e)
    for (double m : {1.0, 2.0, 5.0}) {
      const double v = m * std::pow(10.0, e);
      if (std::log(v) >= lo - 1e-12 && std::log(v) <= hi + 1e-12) {
        at.push_back(std::log(v));
        text.push_back(std::format("{:g}", v));
      }
    }
  if (at.size() < 2) {
    at = {lo, 0.5 * (lo + hi), hi};
    text = {std::format("{:.2f}", std::exp(lo)), std::format("{:.2f}", std::exp(0.5 * (lo + hi))),
            std::format("{:.2f}", std::exp(hi))};
  }
  return {at, text};
}

} // namespace

RPlot plot_survival_curves(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                           const std::vector<std::string>& labels, const SurvivalCurveOptions& options) {
  constexpr auto who = "plot_survival_curves";
  if (observations.empty()) throw std::invalid_argument("plot_survival_curves: no observations");
  if (options.confidence < 0 || options.confidence >= 1)
    throw std::invalid_argument("plot_survival_curves: confidence must be in [0, 1)");
  const auto levels = levels_of(groups, observations.size(), who);
  const double tmax = max_time(observations);
  auto risk_times = options.risk_times;
  if (risk_times.empty())
    for (int k = 0; k < 5; ++k) risk_times.push_back(tmax * k / 4.0);
  const double z = options.confidence > 0 ? random::normal_quantile(0.5 + options.confidence / 2) : 0;
  const double row = 0.075, table_top = -0.05;
  const double y_low = table_top - row * (levels.size() + 0.6);
  auto plot = RPlot::create();
  std::vector<std::string> tick_text;
  for (double t : risk_times) tick_text.push_back(std::format("{:.3g}", t));
  plot.text(0.5 * (risk_times.front() + risk_times.back()), table_top + 0.005, "Number at risk", kGrey, 11);
  for (std::size_t g = 0; g < levels.size(); ++g) {
    const auto obs = subset(observations, groups, levels[g]);
    if (obs.empty()) continue;
    const auto km = kaplan_meier(obs);
    const auto color = graphics::class_color(g);
    std::vector<double> t, s, lo, hi;
    for (const auto& p : km.points) {
      t.push_back(p.time), s.push_back(p.survival);
      double l = p.survival, h = p.survival;
      if (z > 0 && p.survival > 0 && p.survival < 1 && p.standard_error > 0) {
        const double theta = z * p.standard_error / (p.survival * std::abs(std::log(p.survival)));
        l = std::pow(p.survival, std::exp(theta));
        h = std::pow(p.survival, std::exp(-theta));
      }
      lo.push_back(l), hi.push_back(h);
    }
    if (z > 0) {
      std::vector<double> bx{0}, bl{1}, bh{1};
      bx.insert(bx.end(), t.begin(), t.end());
      bl.insert(bl.end(), lo.begin(), lo.end());
      bh.insert(bh.end(), hi.begin(), hi.end());
      step_band(plot, bx, bl, bh, tmax, with_alpha(color, 0.15));
    }
    const auto [x, y] = step_xy(t, s, 1.0, tmax);
    plot.lines(x, y, level_label(labels, levels, g, who), color, 2.0);
    std::vector<double> x0, y0, x1, y1;
    for (const auto& p : km.points)
      if (p.censored > 0) x0.push_back(p.time), x1.push_back(p.time), y0.push_back(p.survival - 0.018), y1.push_back(p.survival + 0.018);
    if (!x0.empty()) plot.segments(x0, y0, x1, y1, color, 1.3);
    if (options.medians && km.median_time) {
      const double m = *km.median_time;
      plot.segments({0, m}, {0.5, 0.5}, {m, m}, {0.5, 0.0}, with_alpha(color, 0.7), 1.0);
    }
    const double ry = table_top - row * (g + 1);
    for (double rt : risk_times) {
      std::size_t n = 0;
      for (const auto& o : obs) n += o.time >= rt;
      plot.text(rt, ry, std::to_string(n), color, 11);
    }
  }
  plot.segments({risk_times.front()}, {table_top + 0.03}, {std::max(tmax, risk_times.back())}, {table_top + 0.03}, kLight, 0.8);
  std::string subtitle = options.confidence > 0
                             ? std::format("{:.0f}% log–log bands; ticks mark censoring", 100 * options.confidence)
                             : std::string("ticks mark censoring");
  if (options.medians) subtitle += "; lines mark medians";
  if (options.log_rank && levels.size() > 1) {
    const auto test = survival_group_test(observations, groups);
    subtitle = std::format("log-rank χ² = {:.2f} on {} df, {}; ", test.chi_square, test.degrees_of_freedom,
                           p_text(test.p_value)) + subtitle;
  }
  std::vector<double> yt{0, 0.25, 0.5, 0.75, 1.0};
  plot.title("Survival").subtitle(subtitle).x_label("Time").y_label("Survival probability")
      .y_limits(y_low, 1.06 + 0.07 * levels.size()).y_ticks(yt, {"0", "0.25", "0.5", "0.75", "1"})
      .x_ticks(risk_times, tick_text).x_limits(std::min(0.0, risk_times.front()) - 0.04 * tmax, 1.04 * std::max(tmax, risk_times.back()));
  plot.size(760, 520 + 26 * levels.size());
  return plot;
}

RLayout plot_cumulative_hazard(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                               const std::vector<std::string>& labels, double confidence) {
  constexpr auto who = "plot_cumulative_hazard";
  if (observations.empty()) throw std::invalid_argument("plot_cumulative_hazard: no observations");
  const auto levels = levels_of(groups, observations.size(), who);
  const double tmax = max_time(observations);
  NelsonAalenOptions na;
  na.confidence = confidence;
  auto hazard = RPlot::create(), loglog = RPlot::create();
  double hmax = 0;
  for (std::size_t g = 0; g < levels.size(); ++g) {
    const auto obs = subset(observations, groups, levels[g]);
    if (obs.empty()) continue;
    const auto est = nelson_aalen(obs, na);
    const auto color = graphics::class_color(g);
    std::vector<double> t{0}, h{0}, lo{0}, hi{0}, lt, lh;
    for (const auto& p : est) {
      t.push_back(p.time), h.push_back(p.cumulative_hazard), lo.push_back(p.lower), hi.push_back(p.upper);
      if (p.time > 0 && p.cumulative_hazard > 0 && p.events > 0) lt.push_back(std::log(p.time)), lh.push_back(std::log(p.cumulative_hazard));
    }
    for (std::size_t i = 1; i < lo.size(); ++i) lo[i] = std::min(lo[i], h[i]), hi[i] = std::max(hi[i], h[i]);
    step_band(hazard, t, lo, hi, tmax, with_alpha(color, 0.15));
    std::vector<double> tt(t.begin() + 1, t.end()), hh(h.begin() + 1, h.end());
    const auto [x, y] = step_xy(tt, hh, 0.0, tmax);
    const auto name = level_label(labels, levels, g, who);
    hazard.lines(x, y, name, color, 2.0);
    hmax = std::max(hmax, *std::ranges::max_element(hi));
    if (lt.size() >= 2) {
      std::vector<double> sx{lt[0]}, sy{lh[0]};
      for (std::size_t i = 1; i < lt.size(); ++i) sx.insert(sx.end(), 2, lt[i]), sy.push_back(lh[i - 1]), sy.push_back(lh[i]);
      loglog.lines(sx, sy, name, color, 2.0);
    }
    if (!lt.empty()) loglog.points(lt, lh, with_alpha(color, 0.8), 3);
  }
  hazard.title("Cumulative hazard").subtitle(std::format("Nelson–Aalen with {:.0f}% bands", 100 * confidence))
      .x_label("Time").y_label("H(t)").y_limits(0, hmax * (1.08 + 0.08 * levels.size()));
  loglog.title("Log cumulative hazard")
      .subtitle(levels.size() > 1 ? "parallel curves support proportional hazards; straight lines a Weibull model"
                                  : "a straight line supports a Weibull model (slope = shape)")
      .x_label("log time").y_label("log H(t)");
  auto layout = RLayout::create(1, 2);
  layout.add(hazard).add(loglog).size(1250, 480).fit_panels();
  return layout;
}

RPlot plot_hazard_ratios(const std::vector<double>& coefficients, const std::vector<double>& standard_errors,
                         const std::vector<std::string>& names, double level) {
  const std::size_t p = coefficients.size();
  if (p == 0 || standard_errors.size() != p || names.size() != p)
    throw std::invalid_argument("plot_hazard_ratios: one standard error and one name per coefficient");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_hazard_ratios: level must be in (0, 1)");
  const double z = random::normal_quantile(0.5 + level / 2);
  std::vector<double> lo(p), hi(p);
  graphics::IntervalPlotOptions opt;
  opt.reference = 0;
  opt.color = kGrey;
  for (std::size_t j = 0; j < p; ++j) {
    if (!(standard_errors[j] >= 0)) throw std::invalid_argument("plot_hazard_ratios: negative standard error");
    lo[j] = coefficients[j] - z * standard_errors[j], hi[j] = coefficients[j] + z * standard_errors[j];
    opt.labels.push_back(std::format("{}  {:.2f} ({:.2f}, {:.2f})", names[j], std::exp(coefficients[j]),
                                     std::exp(lo[j]), std::exp(hi[j])));
    opt.point_colors.push_back(lo[j] > 0 ? kRed : hi[j] < 0 ? kBlue : kGrey);
  }
  auto plot = graphics::interval_plot(coefficients, lo, hi, opt);
  const double a = std::min(0.0, *std::ranges::min_element(lo)), b = std::max(0.0, *std::ranges::max_element(hi));
  const double pad = 0.08 * std::max(b - a, 0.1);
  const auto [at, text] = ratio_ticks(a - pad, b + pad);
  plot.x_ticks(at, text).x_limits(a - pad, b + pad);
  plot.title("Hazard ratios")
      .subtitle(std::format("{:.0f}% Wald intervals on a log scale; red: interval above 1, blue: below 1", 100 * level))
      .x_label("Hazard ratio (log scale)").y_label("");
  fit_row_labels(plot, opt.labels, true);
  plot.size(860, std::max<std::size_t>(320, 140 + 44 * p));
  return plot;
}

RLayout plot_schoenfeld(const ProportionalHazardsTest& test, const CoxCountingFit& fit,
                        const std::vector<std::string>& names) {
  const std::size_t p = fit.coefficients.size();
  if (names.size() != p || test.scaled_schoenfeld.cols() != p || test.terms.size() != p ||
      test.transformed_times.size() != test.scaled_schoenfeld.rows())
    throw std::invalid_argument("plot_schoenfeld: test, fit and names do not match");
  const std::size_t cols = grid_cols(p), rows = (p + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<double> x, y;
    for (std::size_t i = 0; i < test.transformed_times.size(); ++i)
      if (std::isfinite(test.scaled_schoenfeld(i, j))) x.push_back(test.transformed_times[i]), y.push_back(test.scaled_schoenfeld(i, j));
    auto panel = RPlot::create();
    panel.abline_h(fit.coefficients[j], kRed, 1.2);
    if (!x.empty()) panel.points(x, y, kPoint, 3);
    if (x.size() >= 4) {
      const auto sm = lowess(x, y);
      panel.lines(sm.x, sm.y, "lowess β(t)", kInk, 2.0);
    }
    panel.title(names[j])
        .subtitle(std::format("red: β = {:.3f}; PH test χ² = {:.2f}, {}", fit.coefficients[j], test.terms[j].statistic,
                              p_text(test.terms[j].p_value)))
        .x_label("Transformed time g(t)").y_label("Scaled Schoenfeld residual");
    layout.add(panel);
  }
  layout.size(560 * cols, 440 * rows).fit_panels();
  return layout;
}

RLayout plot_cox_residuals(const std::vector<CountingRecord>& records, const DenseMatrix<double>& covariates,
                           const CoxCountingFit& fit, const std::vector<std::string>& names,
                           const CoxCountingOptions& options) {
  const std::size_t p = fit.coefficients.size();
  if (names.size() != p) throw std::invalid_argument("plot_cox_residuals: one name per covariate");
  const auto res = cox_residuals(records, covariates, fit, options);
  const std::size_t panels = p + 1, cols = grid_cols(panels), rows = (panels + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<double> x(records.size());
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = covariates(i, j);
    auto panel = RPlot::create();
    panel.abline_h(0, kLight, 1.0).points(x, res.martingale, kPoint, 3);
    if (x.size() >= 4) {
      // Martingale residuals are at most 1; at an isolated extreme covariate value the local
      // line extrapolates from one side, so the smooth is clipped at that bound.
      auto sm = lowess(x, res.martingale, 0.4);
      for (double& v : sm.y) v = std::min(v, 1.0);
      panel.lines(sm.x, sm.y, "lowess", kRed, 2.0);
    }
    panel.title(names[j]).subtitle("martingale residuals; a curved smooth suggests a transformation")
        .x_label(names[j]).y_label("Martingale residual");
    layout.add(panel);
  }
  std::vector<double> idx(records.size()), ox, oy;
  for (std::size_t i = 0; i < idx.size(); ++i) {
    idx[i] = static_cast<double>(i + 1);
    if (std::abs(res.deviance[i]) > 2.5) ox.push_back(idx[i]), oy.push_back(res.deviance[i]);
  }
  auto dev = RPlot::create();
  dev.abline_h(2.5, kLight, 1.0).abline_h(-2.5, kLight, 1.0).abline_h(0, kLight, 1.0).points(idx, res.deviance, kPoint, 3);
  if (!ox.empty()) dev.points(ox, oy, kRed, 4);
  dev.title("Deviance residuals").subtitle(std::format("{} beyond ±2.5 (red)", ox.size()))
      .x_label("Record").y_label("Deviance residual");
  layout.add(dev).size(560 * cols, 440 * rows).fit_panels();
  return layout;
}

RPlot plot_adjusted_survival(const CoxCountingFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon, int stratum) {
  if (profiles.empty() || labels.size() != profiles.size())
    throw std::invalid_argument("plot_adjusted_survival: one label per profile");
  if (!(horizon > 0)) throw std::invalid_argument("plot_adjusted_survival: horizon must be positive");
  const auto base = std::ranges::find_if(fit.baselines, [&](const CoxBaseline& b) { return b.stratum == stratum; });
  if (base == fit.baselines.end()) throw std::invalid_argument("plot_adjusted_survival: unknown stratum");
  auto plot = RPlot::create();
  for (std::size_t k = 0; k < profiles.size(); ++k) {
    if (profiles[k].size() != fit.coefficients.size())
      throw std::invalid_argument("plot_adjusted_survival: one value per covariate in each profile");
    std::vector<double> s;
    for (double t : base->event_times) s.push_back(fit.predict_survival(t, profiles[k], stratum));
    const auto [x, y] = step_xy(base->event_times, s, 1.0, horizon);
    plot.lines(x, y, labels[k], graphics::class_color(k), 2.0);
  }
  plot.title("Adjusted survival").subtitle("Cox model: S(t | x) = S₀(t)^exp(β · (x − mean x))")
      .x_label("Time").y_label("Survival probability").y_limits(0, 1.08 + 0.07 * profiles.size()).x_limits(0, horizon)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  return plot;
}

RPlot plot_adjusted_survival(const CoxPHFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon) {
  if (profiles.empty() || labels.size() != profiles.size())
    throw std::invalid_argument("plot_adjusted_survival: one label per profile");
  if (!(horizon > 0)) throw std::invalid_argument("plot_adjusted_survival: horizon must be positive");
  auto plot = RPlot::create();
  for (std::size_t k = 0; k < profiles.size(); ++k) {
    if (profiles[k].size() != fit.coefficients.size())
      throw std::invalid_argument("plot_adjusted_survival: one value per covariate in each profile");
    std::vector<double> s;
    for (double t : fit.event_times) s.push_back(fit.predict_survival(t, profiles[k]));
    const auto [x, y] = step_xy(fit.event_times, s, 1.0, horizon);
    plot.lines(x, y, labels[k], graphics::class_color(k), 2.0);
  }
  plot.title("Adjusted survival").subtitle("Cox model: S(t | x) = S₀(t)^exp(β · (x − mean x))")
      .x_label("Time").y_label("Survival probability").y_limits(0, 1.08 + 0.07 * profiles.size()).x_limits(0, horizon)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  return plot;
}

RPlot plot_adjusted_survival(const AftFit& fit, const std::vector<std::vector<double>>& profiles,
                             const std::vector<std::string>& labels, double horizon) {
  if (profiles.empty() || labels.size() != profiles.size())
    throw std::invalid_argument("plot_adjusted_survival: one label per profile");
  if (!(horizon > 0)) throw std::invalid_argument("plot_adjusted_survival: horizon must be positive");
  const auto t = linspace(horizon / 400, horizon, 200);
  auto plot = RPlot::create();
  std::vector<double> mx, my;
  for (std::size_t k = 0; k < profiles.size(); ++k) {
    if (profiles[k].size() + 1 != fit.coefficients.size())
      throw std::invalid_argument("plot_adjusted_survival: one value per covariate in each profile");
    std::vector<double> x{0}, y{1};
    for (double ti : t) x.push_back(ti), y.push_back(fit.predict_survival(ti, profiles[k]));
    plot.lines(x, y, labels[k], graphics::class_color(k), 2.0);
    const double m = fit.predict_quantile(profiles[k], 0.5);
    if (m <= horizon) mx.push_back(m), my.push_back(0.5);
  }
  if (!mx.empty()) plot.points(mx, my, kInk, 4);
  static constexpr const char* dist[] = {"Weibull", "exponential", "lognormal", "log-logistic"};
  plot.title("Adjusted survival")
      .subtitle(std::format("{} AFT model; dots mark predicted medians", dist[static_cast<int>(fit.distribution)]))
      .x_label("Time").y_label("Survival probability").y_limits(0, 1.08 + 0.07 * profiles.size()).x_limits(0, horizon)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  return plot;
}

RLayout plot_cumulative_incidence(const std::vector<CompetingRiskObservation>& observations,
                                  const std::vector<int>& groups, const std::vector<std::string>& causes,
                                  const std::vector<std::string>& labels, bool stacked) {
  constexpr auto who = "plot_cumulative_incidence";
  if (observations.empty() || causes.empty()) throw std::invalid_argument("plot_cumulative_incidence: no observations or causes");
  for (const auto& o : observations)
    if (o.cause < 0 || static_cast<std::size_t>(o.cause) > causes.size())
      throw std::invalid_argument("plot_cumulative_incidence: one name per cause");
  const auto levels = levels_of(groups, observations.size(), who);
  double tmax = 0;
  for (const auto& o : observations) tmax = std::max(tmax, o.time);
  const std::size_t K = causes.size(), G = levels.size();
  std::vector<AalenJohansenEstimate> est;
  for (std::size_t g = 0; g < G; ++g) est.push_back(cumulative_incidence(subset(observations, groups, levels[g])));
  const auto incidence = [&](std::size_t g, std::size_t k) {
    std::vector<double> v(est[g].times.size(), 0.0);
    if (k < est[g].probabilities.cols())
      for (std::size_t i = 0; i < v.size(); ++i) v[i] = est[g].probabilities(i, k);
    return v;
  };
  if (stacked) {
    const std::size_t cols = std::min<std::size_t>(G, 3), rows = (G + cols - 1) / cols;
    auto layout = RLayout::create(rows, cols);
    for (std::size_t g = 0; g < G; ++g) {
      auto panel = RPlot::create();
      const auto& t = est[g].times;
      std::vector<double> x{0};
      x.insert(x.end(), t.begin(), t.end());
      std::vector<double> below(x.size(), 0.0);
      std::vector<std::string> names;
      std::vector<RGBA> colors;
      for (std::size_t k = 1; k <= K; ++k) {
        const auto f = incidence(g, k);
        std::vector<double> above = below;
        for (std::size_t i = 0; i < f.size(); ++i) above[i + 1] = below[i + 1] + f[i];
        step_band(panel, x, below, above, tmax, with_alpha(graphics::class_color(k - 1), 0.75));
        names.push_back(causes[k - 1]), colors.push_back(graphics::class_color(k - 1));
        below = above;
      }
      step_band(panel, x, below, std::vector<double>(x.size(), 1.0), tmax, with_alpha(kLight, 0.35));
      names.push_back("event-free"), colors.push_back(kLight);
      panel.legend(names, colors);
      panel.title(level_label(labels, levels, g, who)).subtitle("cumulative incidence stacked by cause")
          .x_label("Time").y_label("Probability").y_limits(0, 1.06 + 0.07 * (K + 1)).x_limits(0, tmax)
          .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
      layout.add(panel);
    }
    layout.size(560 * cols, 460 * rows).fit_panels();
    return layout;
  }
  std::vector<GrayTest> tests;
  if (G > 1) tests = gray_test(observations, groups);
  const std::size_t cols = std::min<std::size_t>(K, 3), rows = (K + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (std::size_t k = 1; k <= K; ++k) {
    auto panel = RPlot::create();
    double top = 0;
    for (std::size_t g = 0; g < G; ++g) {
      const auto f = incidence(g, k);
      const auto [x, y] = step_xy(est[g].times, f, 0.0, tmax);
      panel.lines(x, y, level_label(labels, levels, g, who), graphics::class_color(g), 2.0);
      if (!f.empty()) top = std::max(top, f.back());
    }
    std::string sub = "Aalen–Johansen cumulative incidence";
    for (const auto& t : tests)
      if (t.cause == static_cast<int>(k)) sub = std::format("Gray's test χ² = {:.2f} on {} df, {}", t.statistic, t.degrees_of_freedom, p_text(t.p_value));
    panel.title(causes[k - 1]).subtitle(sub).x_label("Time").y_label("Cumulative incidence")
        .y_limits(0, std::min(1.0, std::max(top, 0.05) * (1.15 + 0.1 * G))).x_limits(0, tmax);
    layout.add(panel);
  }
  layout.size(560 * cols, 460 * rows).fit_panels();
  return layout;
}

graphics::Diagram plot_multistate_diagram(const std::vector<MultiStateRecord>& records,
                                          const std::vector<std::string>& states,
                                          const std::vector<graphics::DiagramPoint>& positions) {
  const std::size_t S = states.size();
  if (S == 0 || positions.size() != S) throw std::invalid_argument("plot_multistate_diagram: one position per state");
  std::map<std::pair<int, int>, std::size_t> moves;
  std::vector<std::size_t> start(S, 0);
  for (const auto& r : records) {
    if (r.from < 0 || r.to < 0 || static_cast<std::size_t>(r.from) >= S || static_cast<std::size_t>(r.to) >= S)
      throw std::invalid_argument("plot_multistate_diagram: state out of range");
    if (r.from != r.to) ++moves[{r.from, r.to}];
    if (r.start == 0) ++start[r.from];
  }
  std::size_t most = 1;
  for (const auto& [_, n] : moves) most = std::max(most, n);
  graphics::Diagram d(60, 900);
  graphics::DiagramNodeStyle box;
  box.width = 2.4, box.height = 0.9, box.font_size = 16;
  for (std::size_t s = 0; s < S; ++s) {
    d.node(std::to_string(s), positions[s], states[s], box);
    d.text({positions[s].x, positions[s].y - 0.75}, std::format("{} at start", start[s]), 12, {71, 85, 105});
  }
  for (const auto& [key, n] : moves) {
    graphics::DiagramStroke stroke;
    stroke.arrow = true;
    stroke.color = {37, 99, 235};
    stroke.width = 1.2 + 4.0 * static_cast<double>(n) / static_cast<double>(most);
    d.edge(std::to_string(key.first), std::to_string(key.second), std::to_string(n), stroke);
  }
  return d;
}

RPlot plot_state_occupation(const AalenJohansenEstimate& estimate, const std::vector<std::string>& states) {
  const std::size_t S = estimate.states;
  if (states.size() != S || estimate.probabilities.cols() != S)
    throw std::invalid_argument("plot_state_occupation: one name per state");
  std::vector<double> x{0};
  x.insert(x.end(), estimate.times.begin(), estimate.times.end());
  const double x_end = x.back() > 0 ? x.back() : 1.0;
  auto plot = RPlot::create();
  std::vector<double> below(x.size(), 0.0);
  std::vector<RGBA> colors;
  for (std::size_t s = 0; s < S; ++s) {
    std::vector<double> above = below;
    above[0] += estimate.initial[s];
    for (std::size_t i = 0; i < estimate.times.size(); ++i) above[i + 1] += estimate.probabilities(i, s);
    step_band(plot, x, below, above, x_end, with_alpha(graphics::class_color(s), 0.75));
    colors.push_back(graphics::class_color(s));
    below = above;
  }
  plot.legend(states, colors);
  plot.title("State occupation").subtitle("Aalen–Johansen probabilities stacked by state; each slice sums to 1")
      .x_label("Time").y_label("Probability").y_limits(0, 1.06 + 0.07 * S).x_limits(0, x_end)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  return plot;
}

RLayout plot_aft_check(const AftFit& fit, const std::vector<CensoredTime>& times, const DenseMatrix<double>& covariates) {
  const std::size_t n = times.size(), p = covariates.cols();
  if (covariates.rows() != n || fit.coefficients.size() != p + 1)
    throw std::invalid_argument("plot_aft_check: times, covariates and fit do not match");
  std::vector<double> e(n);
  std::vector<bool> event(n);
  for (std::size_t i = 0; i < n; ++i) {
    const bool exact = times[i].lower == times[i].upper, right = std::isinf(times[i].upper);
    if (!(exact || right) || !(times[i].lower > 0))
      throw std::invalid_argument("plot_aft_check: times must be positive, exact or right-censored");
    double eta = fit.coefficients[0];
    for (std::size_t j = 0; j < p; ++j) eta += fit.coefficients[j + 1] * covariates(i, j);
    e[i] = (std::log(times[i].lower) - eta) / fit.scale;
    event[i] = exact;
  }
  const double emin = *std::ranges::min_element(e), emax = *std::ranges::max_element(e);
  std::vector<SurvivalObservation> shifted(n);
  for (std::size_t i = 0; i < n; ++i) shifted[i] = {e[i] - emin, event[i]};
  const auto km = kaplan_meier(shifted);
  const auto dist = fit.distribution;
  const auto s0 = [&](double v) {
    switch (dist) {
      case AftDistribution::lognormal: return 1 - random::normal_cdf(v);
      case AftDistribution::loglogistic: return 1 / (1 + std::exp(v));
      default: return std::exp(-std::exp(v));
    }
  };
  const auto g = [&](double s) {
    switch (dist) {
      case AftDistribution::lognormal: return random::normal_quantile(1 - s);
      case AftDistribution::loglogistic: return std::log((1 - s) / s);
      default: return std::log(-std::log(s));
    }
  };
  static constexpr const char* names[] = {"Weibull", "exponential", "lognormal", "log-logistic"};
  const std::string name = names[static_cast<int>(dist)];
  std::vector<double> kt, ks, px, py;
  for (const auto& pt : km.points) {
    kt.push_back(pt.time + emin), ks.push_back(pt.survival);
    if (pt.events > 0 && pt.survival > 0 && pt.survival < 1) px.push_back(pt.time + emin), py.push_back(g(pt.survival));
  }
  const double pad = 0.05 * (emax - emin + 1e-9);
  auto surv = RPlot::create();
  const auto [x, y] = step_xy(kt, ks, 1.0, emax + pad, emin - pad);
  surv.lines(x, y, "Kaplan–Meier of residuals", kBlue, 2.0);
  const auto grid = linspace(emin - pad, emax + pad, 200);
  std::vector<double> sg;
  for (double v : grid) sg.push_back(s0(v));
  surv.lines(grid, sg, name + " error survival", kRed, 2.0);
  surv.title("Residual survival").subtitle("residuals (log t − x·β)/σ, censored as the times")
      .x_label("Standardized residual").y_label("Survival probability").y_limits(0, 1.22)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  auto prob = RPlot::create();
  if (!px.empty()) {
    const double lo = std::min(*std::ranges::min_element(px), *std::ranges::min_element(py));
    const double hi = std::max(*std::ranges::max_element(px), *std::ranges::max_element(py));
    prob.lines({lo, hi}, {lo, hi}, "identity", kRed, 1.5);
    prob.points(px, py, kPoint, 4);
  }
  static constexpr const char* transform[] = {"log(−log S)", "log(−log S)", "Φ⁻¹(1 − S)", "log((1 − S)/S)"};
  prob.title("Probability plot").subtitle(std::format("residual Kaplan–Meier, transformed; on the line if {} errors fit", name))
      .x_label("Standardized residual").y_label(transform[static_cast<int>(dist)]).aspect(1.0);
  auto layout = RLayout::create(1, 2);
  layout.add(surv).add(prob).size(1200, 500).fit_panels();
  return layout;
}

RPlot plot_rmst(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                const std::vector<std::string>& labels, double tau, double confidence) {
  const auto levels = levels_of(groups, observations.size(), "plot_rmst");
  if (groups.empty() || levels.size() != 2) throw std::invalid_argument("plot_rmst: exactly two groups");
  if (labels.size() != 2) throw std::invalid_argument("plot_rmst: one label per group");
  const auto cmp = rmst_compare(observations, groups, tau, confidence);
  const double tmax = std::max(max_time(observations), tau);
  auto plot = RPlot::create();
  for (std::size_t g = 0; g < 2; ++g) {
    const auto km = kaplan_meier(subset(observations, groups, levels[g]));
    std::vector<double> t, s;
    for (const auto& p : km.points) t.push_back(p.time), s.push_back(p.survival);
    const auto color = graphics::class_color(g);
    const auto [ax, ay] = step_xy(t, s, 1.0, tau);
    auto px = ax, py = ay;
    px.push_back(tau), py.push_back(0.0), px.push_back(0.0), py.push_back(0.0);
    plot.polygon(px, py, with_alpha(color, 0.18), true);
    const auto [x, y] = step_xy(t, s, 1.0, tmax);
    plot.lines(x, y, std::format("{}: RMST {:.2f}", labels[g], cmp.arms[g].rmst), color, 2.0);
  }
  // Label left of the line, so it stays inside the axes when τ is the last time.
  plot.abline_v(tau, kInk, 1.2).text(tau - 0.05 * tmax, 1.04, std::format("τ = {:g}", tau), kInk, 12);
  const auto& d = cmp.difference;
  plot.title("Restricted mean survival")
      .subtitle(std::format("shaded areas up to τ; difference {:.2f} ({:.0f}% CI {:.2f} to {:.2f}), {}", d.estimate,
                            100 * confidence, d.lower, d.upper, p_text(d.p_value)))
      .x_label("Time").y_label("Survival probability").y_limits(0, 1.22).x_limits(0, tmax)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  return plot;
}

RPlot plot_turnbull(const TurnbullEstimate& estimate) {
  const auto& iv = estimate.intervals;
  if (iv.empty()) throw std::invalid_argument("plot_turnbull: no intervals");
  double finite_max = 0;
  for (const auto& i : iv) {
    finite_max = std::max(finite_max, i.lower);
    if (std::isfinite(i.upper)) finite_max = std::max(finite_max, i.upper);
  }
  const double x_end = finite_max > 0 ? 1.1 * finite_max : 1.0;
  auto plot = RPlot::create();
  std::vector<double> l, b, r, t, hx0, hx1, hy;
  double s = 1, x = std::min(0.0, iv.front().lower);
  for (const auto& i : iv) {
    const double after = std::max(0.0, s - i.mass), right = std::isfinite(i.upper) ? i.upper : x_end;
    hx0.push_back(x), hx1.push_back(i.lower), hy.push_back(s);
    l.push_back(i.lower), b.push_back(after), r.push_back(right), t.push_back(s);
    s = after, x = right;
  }
  if (x < x_end) hx0.push_back(x), hx1.push_back(x_end), hy.push_back(s);
  for (std::size_t k = 0; k < l.size(); ++k) plot.rectangles({l[k]}, {b[k]}, {r[k]}, {t[k]}, k == 0 ? "indeterminate" : "", with_alpha(kGrey, 0.3));
  plot.segments(hx0, hy, hx1, hy, kBlue, 2.2);
  plot.title("Turnbull estimate")
      .subtitle(std::format("{} support intervals; grey boxes: the mass falls somewhere inside, the estimate does not say where", iv.size()))
      .x_label("Time").y_label("Survival probability").y_limits(0, 1.1).x_limits(std::min(0.0, iv.front().lower), x_end);
  return plot;
}

RLayout plot_time_dependent_roc(const std::vector<SurvivalObservation>& observations, const std::vector<double>& marker,
                                const std::vector<double>& horizons, std::vector<double> times) {
  const std::size_t n = observations.size();
  if (n == 0 || marker.size() != n) throw std::invalid_argument("plot_time_dependent_roc: one marker value per observation");
  if (horizons.empty() || horizons.size() > 6) throw std::invalid_argument("plot_time_dependent_roc: one to six horizons");
  // Censoring survival G(t-) from the Kaplan–Meier estimate of the censoring times.
  std::vector<SurvivalObservation> censoring(n);
  for (std::size_t i = 0; i < n; ++i) censoring[i] = {observations[i].time, !observations[i].event};
  const auto gkm = kaplan_meier(censoring);
  const auto g_before = [&](double t) {
    double g = 1;
    for (const auto& p : gkm.points)
      if (p.time < t) g = p.survival;
    return g;
  };
  auto roc = RPlot::create();
  roc.lines({0, 1}, {0, 1}, kLight, 1.0);
  const auto auc_at = [&](double t) {
    DenseMatrix<double> risk(n, 1);
    for (std::size_t i = 0; i < n; ++i) risk(i, 0) = marker[i];
    return time_dependent_auc(observations, risk, {t}).auc[0];
  };
  for (std::size_t h = 0; h < horizons.size(); ++h) {
    const double t = horizons[h];
    double case_total = 0;
    std::size_t controls = 0;
    std::vector<std::pair<double, double>> cuts; // (marker, case weight) for cases; weight < 0 marks a control
    for (std::size_t i = 0; i < n; ++i) {
      if (observations[i].event && observations[i].time <= t) {
        const double w = 1 / g_before(observations[i].time);
        case_total += w;
        cuts.emplace_back(marker[i], w);
      } else if (observations[i].time > t) {
        ++controls;
        cuts.emplace_back(marker[i], -1.0);
      }
    }
    if (case_total == 0 || controls == 0) throw std::invalid_argument("plot_time_dependent_roc: a horizon has no cases or controls");
    // Lower the cut-off through the distinct marker values, from the highest.
    std::ranges::sort(cuts, std::greater<>{}, &std::pair<double, double>::first);
    std::vector<double> fpr{0}, tpr{0};
    double tp = 0, fp = 0;
    for (std::size_t i = 0; i < cuts.size();) {
      const double v = cuts[i].first;
      for (; i < cuts.size() && cuts[i].first == v; ++i) (cuts[i].second < 0 ? fp += 1 : tp += cuts[i].second);
      fpr.push_back(fp / static_cast<double>(controls)), tpr.push_back(tp / case_total);
    }
    roc.lines(fpr, tpr, std::format("t = {:g}: AUC {:.3f}", t, auc_at(t)), graphics::class_color(h), 2.0);
  }
  roc.title("Time-dependent ROC").subtitle("cumulative cases by t against subjects event-free after t")
      .x_label("False-positive rate").y_label("True-positive rate").x_limits(0, 1).y_limits(0, 1.04 + 0.07 * horizons.size())
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  if (times.empty()) times = linspace(*std::ranges::min_element(horizons), *std::ranges::max_element(horizons), 40);
  DenseMatrix<double> risk(n, times.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t k = 0; k < times.size(); ++k) risk(i, k) = marker[i];
  const auto auc = time_dependent_auc(observations, risk, times);
  auto curve = RPlot::create();
  curve.abline_h(0.5, kLight, 1.0).lines(auc.times, auc.auc, "AUC(t)", kBlue, 2.0);
  for (std::size_t h = 0; h < horizons.size(); ++h) curve.points({horizons[h]}, {auc_at(horizons[h])}, graphics::class_color(h), 5);
  curve.title("AUC over time").subtitle("IPCW estimate; 0.5 is no discrimination").x_label("Time").y_label("AUC(t)")
      .y_limits(0.4, 1.0);
  auto layout = RLayout::create(1, 2);
  layout.add(roc).add(curve).size(1150, 500).fit_panels();
  return layout;
}

RPlot plot_survival_calibration(const std::vector<SurvivalObservation>& observations, const std::vector<double>& predicted,
                                double horizon, std::size_t groups) {
  const std::size_t n = observations.size();
  if (n == 0 || predicted.size() != n) throw std::invalid_argument("plot_survival_calibration: one prediction per observation");
  if (groups < 2 || groups > n) throw std::invalid_argument("plot_survival_calibration: groups must be in [2, n]");
  for (double p : predicted)
    if (!(p >= 0 && p <= 1)) throw std::invalid_argument("plot_survival_calibration: predictions must be in [0, 1]");
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::ranges::stable_sort(order, {}, [&](std::size_t i) { return predicted[i]; });
  std::vector<double> px, py, lo, hi;
  for (std::size_t g = 0; g < groups; ++g) {
    const std::size_t a = g * n / groups, b = (g + 1) * n / groups;
    std::vector<SurvivalObservation> obs;
    double mean = 0;
    for (std::size_t k = a; k < b; ++k) obs.push_back(observations[order[k]]), mean += predicted[order[k]];
    mean /= static_cast<double>(b - a);
    const auto km = kaplan_meier(obs);
    double s = 1, se = 0;
    for (const auto& p : km.points)
      if (p.time <= horizon) s = p.survival, se = p.standard_error;
    px.push_back(mean), py.push_back(s);
    lo.push_back(std::max(0.0, s - 1.96 * se)), hi.push_back(std::min(1.0, s + 1.96 * se));
  }
  auto plot = RPlot::create();
  plot.lines({0, 1}, {0, 1}, "perfect calibration", kLight, 1.2);
  plot.segments(px, lo, px, hi, kBlue, 1.5);
  plot.lines(px, py, kBlue, 1.0).points(px, py, "Kaplan–Meier by group", kBlue, 5);
  plot.title(std::format("Calibration at t = {:g}", horizon))
      .subtitle(std::format("{} groups by predicted survival; 95% Greenwood intervals", groups))
      .x_label("Mean predicted survival").y_label("Observed survival (Kaplan–Meier)")
      .x_limits(0, 1).y_limits(0, 1.12).y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"})
      .size(640, 640);
  return plot;
}

RPlot plot_prediction_error(const std::vector<SurvivalObservation>& observations,
                            const std::vector<DenseMatrix<double>>& survival, const std::vector<std::string>& names,
                            const std::vector<double>& times) {
  if (survival.empty() || names.size() != survival.size())
    throw std::invalid_argument("plot_prediction_error: one name per model");
  auto plot = RPlot::create();
  double top = 0;
  std::string subtitle;
  for (std::size_t m = 0; m < survival.size(); ++m) {
    const auto b = brier_score(observations, survival[m], times);
    if (m == 0) {
      plot.lines(b.times, b.null_brier, std::format("Kaplan–Meier (IBS {:.3f})", b.null_integrated), kGrey, 2.0);
      top = std::max(top, *std::ranges::max_element(b.null_brier));
    }
    plot.lines(b.times, b.brier, std::format("{} (IBS {:.3f})", names[m], b.integrated), graphics::class_color(m), 2.0);
    top = std::max(top, *std::ranges::max_element(b.brier));
    subtitle += std::format("{}{} skill {:.1f}%", m ? "; " : "", names[m], 100 * b.explained);
  }
  plot.title("Prediction error").subtitle("Brier score over time; " + subtitle)
      .x_label("Time").y_label("Brier score").y_limits(0, top * (1.15 + 0.1 * survival.size()));
  return plot;
}

RLayout plot_recurrent_events(const std::vector<CountingRecord>& records, const std::vector<int>& ids,
                              const std::vector<int>& groups, const std::vector<std::string>& labels,
                              std::size_t max_subjects) {
  constexpr auto who = "plot_recurrent_events";
  const std::size_t n = records.size();
  if (n == 0 || ids.size() != n) throw std::invalid_argument("plot_recurrent_events: one id per record");
  const auto levels = levels_of(groups, n, who);
  // Event chart: one row per subject, ordered by group then follow-up length.
  struct Subject { int id; int group; double start, stop; std::vector<double> events; bool censored; };
  std::map<int, Subject> subjects;
  for (std::size_t i = 0; i < n; ++i) {
    auto [it, fresh] = subjects.try_emplace(ids[i], Subject{ids[i], groups.empty() ? 0 : groups[i], records[i].start, records[i].stop, {}, false});
    auto& s = it->second;
    s.start = std::min(s.start, records[i].start);
    if (records[i].stop >= s.stop) s.stop = records[i].stop, s.censored = !records[i].event;
    if (records[i].event) s.events.push_back(records[i].stop);
  }
  std::vector<Subject> shown;
  for (const auto& [_, s] : subjects) {
    if (shown.size() == max_subjects) break;
    shown.push_back(s);
  }
  std::ranges::stable_sort(shown, [](const Subject& a, const Subject& b) {
    return a.group != b.group ? a.group < b.group : a.stop < b.stop;
  });
  auto chart = RPlot::create();
  double tmax = 0;
  for (const auto& r : records) tmax = std::max(tmax, r.stop);
  std::vector<std::vector<double>> x0(levels.size()), x1(levels.size()), yy(levels.size()), ex(levels.size()), ey(levels.size());
  std::vector<double> cx, cy;
  for (std::size_t k = 0; k < shown.size(); ++k) {
    const auto& s = shown[k];
    const std::size_t g = static_cast<std::size_t>(std::ranges::find(levels, s.group) - levels.begin());
    const double y = static_cast<double>(k + 1);
    x0[g].push_back(s.start), x1[g].push_back(s.stop), yy[g].push_back(y);
    for (double e : s.events) ex[g].push_back(e), ey[g].push_back(y);
    if (s.censored) cx.push_back(s.stop), cy.push_back(y);
  }
  for (std::size_t g = 0; g < levels.size(); ++g) {
    const auto color = graphics::class_color(g);
    if (!x0[g].empty()) chart.segments(x0[g], yy[g], x1[g], yy[g], with_alpha(color, 0.5), 1.2);
    if (!ex[g].empty()) chart.points(ex[g], ey[g], level_label(labels, levels, g, who), color, 3);
  }
  if (!cx.empty()) chart.points(cx, cy, with_alpha(kInk, 0.5), 1.5);
  chart.title("Event chart")
      .subtitle(std::format("{} of {} subjects; dots: events, line: follow-up", shown.size(), subjects.size()))
      .x_label("Time").y_label("Subject").x_limits(0, tmax).y_limits(0, static_cast<double>(shown.size()) * (1.08 + 0.06 * levels.size()) + 1);
  auto mcf = RPlot::create();
  double top = 0;
  for (std::size_t g = 0; g < levels.size(); ++g) {
    std::vector<SurvivalObservation> obs;
    NelsonAalenOptions opt;
    for (std::size_t i = 0; i < n; ++i)
      if (groups.empty() || groups[i] == levels[g]) obs.push_back({records[i].stop, records[i].event}), opt.entry.push_back(records[i].start);
    const auto est = nelson_aalen(obs, opt);
    const auto color = graphics::class_color(g);
    std::vector<double> t{0}, h, lo{0}, hi{0};
    for (const auto& p : est) t.push_back(p.time), h.push_back(p.cumulative_hazard), lo.push_back(std::min(p.lower, p.cumulative_hazard)), hi.push_back(std::max(p.upper, p.cumulative_hazard));
    step_band(mcf, t, lo, hi, tmax, with_alpha(color, 0.15));
    const auto [x, y] = step_xy({t.begin() + 1, t.end()}, h, 0.0, tmax);
    mcf.lines(x, y, level_label(labels, levels, g, who), color, 2.0);
    top = std::max(top, *std::ranges::max_element(hi));
  }
  mcf.title("Mean cumulative function").subtitle("expected events per subject by time t; Poisson-type 95% bands")
      .x_label("Time").y_label("Mean number of events").y_limits(0, top * (1.08 + 0.08 * levels.size())).x_limits(0, tmax);
  auto layout = RLayout::create(1, 2);
  layout.add(chart).add(mcf).size(1250, 520).fit_panels();
  return layout;
}

} // namespace datamunge::stats
