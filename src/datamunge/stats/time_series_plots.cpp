/// @file time_series_plots.cpp
/// @brief Forecast fans, correlograms, residual diagnostics, root plots, decompositions, seasonal
/// and lag plots, and exponential-smoothing components.

#include <datamunge/stats/time_series_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/algebra/polynomial_roots.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/time_series.hpp>
#include <datamunge/stats/unit_root.hpp>
#include <datamunge/stats/ks_test.hpp>
#include <datamunge/plot/interval_layers.hpp>
#include <datamunge/stats/garch.hpp>
#include <datamunge/stats/lomb_scargle.hpp>
#include <datamunge/stats/spectral_density.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

std::vector<double> index_axis(std::size_t from, std::size_t count) {
  std::vector<double> t(count);
  for (std::size_t i = 0; i < count; ++i) t[i] = static_cast<double>(from + i);
  return t;
}

std::size_t default_lag(std::size_t n, std::size_t max_lag) {
  if (max_lag > 0) return max_lag;
  return std::max<std::size_t>(1, std::min<std::size_t>(static_cast<std::size_t>(10 * std::log10(static_cast<double>(n))), n - 1));
}

/// Stems from zero at lags first, first + 1, … with ±1.96/√n bounds.
RPlot correlogram(const std::vector<double>& values, std::size_t first, std::size_t n, const std::string& title,
                  const std::string& label) {
  auto p = RPlot::create();
  const double bound = 1.96 / std::sqrt(static_cast<double>(n));
  std::vector<double> x0, y0, y1;
  for (std::size_t k = 0; k < values.size(); ++k) x0.push_back(static_cast<double>(first + k)), y0.push_back(0), y1.push_back(values[k]);
  p.abline_h(0, kLight, 1.0).abline_h(bound, kRed, 1.0).abline_h(-bound, kRed, 1.0);
  p.segments(x0, y0, x0, y1, kBlue, 3.0);
  double lo = -bound, hi = bound;
  for (double v : values) lo = std::min(lo, v), hi = std::max(hi, v);
  p.title(title).subtitle(std::format("red: ±1.96/√n = ±{:.3f}", bound)).x_label("Lag").y_label(label)
      .y_limits(std::min(-0.2, lo - 0.08), std::max(0.2, hi + 0.08)).x_limits(static_cast<double>(first) - 0.6, static_cast<double>(first + values.size()) - 0.4);
  return p;
}

std::vector<double> finite_only(const std::vector<double>& v) {
  std::vector<double> out;
  for (double x : v)
    if (std::isfinite(x)) out.push_back(x);
  return out;
}

} // namespace

RPlot plot_forecast(const std::vector<double>& history, const std::vector<double>& mean,
                    const std::vector<double>& standard_error, const std::vector<double>& levels, std::size_t show_last) {
  const std::size_t n = history.size(), h = mean.size();
  if (n == 0 || h == 0 || standard_error.size() != h)
    throw std::invalid_argument("plot_forecast: need a history and one standard error per forecast");
  for (double s : standard_error)
    if (!(s >= 0)) throw std::invalid_argument("plot_forecast: standard errors must be nonnegative");
  auto sorted = levels;
  std::ranges::sort(sorted, std::greater<>{});
  for (double l : sorted)
    if (!(l > 0 && l < 1)) throw std::invalid_argument("plot_forecast: levels must be in (0, 1)");
  const std::size_t from = show_last == 0 || show_last >= n ? 0 : n - show_last;
  auto plot = RPlot::create();
  double y_lo = *std::min_element(history.begin() + static_cast<std::ptrdiff_t>(from), history.end());
  double y_hi = *std::max_element(history.begin() + static_cast<std::ptrdiff_t>(from), history.end());
  const auto future = index_axis(n + 1, h);
  // Bands start at the last observation so the fan joins the history.
  std::vector<double> bx{static_cast<double>(n)};
  bx.insert(bx.end(), future.begin(), future.end());
  for (std::size_t k = 0; k < sorted.size(); ++k) {
    const double z = random::normal_quantile(0.5 + sorted[k] / 2);
    std::vector<double> lo{history.back()}, hi{history.back()};
    for (std::size_t i = 0; i < h; ++i) lo.push_back(mean[i] - z * standard_error[i]), hi.push_back(mean[i] + z * standard_error[i]);
    y_lo = std::min(y_lo, *std::ranges::min_element(lo)), y_hi = std::max(y_hi, *std::ranges::max_element(hi));
    const double shade = 0.15 + 0.2 * static_cast<double>(k) / static_cast<double>(std::max<std::size_t>(1, sorted.size() - 1));
    plot.ribbon(bx, lo, hi, with_alpha(kBlue, shade));
  }
  plot.lines(index_axis(from + 1, n - from), {history.begin() + static_cast<std::ptrdiff_t>(from), history.end()}, "observed", kInk, 1.6);
  std::vector<double> my{history.back()};
  my.insert(my.end(), mean.begin(), mean.end());
  plot.lines(bx, my, "forecast", kBlue, 2.2);
  std::string bands;
  for (std::size_t k = sorted.size(); k-- > 0;) bands += std::format("{}{:.0f}%", bands.empty() ? "" : " and ", 100 * sorted[k]);
  // Headroom above the data for the legend.
  const double span = std::max(y_hi - y_lo, 1e-12);
  plot.title("Forecast").subtitle(std::format("{} normal prediction intervals, {} steps ahead", bands, h))
      .x_label("Time").y_label("Value").y_limits(y_lo - 0.04 * span, y_hi + 0.3 * span);
  return plot;
}

RPlot plot_forecast(const ARIMA& fit, const std::vector<double>& history, std::size_t horizon,
                    const std::vector<double>& levels) {
  if (history.size() != fit.observations()) throw std::invalid_argument("plot_forecast: history length differs from the fit's");
  const auto [mean, se] = fit.forecast_with_intervals(horizon);
  auto p = plot_forecast(history, mean, se, levels);
  const auto& o = fit.options();
  p.title(o.seasonal_period ? std::format("ARIMA({},{},{})({},{},{})[{}] forecast", o.p, o.d, o.q, o.seasonal_p, o.seasonal_d, o.seasonal_q, o.seasonal_period)
                            : std::format("ARIMA({},{},{}) forecast", o.p, o.d, o.q));
  return p;
}

RPlot plot_forecast(const ExactArimaFit& fit, const std::vector<double>& history, std::size_t horizon,
                    const std::vector<double>& levels) {
  if (!fit.regression.empty()) throw std::invalid_argument("plot_forecast: fits with regressors need future regressors");
  const auto f = forecast_arima_exact(fit, horizon);
  auto p = plot_forecast(history, f.mean, f.standard_error, levels);
  const auto& o = fit.order;
  p.title(o.period ? std::format("ARIMA({},{},{})({},{},{})[{}] forecast", o.p, o.d, o.q, o.seasonal_p, o.seasonal_d, o.seasonal_q, o.period)
                   : std::format("ARIMA({},{},{}) forecast", o.p, o.d, o.q));
  return p;
}

RPlot plot_forecast(const StructuralFit& fit, const std::vector<double>& history, std::size_t horizon,
                    const std::vector<double>& levels) {
  const auto f = forecast_structural(fit, horizon);
  auto p = plot_forecast(history, f.mean, f.standard_error, levels);
  static constexpr const char* names[] = {"Local level", "Local linear trend", "Basic structural model"};
  p.title(std::format("{} forecast", names[static_cast<int>(fit.model)]));
  return p;
}

RPlot plot_forecast(const ExponentialSmoothing& fit, const std::vector<double>& history, std::size_t horizon,
                    const std::vector<double>& levels) {
  if (history.size() != fit.observations()) throw std::invalid_argument("plot_forecast: history length differs from the fit's");
  auto p = plot_forecast(history, fit.forecast(horizon), fit.forecast_standard_errors(horizon), levels);
  const auto& o = fit.options();
  const char* trend = o.trend == TrendType::None ? "N" : o.trend == TrendType::Additive ? "A" : "Ad";
  const char* season = o.seasonal == SeasonalType::None ? "N" : o.seasonal == SeasonalType::Additive ? "A" : "M";
  p.title(std::format("ETS(A,{},{}) forecast", trend, season));
  return p;
}

RLayout plot_time_series(const std::vector<double>& x, std::size_t max_lag, const std::string& name) {
  const std::size_t n = x.size();
  if (n < 3) throw std::invalid_argument("plot_time_series: need at least three values");
  const std::size_t lags = std::min(default_lag(n, max_lag), n - 1);
  auto series = RPlot::create();
  series.lines(index_axis(1, n), x, kInk, 1.5).title(name).subtitle(std::format("n = {}", n)).x_label("Time").y_label("Value");
  const auto r = acf(x, lags);
  const auto pr = pacf(x, lags);
  auto layout = RLayout::create(3, 1);
  layout.add(series)
      .add(correlogram({r.begin() + 1, r.end()}, 1, n, "Autocorrelation", "ACF"))
      .add(correlogram(pr, 1, n, "Partial autocorrelation", "PACF"))
      .size(900, 900).fit_panels();
  return layout;
}

RLayout plot_residual_diagnostics(const std::vector<double>& residuals, std::size_t fitdf, std::size_t max_lag) {
  const auto r = finite_only(residuals);
  const std::size_t n = r.size();
  if (n < 3) throw std::invalid_argument("plot_residual_diagnostics: need at least three finite residuals");
  const std::size_t lags = std::min(default_lag(n, max_lag), n - 1);
  if (lags <= fitdf) throw std::invalid_argument("plot_residual_diagnostics: max_lag must exceed fitdf");
  const double mean = std::accumulate(r.begin(), r.end(), 0.0) / static_cast<double>(n);
  double ss = 0;
  for (double v : r) ss += (v - mean) * (v - mean);
  const double sd = std::sqrt(ss / static_cast<double>(n - 1));
  std::vector<double> z(n);
  for (std::size_t i = 0; i < n; ++i) z[i] = (r[i] - mean) / sd;
  auto time = RPlot::create();
  std::vector<double> ox, oy;
  for (std::size_t i = 0; i < n; ++i)
    if (std::abs(z[i]) > 3) ox.push_back(static_cast<double>(i + 1)), oy.push_back(z[i]);
  time.abline_h(0, kLight, 1.0).abline_h(2, kLight, 1.0).abline_h(-2, kLight, 1.0);
  time.lines(index_axis(1, n), z, kBlue, 1.0);
  if (!ox.empty()) time.points(ox, oy, kRed, 4);
  time.title("Standardized residuals").subtitle(std::format("{} beyond ±3 (red)", ox.size())).x_label("Time").y_label("Residual / sd");
  const auto a = acf(r, lags);
  auto corr = correlogram({a.begin() + 1, a.end()}, 1, n, "Residual ACF", "ACF");
  auto sorted = z;
  std::ranges::sort(sorted);
  std::vector<double> q(n);
  for (std::size_t i = 0; i < n; ++i) q[i] = random::normal_quantile((static_cast<double>(i) + 0.625) / (static_cast<double>(n) + 0.25));
  auto qq = RPlot::create();
  const double lim = std::max({std::abs(q.front()), std::abs(q.back()), std::abs(sorted.front()), std::abs(sorted.back())}) * 1.05;
  qq.lines({-lim, lim}, {-lim, lim}, kRed, 1.2).points(q, sorted, kPoint, 3);
  qq.title("Normal QQ").subtitle("standardized residuals against normal quantiles").x_label("Normal quantile").y_label("Residual quantile");
  std::vector<double> lx, lp;
  for (std::size_t k = fitdf + 1; k <= lags; ++k) {
    lx.push_back(static_cast<double>(k));
    lp.push_back(ljung_box_test(r, k, fitdf).p_value);
  }
  auto lb = RPlot::create();
  lb.abline_h(0.05, kRed, 1.0).points(lx, lp, kBlue, 4);
  const auto below = std::ranges::count_if(lp, [](double p) { return p < 0.05; });
  lb.title("Ljung–Box test").subtitle(std::format("p-values by lag (df = lag − {}); {} below 0.05 (red line)", fitdf, below))
      .x_label("Lag").y_label("p-value").y_limits(0, 1.05).x_limits(0.5, static_cast<double>(lags) + 0.5);
  auto layout = RLayout::create(2, 2);
  layout.add(time).add(corr).add(qq).add(lb).size(1150, 820).fit_panels();
  return layout;
}

RLayout plot_unit_roots(const std::vector<double>& ar, const std::vector<double>& ma) {
  const auto panel = [](const std::vector<double>& c, double sign, const std::string& title) {
    // Inverse roots of 1 + sign·Σ c_i z^i are the roots of z^k + sign·Σ c_i z^(k-i).
    std::size_t k = c.size();
    while (k > 0 && c[k - 1] == 0) --k;
    auto p = RPlot::create();
    const auto circle = linspace(0, 2 * std::numbers::pi, 241);
    std::vector<double> cx, cy;
    for (double a : circle) cx.push_back(std::cos(a)), cy.push_back(std::sin(a));
    p.lines(cx, cy, kGrey, 1.2).abline_h(0, kLight, 0.8).abline_v(0, kLight, 0.8);
    double largest = 0;
    if (k > 0) {
      std::vector<double> coeffs(k + 1);
      coeffs[k] = 1;
      for (std::size_t i = 1; i <= k; ++i) coeffs[k - i] = sign * c[i - 1];
      const auto roots = algebra::complex_roots(algebra::Polynomial(coeffs));
      std::vector<double> rx, ry, ox, oy;
      for (const auto& r : roots) {
        const double m = std::hypot(r.re, r.im);
        largest = std::max(largest, m);
        (m < 1 ? rx : ox).push_back(r.re);
        (m < 1 ? ry : oy).push_back(r.im);
      }
      if (!rx.empty()) p.points(rx, ry, "inside", kBlue, 5);
      if (!ox.empty()) p.points(ox, oy, "on or outside", kRed, 5);
    }
    const double lim = std::max(1.15, largest * 1.1);
    p.title(title).subtitle(k == 0 ? std::string("no roots") : std::format("{} inverse roots; largest modulus {:.3f}", k, largest))
        .x_label("Real").y_label("Imaginary").x_limits(-lim, lim).y_limits(-lim, lim).aspect(1.0);
    return p;
  };
  auto layout = RLayout::create(1, 2);
  layout.add(panel(ar, -1.0, "Inverse AR roots")).add(panel(ma, 1.0, "Inverse MA roots")).size(1000, 520).fit_panels();
  return layout;
}

RLayout plot_decomposition(const std::vector<double>& y, const std::vector<std::vector<double>>& components,
                           const std::vector<std::string>& names) {
  const std::size_t n = y.size();
  if (n < 2 || components.empty() || names.size() != components.size())
    throw std::invalid_argument("plot_decomposition: need a series and one name per component");
  std::vector<const std::vector<double>*> rows{&y};
  for (const auto& c : components) {
    if (c.size() != n) throw std::invalid_argument("plot_decomposition: every component must have the series' length");
    rows.push_back(&c);
  }
  // One bar height for all panels: 80% of the smallest panel range.
  std::vector<std::pair<double, double>> range;
  double bar = std::numeric_limits<double>::infinity();
  for (const auto* r : rows) {
    const auto f = finite_only(*r);
    const auto [lo, hi] = f.empty() ? std::pair{0.0, 1.0} : std::pair{*std::ranges::min_element(f), *std::ranges::max_element(f)};
    range.emplace_back(lo, hi);
    bar = std::min(bar, std::max(hi - lo, 1e-12) * 0.8);
  }
  const auto t = index_axis(1, n);
  const double xbar = static_cast<double>(n) * 1.03 + 1;
  auto layout = RLayout::create(rows.size(), 1);
  for (std::size_t k = 0; k < rows.size(); ++k) {
    auto p = RPlot::create();
    const auto [lo, hi] = range[k];
    const double mid = 0.5 * (lo + hi);
    if (k == rows.size() - 1 && names.back() == "remainder") {
      std::vector<double> zero(n, 0.0);
      p.abline_h(0, kLight, 1.0).segments(t, zero, t, *rows[k], kBlue, 1.0);
    } else {
      p.lines(t, *rows[k], k == 0 ? kInk : kBlue, 1.4);
    }
    p.polygon({xbar - 0.006 * n, xbar + 0.006 * n, xbar + 0.006 * n, xbar - 0.006 * n},
              {mid - bar / 2, mid - bar / 2, mid + bar / 2, mid + bar / 2}, kGrey, true);
    p.title(k == 0 ? std::string("Data") : names[k - 1]).x_label(k + 1 == rows.size() ? "Time" : "").y_label("")
        .x_limits(1, xbar + 0.015 * n);
    if (k == 0) p.subtitle(std::format("grey bars all span {:.3g} units", bar));
    layout.add(p);
  }
  layout.size(900, 210 * rows.size() + 60).fit_panels();
  return layout;
}

RLayout plot_decomposition(const std::vector<double>& y, const StlDecomposition& stl) {
  return plot_decomposition(y, {stl.trend, stl.seasonal, stl.remainder}, {"trend", "seasonal", "remainder"});
}

RLayout plot_decomposition(const std::vector<double>& y, const StructuralFit& fit) {
  const std::size_t n = y.size();
  if (fit.smoothed.rows() != n) throw std::invalid_argument("plot_decomposition: series length differs from the fit's");
  std::vector<std::vector<double>> comps;
  std::vector<std::string> names;
  const auto column = [&](std::size_t j) {
    std::vector<double> c(n);
    for (std::size_t i = 0; i < n; ++i) c[i] = fit.smoothed(i, j);
    return c;
  };
  std::size_t j = 0;
  comps.push_back(column(j++)), names.push_back("level");
  if (fit.model != StructuralModel::local_level) comps.push_back(column(j++)), names.push_back("slope");
  std::vector<double> irregular = y;
  for (std::size_t i = 0; i < n; ++i) irregular[i] -= comps[0][i];
  if (fit.model == StructuralModel::basic_seasonal) {
    comps.push_back(column(j++)), names.push_back("seasonal");
    for (std::size_t i = 0; i < n; ++i) irregular[i] -= comps.back()[i];
  }
  comps.push_back(irregular), names.push_back("remainder");
  return plot_decomposition(y, comps, names);
}

RLayout plot_seasonal(const std::vector<double>& x, std::size_t period, const std::vector<std::string>& seasons) {
  if (period < 2) throw std::invalid_argument("plot_seasonal: period must be at least 2");
  if (x.size() < 2 * period) throw std::invalid_argument("plot_seasonal: need at least two cycles");
  if (!seasons.empty() && seasons.size() != period) throw std::invalid_argument("plot_seasonal: one name per season");
  const std::size_t cycles = (x.size() + period - 1) / period;
  std::vector<double> at(period);
  std::vector<std::string> names(period);
  for (std::size_t s = 0; s < period; ++s) at[s] = static_cast<double>(s + 1), names[s] = seasons.empty() ? std::to_string(s + 1) : seasons[s];
  auto lines = RPlot::create();
  for (std::size_t c = 0; c < cycles; ++c) {
    std::vector<double> sx, sy;
    for (std::size_t s = 0; s < period && c * period + s < x.size(); ++s) sx.push_back(at[s]), sy.push_back(x[c * period + s]);
    // Light (early) to dark (late) cycles.
    const double f = cycles > 1 ? static_cast<double>(c) / static_cast<double>(cycles - 1) : 1.0;
    const RGBA color{static_cast<unsigned char>(186 - 150 * f), static_cast<unsigned char>(208 - 120 * f), static_cast<unsigned char>(250 - 15 * f), 1.0};
    if (sx.size() >= 2) lines.lines(sx, sy, color, 1.5);
    lines.points(sx, sy, color, 2.5);
  }
  lines.x_ticks(at, names).title("Seasonal plot").subtitle(std::format("{} cycles, light (first) to dark (last)", cycles))
      .x_label("Season").y_label("Value");
  auto sub = RPlot::create();
  for (std::size_t s = 0; s < period; ++s) {
    std::vector<double> sx, sy;
    for (std::size_t c = 0; c * period + s < x.size(); ++c) {
      sx.push_back(at[s] - 0.35 + 0.7 * static_cast<double>(c) / static_cast<double>(std::max<std::size_t>(1, cycles - 1)));
      sy.push_back(x[c * period + s]);
    }
    const double m = std::accumulate(sy.begin(), sy.end(), 0.0) / static_cast<double>(sy.size());
    sub.lines(sx, sy, kBlue, 1.2).segments({at[s] - 0.4}, {m}, {at[s] + 0.4}, {m}, kRed, 2.2);
  }
  sub.x_ticks(at, names).title("Seasonal subseries").subtitle("each season across cycles; red: season mean")
      .x_label("Season").y_label("Value").x_limits(0.4, static_cast<double>(period) + 0.6);
  auto layout = RLayout::create(1, 2);
  layout.add(lines).add(sub).size(1200, 470).fit_panels();
  return layout;
}

RLayout plot_lags(const std::vector<double>& x, std::size_t lags) {
  const std::size_t n = x.size();
  if (lags == 0 || lags + 1 >= n) throw std::invalid_argument("plot_lags: need 1 ≤ lags < n − 1");
  const auto r = acf(x, lags);
  const std::size_t cols = lags <= 3 ? lags : lags == 4 ? 2 : 3, rows = (lags + cols - 1) / cols;
  const auto [lo, hi] = std::ranges::minmax(x);
  const double pad = 0.05 * (hi - lo + 1e-12);
  auto layout = RLayout::create(rows, cols);
  for (std::size_t k = 1; k <= lags; ++k) {
    std::vector<double> a(x.begin(), x.end() - static_cast<std::ptrdiff_t>(k)), b(x.begin() + static_cast<std::ptrdiff_t>(k), x.end());
    auto p = RPlot::create();
    p.lines({lo, hi}, {lo, hi}, kLight, 1.0).points(a, b, kPoint, 2.5);
    p.title(std::format("Lag {}", k)).subtitle(std::format("r = {:.2f}", r[k])).x_label(std::format("x(t − {})", k)).y_label("x(t)")
        .x_limits(lo - pad, hi + pad).y_limits(lo - pad, hi + pad);
    layout.add(p);
  }
  layout.size(330 * cols, 320 * rows).fit_panels();
  return layout;
}

RLayout plot_ets_components(const ExponentialSmoothing& fit, const std::vector<double>& history) {
  const std::size_t n = history.size();
  if (n != fit.observations()) throw std::invalid_argument("plot_ets_components: history length differs from the fit's");
  const auto& c = fit.components();
  const auto& o = fit.options();
  const auto t = index_axis(1, n);
  std::vector<RPlot> panels;
  auto data = RPlot::create();
  data.lines(t, history, "observed", kInk, 1.4).lines(t, fit.fitted_values(), "one-step fitted", kRed, 1.4);
  data.title("Data and fitted values").subtitle(std::format("α = {:.3f}{}{}{}", fit.alpha(),
                                                             o.trend != TrendType::None ? std::format(", β = {:.3f}", fit.beta()) : "",
                                                             o.trend == TrendType::AdditiveDamped ? std::format(", φ = {:.3f}", fit.phi()) : "",
                                                             o.seasonal != SeasonalType::None ? std::format(", γ = {:.3f}", fit.gamma()) : ""))
      .x_label("").y_label("Value");
  {
    const auto [lo, hi] = std::ranges::minmax(history);
    data.y_limits(lo - 0.04 * (hi - lo), hi + 0.35 * (hi - lo));
  }
  panels.push_back(data);
  const auto state_panel = [&](const std::vector<double>& v, const std::string& title, const std::string& label) {
    std::vector<double> x, y;
    for (std::size_t i = 0; i < n; ++i)
      if (std::isfinite(v[i])) x.push_back(t[i]), y.push_back(v[i]);
    auto p = RPlot::create();
    p.lines(x, y, kBlue, 1.6).title(title).x_label("").y_label(label);
    return p;
  };
  panels.push_back(state_panel(c.level, "Level", "level"));
  if (o.trend != TrendType::None) panels.push_back(state_panel(c.trend, "Trend (slope per step)", "slope"));
  if (o.seasonal != SeasonalType::None)
    panels.push_back(state_panel(c.season, o.seasonal == SeasonalType::Additive ? "Seasonal term" : "Seasonal factor", "season"));
  // Shared time axis: the warm-up states are missing, so set the limits explicitly.
  for (auto& p : panels) p.x_limits(0, static_cast<double>(n) + 1);
  panels.back().x_label("Time");
  auto layout = RLayout::create(panels.size(), 1);
  for (const auto& p : panels) layout.add(p);
  layout.size(900, 200 * panels.size() + 80).fit_panels();
  return layout;
}

RLayout plot_volatility(const GarchFit& fit, const std::vector<double>& y, std::size_t horizon, std::size_t max_lag) {
  const std::size_t n = y.size();
  if (fit.conditional_variance.size() != n || fit.standardized_residuals.size() != n || n < 3)
    throw std::invalid_argument("plot_volatility: y must be the series the fit was made on");
  const auto t = index_axis(1, n);
  std::vector<double> sd(n), lo(n), hi(n);
  for (std::size_t i = 0; i < n; ++i) {
    sd[i] = std::sqrt(fit.conditional_variance[i]);
    lo[i] = fit.mu - 2 * sd[i], hi[i] = fit.mu + 2 * sd[i];
  }
  auto returns = RPlot::create();
  returns.polygon([&] { auto x = t; x.insert(x.end(), t.rbegin(), t.rend()); return x; }(),
                  [&] { auto v = hi; v.insert(v.end(), lo.rbegin(), lo.rend()); return v; }(), with_alpha(kBlue, 0.25), true);
  returns.lines(t, y, kInk, 0.8);
  std::size_t outside = 0;
  for (std::size_t i = 0; i < n; ++i) outside += y[i] < lo[i] || y[i] > hi[i];
  returns.title("Returns with ±2 conditional sd")
      .subtitle(std::format("{:.1f}% outside the band", 100.0 * static_cast<double>(outside) / static_cast<double>(n)))
      .x_label("Time").y_label("Return");

  const bool stationary = fit.persistence < 1;
  const double uncond = stationary ? std::sqrt(fit.unconditional_variance) : std::numeric_limits<double>::quiet_NaN();
  auto vol = RPlot::create();
  if (stationary) vol.abline_h(uncond, kGrey, 1.0);
  vol.lines(t, sd, "fitted", kBlue, 1.0);
  double vmax = *std::ranges::max_element(sd);
  if (horizon > 0) {
    const auto f = forecast_garch_variance(fit, horizon);
    std::vector<double> ft{static_cast<double>(n)}, fs{sd.back()};
    for (std::size_t h = 0; h < f.size(); ++h) ft.push_back(static_cast<double>(n + h + 1)), fs.push_back(std::sqrt(f[h]));
    vol.lines(ft, fs, "forecast", kRed, 1.4);
    vmax = std::max(vmax, *std::ranges::max_element(fs));
  }
  vol.title("Conditional standard deviation")
      .subtitle(stationary ? std::format("grey: unconditional sd {:.3g}; persistence {:.3f}", uncond, fit.persistence)
                           : std::format("persistence {:.3f} (no unconditional variance)", fit.persistence))
      .x_label("Time").y_label("σ").y_limits(0, vmax * 1.3);

  // News impact: other lags at the unconditional (or sample) variance.
  double base = stationary ? fit.unconditional_variance : 0.0;
  if (!stationary) {
    for (double v : fit.conditional_variance) base += v;
    base /= static_cast<double>(n);
  }
  double other = fit.omega;
  for (std::size_t i = 1; i < fit.alpha.size(); ++i) other += fit.alpha[i] * base;
  for (double b : fit.beta) other += b * base;
  const double a1 = fit.alpha.empty() ? 0.0 : fit.alpha[0];
  const double range = 4 * std::sqrt(base);
  const auto e = linspace(-range, range, 161);
  std::vector<double> ni(e.size());
  for (std::size_t i = 0; i < e.size(); ++i) ni[i] = other + a1 * e[i] * e[i];
  auto news = RPlot::create();
  news.abline_h(base, kGrey, 1.0).abline_v(0, kLight, 1.0).lines(e, ni, kBlue, 1.6);
  news.title("News-impact curve").subtitle(std::format("next variance; α1 = {:.3f}, grey: baseline {:.3g}", a1, base))
      .x_label("Shock ε (today)").y_label("σ² (tomorrow)").y_limits(0, *std::ranges::max_element(ni) * 1.08);

  const auto& z = fit.standardized_residuals;
  const std::size_t lags = std::min(default_lag(n, max_lag), n - 1);
  const auto az = acf(z, lags);
  auto acf_z = correlogram({az.begin() + 1, az.end()}, 1, n, "ACF of standardized residuals", "ACF");
  std::vector<double> z2(n);
  for (std::size_t i = 0; i < n; ++i) z2[i] = z[i] * z[i];
  const auto az2 = acf(z2, lags);
  auto acf_z2 = correlogram({az2.begin() + 1, az2.end()}, 1, n, "ACF of squared standardized residuals", "ACF");
  const std::size_t lm_lags = std::min<std::size_t>(5, n / 4);
  if (lm_lags > 0) {
    const auto lm = arch_lm_test(z, lm_lags);
    acf_z2.subtitle(std::format("ARCH-LM ({} lags) = {:.2f}, p = {:.3f}", lm_lags, lm.lm, lm.lm_p_value));
  }
  auto sorted = z;
  std::ranges::sort(sorted);
  std::vector<double> q(n);
  for (std::size_t i = 0; i < n; ++i) q[i] = random::normal_quantile((static_cast<double>(i) + 0.625) / (static_cast<double>(n) + 0.25));
  // Reference line over the normal-quantile range only, so heavy tails do not stretch the x axis.
  const double lim = std::max(std::abs(q.front()), std::abs(q.back())) * 1.05;
  auto qq = RPlot::create();
  qq.lines({-lim, lim}, {-lim, lim}, kRed, 1.2).points(q, sorted, kPoint, 3);
  double m4 = 0;
  for (double v : z) m4 += v * v * v * v;
  qq.title("Normal QQ of standardized residuals")
      .subtitle(std::format("kurtosis {:.2f} (normal: 3)", m4 / static_cast<double>(n)))
      .x_label("Normal quantile").y_label("Residual quantile");

  auto layout = RLayout::create(2, 3);
  layout.add(returns).add(vol).add(news).add(acf_z).add(acf_z2).add(qq).size(1500, 860).fit_panels();
  return layout;
}

RLayout plot_impulse_responses(const VarImpulseResponse& irf, const std::vector<std::string>& names) {
  if (irf.responses.empty()) throw std::invalid_argument("plot_impulse_responses: no responses");
  const std::size_t K = irf.responses[0].rows();
  if (names.size() != K) throw std::invalid_argument("plot_impulse_responses: need one name per variable");
  const std::size_t H = irf.responses.size();
  const bool bands = irf.lower.size() == H && irf.upper.size() == H;
  const auto h = index_axis(0, H);
  auto layout = RLayout::create(K, K);
  for (std::size_t i = 0; i < K; ++i)
    for (std::size_t j = 0; j < K; ++j) {
      std::vector<double> mid(H), lo(H), hi(H);
      for (std::size_t s = 0; s < H; ++s) {
        mid[s] = irf.responses[s](i, j);
        lo[s] = bands ? irf.lower[s](i, j) : mid[s];
        hi[s] = bands ? irf.upper[s](i, j) : mid[s];
      }
      auto p = RPlot::create();
      p.abline_h(0, kGrey, 1.0);
      if (bands) {
        auto px = h, py = hi;
        px.insert(px.end(), h.rbegin(), h.rend());
        py.insert(py.end(), lo.rbegin(), lo.rend());
        p.polygon(px, py, with_alpha(kBlue, 0.22), true);
      }
      p.lines(h, mid, kBlue, 1.8);
      p.title(std::format("{} → {}", names[j], names[i]))
          .x_label(i + 1 == K ? "Horizon" : "")
          .y_label(j == 0 ? std::format("response of {}", names[i]) : "")
          .x_limits(0, static_cast<double>(H - 1));
      if (i == 0 && j == 0)
        p.subtitle(std::format("{} shocks{}", irf.orthogonalized ? "orthogonalized (one sd)" : "unit",
                               bands ? std::format("; {:.0f}% bands", 100 * irf.coverage) : ""));
      layout.add(p);
    }
  layout.size(static_cast<int>(330 * K + 80), static_cast<int>(270 * K + 40)).fit_panels();
  return layout;
}

RLayout plot_variance_decomposition(const std::vector<linalg::DenseMatrix<double>>& shares,
                                    const std::vector<std::string>& names) {
  if (shares.empty()) throw std::invalid_argument("plot_variance_decomposition: no horizons");
  const std::size_t K = shares[0].rows(), H = shares.size();
  if (names.size() != K) throw std::invalid_argument("plot_variance_decomposition: need one name per variable");
  auto layout = RLayout::create(1, K);
  for (std::size_t i = 0; i < K; ++i) {
    auto p = RPlot::create();
    std::vector<std::vector<double>> values(K, std::vector<double>(H));
    std::vector<std::string> labels;
    std::vector<RGBA> colors;
    for (std::size_t j = 0; j < K; ++j) {
      for (std::size_t s = 0; s < H; ++s) values[j][s] = shares[s](i, j);
      labels.push_back(std::format("shock {}", names[j]));
      colors.push_back(graphics::class_color(j));
    }
    p.stacked_bars(index_axis(1, H), values, labels, colors, 0.8);
    p.title(std::format("Variance of {}", names[i]))
        .subtitle(std::format("{}-step: {:.0f}% own shock", H, 100 * shares[H - 1](i, i)))
        .x_label("Horizon").y_label(i == 0 ? "Share of forecast-error variance" : "")
        .x_limits(0.4, static_cast<double>(H) + 0.6).y_limits(0, 1.28)
        .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
    layout.add(p);
  }
  layout.size(static_cast<int>(420 * K + 60), 440).fit_panels();
  return layout;
}

namespace {

RPlot ccf_panel(const std::vector<double>& x, const std::vector<double>& y, std::size_t lags, const std::string& title) {
  const auto r = ccf(x, y, lags);
  const std::size_t n = x.size();
  const double bound = 1.96 / std::sqrt(static_cast<double>(n));
  std::vector<double> k(r.size()), zero(r.size(), 0.0);
  std::size_t best = 0;
  for (std::size_t i = 0; i < r.size(); ++i) {
    k[i] = static_cast<double>(i) - static_cast<double>(lags);
    if (std::abs(r[i]) > std::abs(r[best])) best = i;
  }
  auto p = RPlot::create();
  p.abline_h(0, kLight, 1.0).abline_v(0, kLight, 1.0).abline_h(bound, kRed, 1.0).abline_h(-bound, kRed, 1.0);
  p.segments(k, zero, k, r, kBlue, 3.0);
  double lo = -bound, hi = bound;
  for (double v : r) lo = std::min(lo, v), hi = std::max(hi, v);
  p.title(title)
      .subtitle(std::format("largest |r| = {:.2f} at lag {}; red: ±{:.3f}", r[best], k[best], bound))
      .x_label("Lag k").y_label("CCF")
      .y_limits(std::min(-0.2, lo - 0.08), std::max(0.2, hi + 0.08))
      .x_limits(-static_cast<double>(lags) - 0.6, static_cast<double>(lags) + 0.6);
  return p;
}

} // namespace

RLayout plot_cross_correlation(const std::vector<double>& x, const std::vector<double>& y, std::size_t max_lag,
                               const std::array<std::string, 2>& names, std::size_t prewhiten_order) {
  if (x.size() != y.size()) throw std::invalid_argument("plot_cross_correlation: series must have the same length");
  const std::size_t n = x.size();
  if (n < 3) throw std::invalid_argument("plot_cross_correlation: need at least three observations");
  const std::size_t lags = std::min(default_lag(n, max_lag), n - 1);
  auto raw = ccf_panel(x, y, lags, std::format("CCF: {}(t + k) and {}(t)", names[0], names[1]));
  raw.x_label(std::format("Lag k (negative: {} leads)", names[0]));
  if (prewhiten_order == 0) {
    auto layout = RLayout::create(1, 1);
    layout.add(raw).size(760, 440).fit_panels();
    return layout;
  }
  const auto phi = yule_walker(x, prewhiten_order);
  const std::size_t p = phi.size();
  if (n - p < 3 || lags >= n - p) throw std::invalid_argument("plot_cross_correlation: series too short for the filter");
  std::vector<double> a, b;
  for (std::size_t t = p; t < n; ++t) {
    double u = x[t], v = y[t];
    for (std::size_t j = 1; j <= p; ++j) u -= phi[j - 1] * x[t - j], v -= phi[j - 1] * y[t - j];
    a.push_back(u), b.push_back(v);
  }
  auto white = ccf_panel(a, b, lags, std::format("After AR({}) prewhitening of {}", p, names[0]));
  white.x_label(std::format("Lag k (negative: {} leads)", names[0]));
  auto layout = RLayout::create(1, 2);
  layout.add(raw).add(white).size(1300, 460).fit_panels();
  return layout;
}

RPlot plot_spectrum(const std::vector<SpectralEstimate>& estimates, const std::vector<std::string>& labels, bool decibels,
                    std::optional<std::size_t> band) {
  if (estimates.empty()) throw std::invalid_argument("plot_spectrum: no estimates");
  if (labels.size() != estimates.size()) throw std::invalid_argument("plot_spectrum: need one label per estimate");
  if (band && *band >= estimates.size()) throw std::invalid_argument("plot_spectrum: band index out of range");
  const auto scale = [&](double v) {
    if (!decibels) return v;
    if (!(v > 0)) throw std::invalid_argument("plot_spectrum: densities must be positive on a decibel scale");
    return 10 * std::log10(v);
  };
  auto plot = RPlot::create();
  if (band) {
    const auto& e = estimates[*band];
    std::vector<double> px, lo, hi;
    for (std::size_t k = 1; k < e.frequencies.size(); ++k)
      if (k < e.lower.size() && std::isfinite(e.lower[k]) && std::isfinite(e.upper[k]))
        px.push_back(e.frequencies[k]), lo.push_back(scale(e.lower[k])), hi.push_back(scale(e.upper[k]));
    if (px.size() > 1) {
      auto x = px, y = hi;
      x.insert(x.end(), px.rbegin(), px.rend());
      y.insert(y.end(), lo.rbegin(), lo.rend());
      plot.polygon(x, y, with_alpha(graphics::class_color(*band), 0.2), true);
    }
  }
  for (std::size_t i = 0; i < estimates.size(); ++i) {
    const auto& e = estimates[i];
    if (e.frequencies.size() < 2 || e.density.size() != e.frequencies.size())
      throw std::invalid_argument("plot_spectrum: empty or inconsistent estimate");
    std::vector<double> f, d;
    for (std::size_t k = 1; k < e.frequencies.size(); ++k) f.push_back(e.frequencies[k]), d.push_back(scale(e.density[k]));
    // The first of several estimates is usually the raw periodogram: draw it thin and pale.
    const bool backdrop = estimates.size() > 1 && i == 0;
    plot.lines(f, d, labels[i], backdrop ? kLight : graphics::class_color(i), backdrop ? 0.7 : 1.6);
  }
  plot.title("Spectral density")
      .subtitle(band ? std::format("shaded: confidence band for {}", labels[*band]) : std::string{})
      .x_label("Frequency").y_label(decibels ? "Density (dB)" : "Density");
  return plot;
}

RLayout plot_lomb_scargle(const std::vector<double>& t, const std::vector<double>& y, const std::vector<double>& dy,
                          const LombScargleOptions& options, const std::vector<double>& false_alarm) {
  for (double p : false_alarm)
    if (!(p > 0 && p < 1)) throw std::invalid_argument("plot_lomb_scargle: false-alarm probabilities must be in (0, 1)");
  const auto r = lomb_scargle(t, y, dy, options);
  auto power = RPlot::create();
  double top = r.best_power;
  for (std::size_t i = 0; i < false_alarm.size(); ++i) {
    const double level = lomb_scargle_false_alarm_level(false_alarm[i], t, y, dy, options);
    top = std::max(top, level);
    const RGBA color = i == 0 ? kGrey : kRed;
    power.lines({r.frequencies.front(), r.frequencies.back()}, {level, level},
                std::format("{:g}% false alarm", 100 * false_alarm[i]), color, 1.1);
  }
  power.lines(r.frequencies, r.power, kBlue, 1.0);
  power.points({r.best_frequency}, {r.best_power}, kRed, 4);
  power.title("Lomb–Scargle periodogram")
      .subtitle(std::format("peak at f = {:.4g} (period {:.4g}), false-alarm probability {:.2g}", r.best_frequency,
                            1 / r.best_frequency, r.false_alarm_probability))
      .x_label("Frequency").y_label("Power").y_limits(0, top * 1.35);
  const double t0 = *std::ranges::min_element(t);
  const double period = 1 / r.best_frequency;
  std::vector<double> phase(t.size());
  for (std::size_t i = 0; i < t.size(); ++i) {
    const double c = (t[i] - t0) / period;
    phase[i] = c - std::floor(c);
  }
  const auto grid = linspace(0, 1, 201);
  std::vector<double> tf(grid.size());
  for (std::size_t i = 0; i < grid.size(); ++i) tf[i] = t0 + grid[i] * period;
  const auto model = lomb_scargle_model(t, y, dy, r.best_frequency, tf, options);
  auto folded = RPlot::create();
  if (!dy.empty()) {
    std::vector<double> lo(t.size()), hi(t.size());
    for (std::size_t i = 0; i < t.size(); ++i) lo[i] = y[i] - dy[i], hi[i] = y[i] + dy[i];
    folded.segments(phase, lo, phase, hi, kLight, 1.0);
  }
  folded.points(phase, y, kPoint, 3).lines(grid, model, "fitted sinusoid", kRed, 1.8);
  double ylo = *std::ranges::min_element(y), yhi = *std::ranges::max_element(y);
  if (!dy.empty())
    for (std::size_t i = 0; i < y.size(); ++i) ylo = std::min(ylo, y[i] - dy[i]), yhi = std::max(yhi, y[i] + dy[i]);
  folded.title(std::format("Folded at period {:.4g}", period))
      .subtitle(std::format("semi-amplitude {:.3g}, offset {:.3g}", r.amplitude, r.offset))
      .x_label("Phase").y_label("Value").x_limits(0, 1).y_limits(ylo - 0.05 * (yhi - ylo), yhi + 0.3 * (yhi - ylo));
  auto layout = RLayout::create(1, 2);
  layout.add(power).add(folded).size(1300, 460).fit_panels();
  return layout;
}

RLayout plot_coherence(const Coherence& c, const std::array<std::string, 2>& names) {
  const std::size_t m = c.frequencies.size();
  if (m < 2 || c.coherence.size() != m || c.phase.size() != m)
    throw std::invalid_argument("plot_coherence: empty or inconsistent estimate");
  auto coh = RPlot::create();
  coh.abline_h(c.threshold, kRed, 1.0).lines(c.frequencies, c.coherence, kBlue, 1.4);
  std::size_t above = 0;
  std::vector<double> pf, pp;
  for (std::size_t k = 1; k < m; ++k)
    if (c.coherence[k] > c.threshold) ++above, pf.push_back(c.frequencies[k]), pp.push_back(c.phase[k]);
  coh.title(std::format("Squared coherence of {} and {}", names[0], names[1]))
      .subtitle(std::format("{} segments; red: zero-coherence level {:.3f}", c.segments, c.threshold))
      .x_label("Frequency").y_label("Squared coherence").y_limits(0, 1.05);
  auto phase = RPlot::create();
  const double pi = std::numbers::pi;
  phase.abline_h(0, kLight, 1.0).points(pf, pp, kBlue, 3);
  phase.title("Phase where coherent")
      .subtitle(std::format("{} of {} frequencies above the red level", above, m - 1))
      .x_label("Frequency").y_label("Phase (radians)").y_limits(-pi * 1.05, pi * 1.05)
      .x_limits(c.frequencies.front(), c.frequencies.back())
      .y_ticks({-pi, -pi / 2, 0, pi / 2, pi}, {"−π", "−π/2", "0", "π/2", "π"});
  auto layout = RLayout::create(1, 2);
  layout.add(coh).add(phase).size(1300, 440).fit_panels();
  return layout;
}

RLayout plot_changepoints(const std::vector<double>& x, const ChangepointResult& fit,
                          const std::vector<ChangepointPathStep>& path, bool show_spread) {
  const std::size_t n = x.size();
  const std::size_t segments = fit.changepoints.size() + 1;
  if (n == 0 || fit.means.size() != segments || fit.variances.size() != segments ||
      (!fit.changepoints.empty() && fit.changepoints.back() >= n))
    throw std::invalid_argument("plot_changepoints: the fit does not match the series");
  auto series = RPlot::create();
  std::vector<double> sx, sy;
  for (std::size_t j = 0, start = 0; j < segments; ++j) {
    const std::size_t end = j < fit.changepoints.size() ? fit.changepoints[j] : n;
    // Segment j covers observations start .. end - 1, drawn over [start - 0.5, end - 0.5].
    const double a = static_cast<double>(start) - 0.5, b = static_cast<double>(end) - 0.5;
    if (show_spread) {
      const double sd = std::sqrt(fit.variances[j]);
      series.polygon({a, b, b, a}, {fit.means[j] - 2 * sd, fit.means[j] - 2 * sd, fit.means[j] + 2 * sd, fit.means[j] + 2 * sd},
                     with_alpha(kRed, 0.12), true);
    }
    sx.insert(sx.end(), {a, b});
    sy.insert(sy.end(), {fit.means[j], fit.means[j]});
    start = end;
  }
  series.lines(index_axis(0, n), x, kGrey, 0.7);
  for (std::size_t c : fit.changepoints) series.abline_v(static_cast<double>(c) - 0.5, with_alpha(kInk, 0.45), 1.0);
  series.lines(sx, sy, "segment mean", kRed, 2.0);
  const auto [lo, hi] = std::ranges::minmax(x);
  series.title("Changepoints and segment means")
      .subtitle(std::format("{} changes at penalty {:.3g}{}", fit.changepoints.size(), fit.penalty,
                            show_spread ? "; shaded: mean ± 2 sd" : ""))
      .x_label("Time").y_label("Value").y_limits(lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo));
  if (path.empty()) {
    auto layout = RLayout::create(1, 1);
    layout.add(series).size(1000, 420).fit_panels();
    return layout;
  }
  auto steps = RPlot::create();
  std::vector<double> x0, x1, y0;
  double plo = path.front().penalty_low, phi = path.back().penalty_high;
  for (const auto& s : path) {
    if (!(s.penalty_low > 0)) throw std::invalid_argument("plot_changepoints: path penalties must be positive");
    x0.push_back(std::log10(s.penalty_low)), x1.push_back(std::log10(s.penalty_high)), y0.push_back(static_cast<double>(s.changes));
    plo = std::min(plo, s.penalty_low), phi = std::max(phi, s.penalty_high);
  }
  steps.segments(x0, y0, x1, y0, kBlue, 2.5);
  if (fit.penalty > 0) steps.abline_v(std::log10(fit.penalty), kRed, 1.2);
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (int e = static_cast<int>(std::ceil(std::log10(plo))); e <= static_cast<int>(std::floor(std::log10(phi))); ++e)
    ticks.push_back(e), labels.push_back(std::format("{:g}", std::pow(10.0, e)));
  steps.title("Penalty path (CROPS)")
      .subtitle(std::format("{} optimal segmentations; red: penalty used", path.size()))
      .x_label("Penalty (log scale)").y_label("Changepoints")
      .x_limits(std::log10(plo) - 0.05, std::log10(phi) + 0.05).x_ticks(ticks, labels)
      .y_limits(-0.5, y0.front() + 0.5);
  auto elbow = RPlot::create();
  std::vector<double> m, q, cm, cq;
  for (const auto& s : path) {
    m.push_back(static_cast<double>(s.changes)), q.push_back(s.cost);
    if (s.changes == fit.changepoints.size()) cm.push_back(m.back()), cq.push_back(q.back());
  }
  elbow.lines(m, q, kBlue, 1.2).points(m, q, kBlue, 4);
  if (!cm.empty()) elbow.points(cm, cq, kRed, 6);
  elbow.title("Cost against number of changes")
      .subtitle("unpenalized segment cost of each optimal segmentation; red: the fit")
      .x_label("Changepoints").y_label("Cost");
  auto layout = RLayout::create(3, 1);
  layout.add(series).add(steps).add(elbow).size(1000, 1150).fit_panels();
  return layout;
}

RLayout plot_regimes(const std::vector<double>& y, const std::vector<std::vector<double>>& probabilities,
                     const std::vector<std::string>& regimes, const std::string& title,
                     const std::vector<std::size_t>& true_regimes) {
  const std::size_t n = y.size(), K = regimes.size();
  if (!true_regimes.empty() && (true_regimes.size() != n || std::ranges::any_of(true_regimes, [&](std::size_t k) { return k >= K; })))
    throw std::invalid_argument("plot_regimes: need one true regime in range per observation");
  if (n == 0 || probabilities.size() != n) throw std::invalid_argument("plot_regimes: need one probability row per observation");
  if (K < 2) throw std::invalid_argument("plot_regimes: need at least two regimes");
  std::vector<std::vector<double>> stack(K, std::vector<double>(n));
  std::vector<std::size_t> top(n);
  for (std::size_t t = 0; t < n; ++t) {
    if (probabilities[t].size() != K) throw std::invalid_argument("plot_regimes: each row needs one probability per regime");
    double sum = 0;
    for (std::size_t k = 0; k < K; ++k) {
      const double v = probabilities[t][k];
      if (!(v >= -1e-12)) throw std::invalid_argument("plot_regimes: probabilities must be nonnegative");
      stack[k][t] = std::max(v, 0.0);
      sum += v;
      if (v > probabilities[t][top[t]]) top[t] = k;
    }
    if (std::abs(sum - 1) > 1e-6) throw std::invalid_argument("plot_regimes: probabilities must sum to one");
  }
  const auto t_axis = index_axis(1, n);
  auto series = RPlot::create();
  // Background runs of the most probable regime, each spanning [start - 0.5, end + 0.5].
  const auto [lo, hi] = std::ranges::minmax(y);
  const double pad = 0.05 * std::max(hi - lo, 1e-12);
  for (std::size_t a = 0; a < n;) {
    std::size_t b = a;
    while (b + 1 < n && top[b + 1] == top[a]) ++b;
    const double x0 = static_cast<double>(a) + 0.5, x1 = static_cast<double>(b) + 1.5;
    series.polygon({x0, x1, x1, x0}, {lo - pad, lo - pad, hi + pad, hi + pad}, with_alpha(graphics::class_color(top[a]), 0.16), true);
    a = b + 1;
  }
  series.lines(t_axis, y, kInk, 1.0);
  std::vector<std::size_t> counts(K, 0);
  for (std::size_t k : top) ++counts[k];
  std::string share;
  for (std::size_t k = 0; k < K; ++k) share += std::format("{}{} {}", k ? ", " : "", regimes[k], counts[k]);
  series.title("Series by most probable regime").subtitle("periods: " + share)
      .x_label("").y_label("Value").x_limits(0.5, static_cast<double>(n) + 0.5).y_limits(lo - pad, hi + pad);
  auto prob = RPlot::create();
  std::vector<RGBA> colors;
  for (std::size_t k = 0; k < K; ++k) colors.push_back(graphics::class_color(k));
  // One full-width column per period: probabilities belong to discrete times, not to the gaps between them.
  prob.stacked_bars(t_axis, stack, regimes, colors, 1.0);
  if (!true_regimes.empty()) {
    // True regimes: a strip of runs between 1.04 and 1.12.
    for (std::size_t a = 0; a < n;) {
      std::size_t b = a;
      while (b + 1 < n && true_regimes[b + 1] == true_regimes[a]) ++b;
      const double x0 = static_cast<double>(a) + 0.5, x1 = static_cast<double>(b) + 1.5;
      prob.polygon({x0, x1, x1, x0}, {1.04, 1.04, 1.12, 1.12}, colors[true_regimes[a]], true);
      a = b + 1;
    }
    std::size_t agree = 0;
    for (std::size_t t = 0; t < n; ++t) agree += top[t] == true_regimes[t];
    prob.subtitle(std::format("strip: true regime; most probable regime correct in {:.1f}% of periods",
                              100.0 * static_cast<double>(agree) / static_cast<double>(n)));
  }
  prob.title(title).x_label("Time").y_label("Probability")
      .x_limits(0.5, static_cast<double>(n) + 0.5).y_limits(0, true_regimes.empty() ? 1.25 : 1.4)
      .y_ticks({0, 0.25, 0.5, 0.75, 1}, {"0", "0.25", "0.5", "0.75", "1"});
  auto layout = RLayout::create(2, 1);
  layout.add(series).add(prob).size(1100, 700).fit_panels();
  return layout;
}

RLayout plot_regimes(const MarkovSwitchingFit& fit, const std::vector<double>& y, const std::vector<std::string>& regimes,
                     bool smoothed) {
  const auto& m = smoothed ? fit.smoothed_probabilities : fit.filtered_probabilities;
  std::vector<std::vector<double>> p(m.rows(), std::vector<double>(m.cols()));
  for (std::size_t t = 0; t < m.rows(); ++t)
    for (std::size_t k = 0; k < m.cols(); ++k) p[t][k] = m(t, k);
  return plot_regimes(y, p, regimes, smoothed ? "Smoothed regime probabilities" : "Filtered regime probabilities");
}

RLayout plot_regimes(const algorithms::GaussianHmm& model, const std::vector<double>& x,
                     const std::vector<std::string>& states) {
  double ll = 0;
  const auto p = algorithms::gaussian_hmm_posteriors(model, x, &ll);
  if (!std::isfinite(ll)) throw std::invalid_argument("plot_regimes: observations are impossible under the model");
  return plot_regimes(x, p, states, "Posterior state probabilities");
}

RLayout plot_cointegration(const linalg::DenseMatrix<double>& y, const VecmModel& model,
                           const std::vector<std::string>& names) {
  const std::size_t n = y.rows(), K = y.cols(), r = model.rank;
  if (K != model.variables || names.size() != K || model.beta.rows() != K || model.beta.cols() != r ||
      model.alpha.rows() != K || model.alpha.cols() != r || n < 4)
    throw std::invalid_argument("plot_cointegration: data, names and model do not match");
  const auto t = index_axis(1, n);
  auto levels = RPlot::create();
  for (std::size_t i = 0; i < K; ++i) {
    std::vector<double> v(n);
    for (std::size_t s = 0; s < n; ++s) v[s] = y(s, i);
    levels.lines(t, v, names[i], graphics::class_color(i), 1.2);
  }
  double ylo = y(0, 0), yhi = y(0, 0);
  for (std::size_t s = 0; s < n; ++s)
    for (std::size_t i = 0; i < K; ++i) ylo = std::min(ylo, y(s, i)), yhi = std::max(yhi, y(s, i));
  levels.title("Levels").subtitle(std::format("{} series, cointegrating rank {}", K, r)).x_label("").y_label("Level")
      .y_limits(ylo - 0.05 * (yhi - ylo), yhi + 0.12 * static_cast<double>(K + 1) * (yhi - ylo));
  auto error = RPlot::create();
  std::string tests;
  error.abline_h(0, kLight, 1.0);
  for (std::size_t j = 0; j < r; ++j) {
    std::vector<double> z(n);
    for (std::size_t s = 0; s < n; ++s) {
      double v = 0;
      for (std::size_t i = 0; i < K; ++i) v += model.beta(i, j) * y(s, i);
      std::size_t d = 0;
      if (model.constant == VecmTerm::inside) v += model.beta_deterministic(d++, j);
      if (model.trend == VecmTerm::inside) v += model.beta_deterministic(d, j) * static_cast<double>(s + 1);
      z[s] = v;
    }
    if (r > 1) error.lines(t, z, std::format("relation {}", j + 1), graphics::class_color(j), 1.2);
    else error.lines(t, z, kBlue, 1.2);
    const auto adf = augmented_dickey_fuller(z);
    tests += std::format("{}relation {}: ADF {:.2f} (DF 5% {:.2f})", j ? "; " : "", j + 1, adf.statistic, adf.critical.five_percent);
  }
  error.title("Equilibrium error β'y").subtitle(tests).x_label("Time").y_label("Error");
  std::vector<double> est, lo, hi;
  std::vector<std::string> labels;
  for (std::size_t j = 0; j < r; ++j)
    for (std::size_t i = 0; i < K; ++i) {
      const double a = model.alpha(i, j), se = model.alpha_standard_errors.rows() == K ? model.alpha_standard_errors(i, j) : 0.0;
      est.push_back(a), lo.push_back(a - 1.96 * se), hi.push_back(a + 1.96 * se);
      labels.push_back(r == 1 ? names[i] : std::format("{} (relation {})", names[i], j + 1));
    }
  graphics::IntervalPlotOptions opt;
  opt.labels = labels;
  opt.reference = 0;
  auto adjust = graphics::interval_plot(est, lo, hi, opt);
  adjust.title("Adjustment coefficients α").subtitle("95% intervals; restoring when α and the variable's β have opposite signs")
      .x_label("α (change per unit of last period's error)");
  fit_row_labels(adjust, labels, true);
  auto layout = RLayout::create(3, 1);
  layout.add(levels).add(error).add(adjust).size(1000, 1050).fit_panels();
  return layout;
}

RLayout plot_forecast_accuracy(const std::vector<std::vector<std::vector<double>>>& errors,
                               const std::vector<std::string>& methods, double power, std::size_t horizon) {
  if (errors.empty() || methods.size() != errors.size()) throw std::invalid_argument("plot_forecast_accuracy: need one name per method");
  if (!(power > 0)) throw std::invalid_argument("plot_forecast_accuracy: power must be positive");
  const std::size_t origins = errors[0].size();
  if (origins == 0 || errors[0][0].empty()) throw std::invalid_argument("plot_forecast_accuracy: empty error matrix");
  const std::size_t H = errors[0][0].size();
  for (const auto& m : errors) {
    if (m.size() != origins) throw std::invalid_argument("plot_forecast_accuracy: matrices differ in shape");
    for (const auto& row : m)
      if (row.size() != H) throw std::invalid_argument("plot_forecast_accuracy: matrices differ in shape");
  }
  if (horizon == 0 || horizon > H) throw std::invalid_argument("plot_forecast_accuracy: horizon out of range");
  const std::string measure = power == 2 ? "RMSE" : power == 1 ? "MAE" : std::format("mean |e|^{:g} root", power);
  auto byh = RPlot::create();
  auto overtime = RPlot::create();
  overtime.abline_h(0, kLight, 1.0);
  std::string best;
  double best_value = std::numeric_limits<double>::infinity();
  for (std::size_t m = 0; m < errors.size(); ++m) {
    std::vector<double> hx, hy;
    for (std::size_t h = 0; h < H; ++h) {
      double sum = 0;
      std::size_t count = 0;
      for (const auto& row : errors[m])
        if (std::isfinite(row[h])) sum += std::pow(std::abs(row[h]), power), ++count;
      if (count == 0) throw std::invalid_argument("plot_forecast_accuracy: a horizon has no finite errors");
      hx.push_back(static_cast<double>(h + 1)), hy.push_back(std::pow(sum / static_cast<double>(count), 1 / power));
    }
    if (hy[horizon - 1] < best_value) best_value = hy[horizon - 1], best = methods[m];
    byh.lines(hx, hy, methods[m], graphics::class_color(m), 1.6).points(hx, hy, graphics::class_color(m), 3.5);
    std::vector<double> ox, oy;
    for (std::size_t o = 0; o < origins; ++o)
      if (std::isfinite(errors[m][o][horizon - 1])) ox.push_back(static_cast<double>(o + 1)), oy.push_back(errors[m][o][horizon - 1]);
    overtime.lines(ox, oy, methods[m], graphics::class_color(m), 1.2);
  }
  double top = 0, low = 0, high = 0;
  for (const auto& d : byh.series())
    for (double v : d.y) top = std::max(top, v);
  for (const auto& d : overtime.series())
    for (double v : d.y) low = std::min(low, v), high = std::max(high, v);
  // Headroom for the legends (one row per method).
  const double room = 0.12 * static_cast<double>(errors.size() + 1);
  byh.y_limits(0, top * (1 + room));
  overtime.y_limits(low - 0.05 * (high - low), high + room * (high - low));
  byh.title(std::format("{} by horizon", measure))
      .subtitle(std::format("{} origins; lowest at horizon {}: {}", origins, horizon, best))
      .x_label("Horizon").y_label(measure).x_limits(0.5, static_cast<double>(H) + 0.5);
  overtime.title(std::format("Horizon-{} errors by origin", horizon)).subtitle("actual minus forecast")
      .x_label("Origin").y_label("Error");
  auto layout = RLayout::create(1, 2);
  layout.add(byh).add(overtime).size(1300, 460).fit_panels();
  return layout;
}

RLayout plot_loss_differential(const std::vector<double>& e1, const std::vector<double>& e2,
                               const DieboldMarianoOptions& options, const std::array<std::string, 2>& names) {
  const auto test = diebold_mariano_test(e1, e2, options);
  const std::size_t n = e1.size();
  std::vector<double> d(n);
  for (std::size_t t = 0; t < n; ++t) d[t] = std::pow(std::abs(e1[t]), options.power) - std::pow(std::abs(e2[t]), options.power);
  // The test rejects (two-sided, 5%) when |k d̄ / √V| exceeds the t(n − 1) quantile, so this band
  // excludes zero exactly then.
  const double tq = random::student_t_quantile(0.975, static_cast<double>(n - 1));
  const double half = tq * std::sqrt(std::max(test.variance, 0.0)) / test.correction;
  const auto t = index_axis(1, n);
  auto series = RPlot::create();
  const double lo = test.mean_differential - half, hi = test.mean_differential + half;
  series.polygon({0.5, static_cast<double>(n) + 0.5, static_cast<double>(n) + 0.5, 0.5}, {lo, lo, hi, hi}, with_alpha(kRed, 0.15), true);
  series.abline_h(0, kGrey, 1.0).abline_h(test.mean_differential, kRed, 1.4);
  series.lines(t, d, kBlue, 1.0);
  series.title(std::format("Loss differential: {} minus {}", names[0], names[1]))
      .subtitle(std::format("mean {:.3g}, 95% band ± {:.3g}; DM = {:.2f}, p = {:.3f} (h = {})", test.mean_differential, half,
                            test.statistic, test.p_value, test.horizon_used))
      .x_label("Time").y_label(options.power == 2 ? "Squared-error difference" : "Loss difference");
  const std::size_t lags = std::min(default_lag(n, 0), n - 1);
  const auto a = acf(d, lags);
  auto corr = correlogram({a.begin() + 1, a.end()}, 1, n, "ACF of the loss differential", "ACF");
  if (test.horizon_used > 1) {
    // Same vertical range as correlogram(): polygons are not clipped to the panel.
    const double bound = 1.96 / std::sqrt(static_cast<double>(n));
    double bottom = -bound, top = bound;
    for (std::size_t k = 1; k < a.size(); ++k) bottom = std::min(bottom, a[k]), top = std::max(top, a[k]);
    bottom = std::min(-0.2, bottom - 0.08), top = std::max(0.2, top + 0.08);
    const double edge = static_cast<double>(test.horizon_used) - 0.5;
    corr.polygon({0.4, edge, edge, 0.4}, {bottom, bottom, top, top}, with_alpha(kGrey, 0.12), true);
    corr.subtitle(std::format("shaded: lags below h = {} (expected MA(h − 1) correlation)", test.horizon_used));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(series).add(corr).size(1300, 440).fit_panels();
  return layout;
}

RLayout plot_hawkes(const std::vector<double>& times, const HawkesParameters& params, double from, double to) {
  const std::size_t n = times.size();
  if (n < 2) throw std::invalid_argument("plot_hawkes: need at least two events");
  for (std::size_t k = 1; k < n; ++k)
    if (!(times[k] > times[k - 1])) throw std::invalid_argument("plot_hawkes: times must be strictly increasing");
  if (std::isnan(to)) to = times.back();
  if (!(to > from)) throw std::invalid_argument("plot_hawkes: empty window");
  // Intensity on a grid plus the instants just before and at each event in the window.
  const auto intensity = [&](double t, bool include_at) {
    double v = params.mu;
    for (std::size_t k = 0; k < n && (times[k] < t || (include_at && times[k] == t)); ++k)
      v += params.alpha * std::exp(-params.beta * (t - times[k]));
    return v;
  };
  std::vector<double> grid = linspace(from, to, 600);
  std::vector<double> ex;
  for (double t : times)
    if (t >= from && t <= to) ex.push_back(t);
  std::vector<double> tx, ty;
  std::size_t e = 0;
  for (double g : grid) {
    while (e < ex.size() && ex[e] <= g) {
      tx.push_back(ex[e]), ty.push_back(intensity(ex[e], false));
      tx.push_back(ex[e]), ty.push_back(intensity(ex[e], true));
      ++e;
    }
    tx.push_back(g), ty.push_back(intensity(g, true));
  }
  const double top = *std::ranges::max_element(ty);
  auto lam = RPlot::create();
  lam.abline_h(params.mu, kGrey, 1.0);
  if (params.beta > params.alpha) lam.abline_h(params.mu / (1 - params.alpha / params.beta), kRed, 1.0);
  lam.lines(tx, ty, kBlue, 1.0);
  std::vector<double> rx0, ry0, ry1;
  for (double t : ex) rx0.push_back(t), ry0.push_back(-0.08 * top), ry1.push_back(-0.02 * top);
  lam.segments(rx0, ry0, rx0, ry1, kInk, 1.0);
  lam.title("Conditional intensity")
      .subtitle(std::format("{} events shown; μ = {:.3g}, α = {:.3g}, β = {:.3g}; grey: μ{}", ex.size(), params.mu, params.alpha,
                            params.beta, params.beta > params.alpha ? ", red: stationary mean rate" : ""))
      .x_label("Time").y_label("λ(t)").x_limits(from, to).y_limits(-0.1 * top, top * 1.08);
  auto r = hawkes_residuals(times, params);
  const auto ks = ks_test_one_sample(r, [](double x) { return x <= 0 ? 0.0 : 1 - std::exp(-x); });
  std::ranges::sort(r);
  const std::size_t m = r.size();
  const double d = 1.358 / std::sqrt(static_cast<double>(m));
  std::vector<double> q(m), lo, hi, bx;
  for (std::size_t i = 0; i < m; ++i) {
    const double p = (static_cast<double>(i) + 0.5) / static_cast<double>(m);
    q[i] = -std::log(1 - p);
    if (p - d > 0 && p + d < 1) bx.push_back(q[i]), lo.push_back(-std::log(1 - (p - d))), hi.push_back(-std::log(1 - (p + d)));
  }
  auto qq = RPlot::create();
  const double lim = std::max(q.back(), r.back()) * 1.05;
  qq.lines({0, lim}, {0, lim}, kRed, 1.2);
  if (!bx.empty()) qq.lines(bx, lo, kGrey, 1.0).lines(bx, hi, kGrey, 1.0);
  qq.points(q, r, kPoint, 3);
  qq.title("Time-rescaling residuals").subtitle(std::format("{} residuals; KS p = {:.3f}; grey: 95% KS band", m, ks.p_value))
      .x_label("Unit exponential quantile").y_label("Residual quantile").x_limits(0, lim).y_limits(0, lim);
  auto layout = RLayout::create(2, 1);
  layout.add(lam).add(qq).size(1000, 900).fit_panels();
  return layout;
}

} // namespace datamunge::stats
