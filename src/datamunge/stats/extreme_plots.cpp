/// @file extreme_plots.cpp
/// @brief GEV and GPD diagnostics and threshold-choice plots.

#include <datamunge/stats/extreme_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

struct RlRow {
  double period, level, lower, upper;
};

/// Probability, quantile, return-level and density panels shared by GEV and GPD.
RLayout four_panels(const std::vector<double>& sorted, const std::function<double(double)>& cdf,
                    const std::function<double(double)>& quantile, const std::function<double(double)>& log_pdf,
                    const std::vector<RlRow>& rl, const std::vector<double>& emp_period, const std::vector<double>& emp_level,
                    const std::string& what, const std::string& period_unit, const std::string& rl_sub) {
  const std::size_t n = sorted.size();
  const double nd = static_cast<double>(n);
  std::vector<double> pe(n), pm(n), qm(n);
  for (std::size_t i = 0; i < n; ++i) {
    pe[i] = (static_cast<double>(i) + 1) / (nd + 1);
    pm[i] = cdf(sorted[i]);
    qm[i] = quantile(pe[i]);
  }
  auto prob = RPlot::create();
  prob.lines({0, 1}, {0, 1}, kGrey, 1.2).points(pe, pm, RGBA{37, 99, 235, 0.7}, 4);
  prob.title("Probability plot").subtitle("model CDF at the sorted data, i/(n+1)").x_label("Empirical").y_label("Model").x_limits(0, 1).y_limits(0, 1);
  auto qq = RPlot::create();
  const double a = std::min(qm.front(), sorted.front()), b = std::max(qm.back(), sorted.back());
  qq.lines({a, b}, {a, b}, kGrey, 1.2).points(qm, sorted, RGBA{37, 99, 235, 0.7}, 4);
  qq.title("Quantile plot").subtitle(std::format("sorted {} against model quantiles", what)).x_label("Model").y_label("Empirical");
  auto ret = RPlot::create();
  std::vector<double> lt, lz, ll, lu;
  for (const auto& r : rl) lt.push_back(std::log10(r.period)), lz.push_back(r.level), ll.push_back(r.lower), lu.push_back(r.upper);
  ret.ribbon(lt, ll, lu, RGBA{37, 99, 235, 0.18}).lines(lt, lz, "fitted level", kBlue, 2.2);
  std::vector<double> et, ez;
  for (std::size_t i = 0; i < emp_period.size(); ++i)
    if (emp_period[i] >= std::pow(10.0, lt.front() - 0.3) && emp_period[i] > 0) et.push_back(std::log10(emp_period[i])), ez.push_back(emp_level[i]);
  if (!et.empty()) ret.points(et, ez, "data", kInk, 3.5);
  double ylo = *std::ranges::min_element(ll), yhi = *std::ranges::max_element(lu);
  for (double z : ez) ylo = std::min(ylo, z), yhi = std::max(yhi, z);
  ret.title("Return levels").subtitle(rl_sub).x_label(std::format("log10 return period ({})", period_unit)).y_label("Return level")
      .y_limits(ylo - 0.05 * (yhi - ylo), yhi + 0.2 * (yhi - ylo));
  auto dens = RPlot::create();
  const std::size_t bins = std::max<std::size_t>(5, static_cast<std::size_t>(std::ceil(std::log2(nd))) + 1);
  const double lo = sorted.front(), hi = sorted.back(), w = (hi - lo) / static_cast<double>(bins);
  std::vector<double> cnt(bins, 0.0);
  for (double v : sorted) cnt[std::min(bins - 1, static_cast<std::size_t>((v - lo) / w))] += 1;
  double top = 0;
  for (std::size_t k = 0; k < bins; ++k) {
    const double x0 = lo + w * static_cast<double>(k), x1 = x0 + w, h = cnt[k] / (nd * w);
    if (h > 0) dens.polygon({x0, x1, x1, x0}, {0, 0, h, h}, RGBA{191, 219, 254}, true);
    top = std::max(top, h);
  }
  std::vector<double> gx, gy;
  for (double g : linspace(lo - 0.05 * (hi - lo), hi + 0.1 * (hi - lo), 300)) {
    const double d = std::exp(log_pdf(g));
    gx.push_back(g), gy.push_back(std::isfinite(d) ? d : 0.0);
    if (std::isfinite(d)) top = std::max(top, d);
  }
  dens.lines(gx, gy, kBlue, 2.2);
  dens.title("Density").subtitle(std::format("fitted density over a histogram of {} {}", n, what)).x_label(what).y_label("Density").y_limits(0, top * 1.15);
  auto layout = RLayout::create(2, 2);
  layout.add(prob).add(qq).add(ret).add(dens).size(1100, 820).fit_panels();
  return layout;
}

double finite_or(double v, double fallback) { return std::isfinite(v) ? v : fallback; }

} // namespace

RLayout plot_gev_diagnostics(const GevFit& fit, const std::vector<double>& maxima, const std::vector<double>& periods,
                             double confidence) {
  if (maxima.size() < 5) throw std::invalid_argument("plot_gev_diagnostics: need at least 5 maxima");
  if (periods.empty()) throw std::invalid_argument("plot_gev_diagnostics: need return periods");
  for (double t : periods)
    if (!(t > 1)) throw std::invalid_argument("plot_gev_diagnostics: return periods must exceed 1");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_gev_diagnostics: confidence must lie in (0, 1)");
  std::vector<double> sorted = maxima;
  std::ranges::sort(sorted);
  std::vector<RlRow> rl;
  std::vector<double> t = periods;
  std::ranges::sort(t);
  std::size_t fallback = 0;
  for (double p : t) {
    const auto r = gev_return_level(fit, maxima, p, confidence);
    fallback += !std::isfinite(r.profile_lower) || !std::isfinite(r.profile_upper);
    rl.push_back({p, r.level, finite_or(r.profile_lower, r.wald_lower), finite_or(r.profile_upper, r.wald_upper)});
  }
  const double nd = static_cast<double>(sorted.size());
  std::vector<double> ep;
  for (std::size_t i = 0; i < sorted.size(); ++i) ep.push_back(1 / (1 - (static_cast<double>(i) + 1) / (nd + 1)));
  const double mu = fit.location, s = fit.scale, xi = fit.shape;
  std::string sub = std::format("ξ = {:.3g}; {:g}% profile intervals", xi, 100 * confidence);
  if (fallback) sub += std::format(" ({} Wald)", fallback);
  return four_panels(
      sorted, [=](double x) { return gev_cdf(x, mu, s, xi); }, [=](double p) { return gev_quantile(p, mu, s, xi); },
      [=](double x) { return gev_log_density(x, mu, s, xi); }, rl, ep, sorted, "maxima", "blocks", sub);
}

RLayout plot_gpd_diagnostics(const GpdFit& fit, const std::vector<double>& data, double per_period,
                             const std::vector<double>& periods, double confidence, double extremal_index) {
  if (!(per_period > 0)) throw std::invalid_argument("plot_gpd_diagnostics: per_period must be positive");
  if (periods.empty()) throw std::invalid_argument("plot_gpd_diagnostics: need return periods");
  for (double t : periods)
    if (!(t > 0)) throw std::invalid_argument("plot_gpd_diagnostics: return periods must be positive");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_gpd_diagnostics: confidence must lie in (0, 1)");
  std::vector<double> excess, above;
  for (double v : data)
    if (v > fit.threshold) excess.push_back(v - fit.threshold), above.push_back(v);
  if (excess.size() < 5) throw std::invalid_argument("plot_gpd_diagnostics: need at least 5 exceedances");
  std::ranges::sort(excess), std::ranges::sort(above);
  std::vector<RlRow> rl;
  std::vector<double> t = periods;
  std::ranges::sort(t);
  std::size_t fallback = 0;
  for (double p : t) {
    const auto r = gpd_return_level(fit, data, p, per_period, confidence, extremal_index);
    fallback += !std::isfinite(r.profile_lower) || !std::isfinite(r.profile_upper);
    rl.push_back({p, r.level, finite_or(r.profile_lower, r.wald_lower), finite_or(r.profile_upper, r.wald_upper)});
  }
  // The j-th largest of n observations: empirical return period (n + 1) / (j m).
  const double n = static_cast<double>(data.size()), k = static_cast<double>(above.size());
  std::vector<double> ep;
  for (std::size_t i = 0; i < above.size(); ++i) ep.push_back((n + 1) / ((k - static_cast<double>(i)) * per_period));
  const double s = fit.scale, xi = fit.shape;
  std::string sub = std::format("u = {:.3g}, ξ = {:.3g}; {:g}% profile intervals", fit.threshold, xi, 100 * confidence);
  if (fallback) sub += std::format(" ({} Wald)", fallback);
  return four_panels(
      excess, [=](double y) { return gpd_cdf(y, s, xi); }, [=](double p) { return gpd_quantile(p, s, xi); },
      [=](double y) { return gpd_log_density(y, s, xi); }, rl, ep, above, "excesses", "periods", sub);
}

RLayout plot_threshold_choice(const std::vector<ThresholdDiagnostic>& diagnostics) {
  if (diagnostics.size() < 2) throw std::invalid_argument("plot_threshold_choice: need at least two thresholds");
  std::vector<double> u, m, ml, mu, su, sh, shl, shu, sc, scl, scu;
  for (const auto& d : diagnostics) {
    u.push_back(d.threshold), m.push_back(d.mean_excess), ml.push_back(d.mean_excess_lower), mu.push_back(d.mean_excess_upper);
    if (std::isfinite(d.shape)) {
      su.push_back(d.threshold), sh.push_back(d.shape), shl.push_back(d.shape_lower), shu.push_back(d.shape_upper);
      sc.push_back(d.modified_scale), scl.push_back(d.modified_scale_lower), scu.push_back(d.modified_scale_upper);
    }
  }
  const auto panel = [](const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& lo,
                        const std::vector<double>& hi, const std::string& title, const std::string& sub, const std::string& ylab) {
    auto p = RPlot::create();
    if (x.size() >= 2) p.ribbon(x, lo, hi, RGBA{37, 99, 235, 0.18}).lines(x, y, kBlue, 2.2).points(x, y, kBlue, 3.5);
    p.title(title).subtitle(sub).x_label("Threshold u").y_label(ylab);
    return p;
  };
  auto layout = RLayout::create(1, 3);
  layout.add(panel(u, m, ml, mu, "Mean residual life", "linear above a valid threshold", "Mean excess"))
      .add(panel(su, sh, shl, shu, "Shape stability", "constant above a valid threshold", "ξ(u)"))
      .add(panel(su, sc, scl, scu, "Modified scale stability", "σ* = σ(u) − ξu, constant above it", "σ*"))
      .size(1260, 420)
      .fit_panels();
  return layout;
}

} // namespace datamunge::stats
