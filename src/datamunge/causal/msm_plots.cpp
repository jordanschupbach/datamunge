/// @file msm_plots.cpp
/// @brief Weights over time and MSM dose-response.

#include <datamunge/causal/msm_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

/// @brief Helpers private to this file.
namespace {

/// @brief Linearly interpolated (type 7) quantile p of already sorted values.
double quantile7(const std::vector<double>& sorted, double p) {
  const double h = (static_cast<double>(sorted.size()) - 1) * p;
  const auto lo = static_cast<std::size_t>(std::floor(h));
  const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (h - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

} // namespace

RLayout plot_msm(const std::vector<double>& weights, const std::vector<double>& time, const MsmFit& fit, MsmFamily family,
                 const std::vector<double>& dose_grid, const std::string& dose_label, double confidence) {
  if (weights.size() != time.size() || weights.empty()) throw std::invalid_argument("plot_msm: one time per weight");
  if (fit.coefficients.size() != 2 || fit.covariance.size() != 4)
    throw std::invalid_argument("plot_msm: need a fit with an intercept, one dose coefficient and its covariance");
  if (dose_grid.size() < 2) throw std::invalid_argument("plot_msm: need at least two dose values");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_msm: confidence must lie in (0, 1)");
  std::map<double, std::vector<double>> by_t;
  for (std::size_t i = 0; i < weights.size(); ++i) {
    if (!(weights[i] > 0) || !std::isfinite(weights[i])) throw std::invalid_argument("plot_msm: weights must be positive and finite");
    by_t[time[i]].push_back(weights[i]);
  }
  auto wp = RPlot::create();
  wp.abline_h(0, kInk, 1.0);
  std::vector<double> tx, mx, q1, q3, lo, hi, med;
  double overall_max = 0, mean_lo = 1e300, mean_hi = -1e300;
  for (auto& [t, v] : by_t) {
    std::ranges::sort(v);
    double m = 0;
    for (double w : v) m += w / static_cast<double>(v.size());
    tx.push_back(t), mx.push_back(std::log10(m));
    q1.push_back(std::log10(quantile7(v, 0.25))), q3.push_back(std::log10(quantile7(v, 0.75)));
    lo.push_back(std::log10(quantile7(v, 0.01))), hi.push_back(std::log10(quantile7(v, 0.99)));
    med.push_back(std::log10(quantile7(v, 0.5)));
    overall_max = std::max(overall_max, v.back());
    mean_lo = std::min(mean_lo, m), mean_hi = std::max(mean_hi, m);
  }
  const double step = tx.size() > 1 ? (tx.back() - tx.front()) / static_cast<double>(tx.size() - 1) : 1.0;
  const double half = 0.22 * step;
  for (std::size_t k = 0; k < tx.size(); ++k)
    wp.polygon({tx[k] - half, tx[k] + half, tx[k] + half, tx[k] - half}, {q1[k], q1[k], q3[k], q3[k]}, RGBA{191, 219, 254}, true);
  wp.segments(tx, lo, tx, q1, kGrey, 1.4).segments(tx, q3, tx, hi, kGrey, 1.4);
  std::vector<double> mx0, mx1;
  for (double t : tx) mx0.push_back(t - half), mx1.push_back(t + half);
  wp.segments(mx0, med, mx1, med, kBlue, 2.0).points(tx, mx, "mean", kRed, 5);
  double ylo = *std::ranges::min_element(lo), yhi = *std::ranges::max_element(hi);
  ylo = std::min(ylo, -0.1), yhi = std::max(yhi, 0.1);
  wp.title("Weights by interval")
      .subtitle(std::format("means {:.3g} to {:.3g}; largest weight {:.3g}", mean_lo, mean_hi, overall_max))
      .x_label("Time")
      .y_label("log10 weight (box: quartiles; whiskers: 1%-99%)")
      .x_limits(tx.front() - 2 * half, tx.back() + 2 * half)
      .y_limits(ylo - 0.08 * (yhi - ylo), yhi + 0.25 * (yhi - ylo));

  const double z = random::normal_quantile(0.5 + confidence / 2);
  std::vector<double> d = dose_grid, est, l, u;
  std::ranges::sort(d);
  const auto inv = [&](double eta) { return family == MsmFamily::logistic ? 1 / (1 + std::exp(-eta)) : eta; };
  const auto& c = fit.covariance;
  for (double x : d) {
    const double eta = fit.coefficients[0] + fit.coefficients[1] * x;
    const double se = std::sqrt(std::max(0.0, c[0] + 2 * x * c[1] + x * x * c[3]));
    est.push_back(inv(eta)), l.push_back(inv(eta - z * se)), u.push_back(inv(eta + z * se));
  }
  auto dr = RPlot::create();
  dr.ribbon(d, l, u, RGBA{37, 99, 235, 0.18}).lines(d, est, kBlue, 2.4);
  dr.title("Fitted dose-response")
      .subtitle(std::format("slope {:.3g} ({:.3g}, {:.3g}){}", fit.coefficients[1], fit.coefficients[1] - z * std::sqrt(c[3]),
                            fit.coefficients[1] + z * std::sqrt(c[3]), family == MsmFamily::logistic ? " on the log-odds scale" : ""))
      .x_label(dose_label)
      .y_label(family == MsmFamily::logistic ? "P(outcome) under the regime" : "Mean outcome under the regime");
  auto layout = RLayout::create(1, 2);
  layout.add(wp).add(dr).size(1200, 440).fit_panels();
  return layout;
}

} // namespace datamunge::causal
