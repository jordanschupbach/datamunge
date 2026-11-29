/// @file balance_plots.cpp
/// @brief Love plots, propensity overlap and weight distributions.

#include <datamunge/causal/balance_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace stats::plot_detail;

/// @brief Helpers private to this file.
namespace {

/// @brief Colours of the matching stages, in order.
const std::array<RGBA, 5> kStage{RGBA{220, 38, 38}, RGBA{37, 99, 235}, RGBA{22, 163, 74}, RGBA{217, 119, 6},
                                 RGBA{124, 58, 237}};

/// @brief Throws unless there is one 0/1 treatment indicator per unit and both groups are present.
void check_groups(std::size_t n, const std::vector<int>& treatment, const char* who) {
  if (treatment.size() != n) throw std::invalid_argument(std::string(who) + ": one treatment indicator per unit");
  bool t = false, c = false;
  for (int a : treatment) {
    if (a != 0 && a != 1) throw std::invalid_argument(std::string(who) + ": treatment must be 0 or 1");
    (a ? t : c) = true;
  }
  if (!t || !c) throw std::invalid_argument(std::string(who) + ": both groups must be present");
}

/// @brief Short number label: no decimals from 100 up, else three significant digits.
std::string short_num(double v) { return v >= 100 ? std::format("{:.0f}", v) : std::format("{:.3g}", v); }

} // namespace

RLayout plot_balance(const std::vector<CovariateBalance>& samples, const std::vector<std::string>& sample_names,
                     const std::vector<std::string>& covariates, double threshold) {
  if (samples.empty() || sample_names.size() != samples.size())
    throw std::invalid_argument("plot_balance: one name per balance summary");
  const std::size_t p = covariates.size();
  for (const auto& s : samples)
    if (s.standardized_difference.size() != p || (!s.variance_ratio.empty() && s.variance_ratio.size() != p))
      throw std::invalid_argument("plot_balance: summaries must have one value per covariate");
  std::vector<std::string> labels(p);
  for (std::size_t j = 0; j < p; ++j) labels[p - 1 - j] = covariates[j];
  auto smd = RPlot::create();
  auto vr = RPlot::create();
  smd.abline_v(threshold, kGrey, 1.0).abline_v(0, kLight, 1.0);
  vr.abline_v(0, kLight, 1.0).abline_v(std::log10(2.0), kGrey, 1.0).abline_v(std::log10(0.5), kGrey, 1.0);
  std::string sub = "largest |SMD|: ";
  double top = threshold, vlim = std::log10(2.0) * 1.2;
  bool any_vr = false;
  for (std::size_t s = 0; s < samples.size(); ++s) {
    std::vector<double> x, y, vx, vy;
    double worst = 0;
    for (std::size_t j = 0; j < p; ++j) {
      const double row = static_cast<double>(p - 1 - j);
      const double d = std::abs(samples[s].standardized_difference[j]);
      x.push_back(d), y.push_back(row);
      worst = std::max(worst, d);
      if (!samples[s].variance_ratio.empty() && std::isfinite(samples[s].variance_ratio[j]) && samples[s].variance_ratio[j] > 0) {
        vx.push_back(std::log10(samples[s].variance_ratio[j])), vy.push_back(row);
        vlim = std::max(vlim, std::abs(vx.back()) * 1.1);
      }
    }
    top = std::max(top, worst);
    const RGBA c = kStage[s % kStage.size()];
    if (s + 1 == samples.size() && s > 0) {
      // Connect each covariate's first and last sample.
      std::vector<double> x0;
      for (std::size_t j = 0; j < p; ++j) x0.push_back(std::abs(samples[0].standardized_difference[j]));
      smd.segments(x0, y, x, y, kLight, 1.0);
    }
    smd.points(x, y, sample_names[s], c, 5.5);
    if (!vx.empty()) vr.points(vx, vy, sample_names[s], c, 5.5), any_vr = true;
    sub += std::format("{}{} {:.3f}", s ? ", " : "", sample_names[s], worst);
  }
  smd.y_tick_labels(labels);
  vr.y_tick_labels(labels);
  smd.title("Standardized mean differences")
      .subtitle(sub)
      .x_label(std::format("|SMD| (line: {:g})", threshold))
      .y_label("")
      .x_limits(0, top * 1.12)
      .y_limits(-0.6, static_cast<double>(p) - 0.4 + 0.45 * static_cast<double>(samples.size()));
  vr.title("Variance ratios")
      .subtitle(any_vr ? "treated / control, log scale; lines at 1/2 and 2" : "no continuous covariates")
      .x_label("log10 variance ratio")
      .y_label("")
      .x_limits(-vlim, vlim)
      .y_limits(-0.6, static_cast<double>(p) - 0.4 + 0.45 * static_cast<double>(samples.size()));
  auto layout = RLayout::create(1, 2);
  layout.add(smd).add(vr).size(1200, static_cast<int>(std::max<std::size_t>(380, 140 + 40 * p))).fit_panels();
  return layout;
}

RPlot plot_propensity_overlap(const std::vector<double>& propensity, const std::vector<int>& treatment,
                              const std::vector<double>& weights, std::size_t bins) {
  const std::size_t n = propensity.size();
  check_groups(n, treatment, "plot_propensity_overlap");
  if (bins == 0) throw std::invalid_argument("plot_propensity_overlap: need at least one bin");
  if (!weights.empty() && weights.size() != n) throw std::invalid_argument("plot_propensity_overlap: one weight per unit");
  for (double e : propensity)
    if (!(e >= 0 && e <= 1)) throw std::invalid_argument("plot_propensity_overlap: scores must lie in [0, 1]");
  std::vector<double> ct(bins, 0.0), cc(bins, 0.0), cw(bins, 0.0);
  double lo[2]{1, 1}, hi[2]{0, 0}, nt = 0, nc = 0, wsum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const auto b = std::min(bins - 1, static_cast<std::size_t>(propensity[i] * static_cast<double>(bins)));
    const int a = treatment[i];
    lo[a] = std::min(lo[a], propensity[i]), hi[a] = std::max(hi[a], propensity[i]);
    if (a) ct[b] += 1, nt += 1;
    else {
      cc[b] += 1, nc += 1;
      if (!weights.empty()) cw[b] += weights[i], wsum += weights[i];
    }
  }
  std::size_t t_out = 0, c_out = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (treatment[i] && (propensity[i] < lo[0] || propensity[i] > hi[0])) ++t_out;
    if (!treatment[i] && (propensity[i] < lo[1] || propensity[i] > hi[1])) ++c_out;
  }
  const double width = 1.0 / static_cast<double>(bins);
  auto p = RPlot::create();
  double top = 0, bottom = 0;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = width * static_cast<double>(b), e = a + width;
    const double ht = ct[b] / (nt * width), hc = cc[b] / (nc * width);
    if (ht > 0) p.polygon({a, e, e, a}, {0, 0, ht, ht}, RGBA{37, 99, 235, 0.65}, true);
    if (hc > 0) p.polygon({a, e, e, a}, {0, 0, -hc, -hc}, RGBA{220, 38, 38, 0.55}, true);
    top = std::max(top, ht), bottom = std::max(bottom, hc);
  }
  if (!weights.empty() && wsum > 0) {
    std::vector<double> x, y;
    for (std::size_t b = 0; b < bins; ++b) {
      const double a = width * static_cast<double>(b), e = a + width, h = -cw[b] / (wsum * width);
      x.insert(x.end(), {a, e}), y.insert(y.end(), {h, h});
      bottom = std::max(bottom, -h);
    }
    p.lines(x, y, "weighted controls", kInk, 1.6);
  }
  p.abline_h(0, kInk, 1.0);
  p.text(0.02, top * 1.08, "treated", RGBA{37, 99, 235}, 13).text(0.02, -bottom * 1.08, "controls", RGBA{220, 38, 38}, 13);
  p.title("Propensity-score overlap")
      .subtitle(std::format("outside the other group's range: {} treated, {} controls", t_out, c_out))
      .x_label("Propensity score")
      .y_label("Density (controls below the axis)")
      .x_limits(0, 1)
      .y_limits(-bottom * 1.2, top * 1.2);
  return p;
}

RPlot plot_weights(const std::vector<double>& weights, const std::vector<int>& treatment,
                   const std::vector<double>& truncation) {
  const std::size_t n = weights.size();
  check_groups(n, treatment, "plot_weights");
  double sw[2]{}, sw2[2]{}, cnt[2]{};
  std::vector<double> x[2], y[2];
  for (std::size_t i = 0; i < n; ++i) {
    const double w = weights[i];
    if (!(w >= 0) || !std::isfinite(w)) throw std::invalid_argument("plot_weights: weights must be finite and nonnegative");
    if (w == 0) continue;
    const int a = treatment[i];
    sw[a] += w, sw2[a] += w * w, cnt[a] += 1;
    // Deterministic jitter from the unit index (golden-ratio sequence).
    const double jitter = std::fmod(static_cast<double>(i) * 0.6180339887498949, 1.0) - 0.5;
    x[a].push_back(std::log10(w)), y[a].push_back(static_cast<double>(a) + 0.6 * jitter);
  }
  if (cnt[0] == 0 || cnt[1] == 0) throw std::invalid_argument("plot_weights: each group needs a positive weight");
  auto p = RPlot::create();
  p.points(x[1], y[1], RGBA{37, 99, 235, 0.45}, 3).points(x[0], y[0], RGBA{220, 38, 38, 0.45}, 3);
  std::string sub = std::format("ESS: treated {} of {:.0f}, controls {} of {:.0f}", short_num(sw[1] * sw[1] / sw2[1]), cnt[1],
                                short_num(sw[0] * sw[0] / sw2[0]), cnt[0]);
  double lo = 1e300, hi = -1e300;
  for (int a : {0, 1})
    for (double v : x[a]) lo = std::min(lo, v), hi = std::max(hi, v);
  for (double t : truncation) {
    if (!(t > 0)) throw std::invalid_argument("plot_weights: truncation points must be positive");
    p.abline_v(std::log10(t), kRed, 1.2);
    std::size_t above = 0;
    for (double w : weights) above += w > t;
    sub += std::format("; {} above {}", above, short_num(t));
    lo = std::min(lo, std::log10(t)), hi = std::max(hi, std::log10(t));
  }
  p.y_tick_labels({"controls", "treated"});
  const double pad = std::max(0.1, 0.05 * (hi - lo));
  p.title("Weight distribution")
      .subtitle(sub)
      .x_label("log10 weight")
      .y_label("")
      .x_limits(lo - pad, hi + pad)
      .y_limits(-0.6, 1.6);
  return p;
}

} // namespace datamunge::causal
