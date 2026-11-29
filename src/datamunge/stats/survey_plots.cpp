/// @file survey_plots.cpp
/// @brief Domain estimate and calibration weight displays.

#include <datamunge/stats/survey_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_survey_domains(const SurveyDesign& design, const std::vector<double>& y, const std::vector<std::vector<bool>>& domains,
                          const std::vector<std::string>& names, const std::vector<double>& truth, const std::string& x_label) {
  if (domains.empty()) throw std::invalid_argument("plot_survey_domains: no domains");
  if (names.size() != domains.size()) throw std::invalid_argument("plot_survey_domains: one name per domain");
  if (!truth.empty() && truth.size() != domains.size()) throw std::invalid_argument("plot_survey_domains: one true value per domain");
  if (design.weights.size() != y.size()) throw std::invalid_argument("plot_survey_domains: one weight per unit");
  SurveyDesign naive{.weights = design.weights, .confidence = design.confidence};
  auto p = RPlot::create();
  const std::size_t k = domains.size();
  std::vector<double> deff, pos;
  std::vector<std::string> lab;
  double lo = 1e300, hi = -1e300;
  std::size_t longest = 0;
  for (std::size_t d = 0; d < k; ++d) {
    if (domains[d].size() != y.size()) throw std::invalid_argument("plot_survey_domains: domain membership has the wrong length");
    const auto n = std::ranges::count(domains[d], true);
    if (n == 0) throw std::invalid_argument("plot_survey_domains: empty domain");
    const auto e = survey_mean(design, y, domains[d]);
    const auto s = survey_mean(naive, y, domains[d]);
    const double row = static_cast<double>(k - d);
    p.segments({e.lower}, {row + 0.1}, {e.upper}, {row + 0.1}, kBlue, 2.6).points({e.estimate}, {row + 0.1}, kBlue, 6);
    p.segments({s.lower}, {row - 0.15}, {s.upper}, {row - 0.15}, kGrey, 2.0).points({s.estimate}, {row - 0.15}, kGrey, 4);
    if (!truth.empty()) {
      p.segments({truth[d]}, {row - 0.32}, {truth[d]}, {row + 0.32}, kRed, 2.0);
      lo = std::min(lo, truth[d]), hi = std::max(hi, truth[d]);
    }
    if (s.standard_error > 0) deff.push_back(std::pow(e.standard_error / s.standard_error, 2));
    lo = std::min({lo, e.lower, s.lower}), hi = std::max({hi, e.upper, s.upper});
    pos.insert(pos.begin(), row), lab.insert(lab.begin(), std::format("{} (n = {})", names[d], n));
    longest = std::max(longest, lab.front().size());
  }
  std::ranges::sort(deff);
  const double med = deff.empty() ? kNaN : deff.size() % 2 ? deff[deff.size() / 2] : (deff[deff.size() / 2 - 1] + deff[deff.size() / 2]) / 2;
  const double pad = 0.06 * (hi - lo);
  p.y_ticks(pos, lab).margins(std::max(110.0, 6.5 * static_cast<double>(longest) + 30.0), 24, 72, 72);
  p.title("Domain estimates")
      .subtitle(std::format("blue: design-based {:.0f}% CI; grey: as independent draws{}; median design effect {:.2f}",
                            100 * design.confidence, truth.empty() ? "" : "; red: population value", med))
      .x_label(x_label.empty() ? "Weighted mean" : x_label)
      .y_label("")
      .x_limits(lo - pad, hi + pad)
      .y_limits(0.4, static_cast<double>(k) + 0.6);
  return p;
}

RLayout plot_calibration_weights(const std::vector<double>& base_weights, const CalibrationResult& result, double lower,
                                 double upper, const std::vector<double>& covariate, const std::string& covariate_name) {
  const std::size_t n = base_weights.size();
  if (n == 0) throw std::invalid_argument("plot_calibration_weights: no units");
  if (result.g.size() != n || result.weights.size() != n)
    throw std::invalid_argument("plot_calibration_weights: result is for a different number of units");
  if (!covariate.empty() && covariate.size() != n) throw std::invalid_argument("plot_calibration_weights: one covariate value per unit");
  const auto kish = [](const std::vector<double>& w) {
    double s = 0, s2 = 0;
    for (double v : w) s += v, s2 += v * v;
    return s * s / s2;
  };
  const double gmin = *std::ranges::min_element(result.g), gmax = *std::ranges::max_element(result.g);
  double lo = gmin, hi = gmax;
  if (std::isfinite(lower)) lo = std::min(lo, lower);
  if (std::isfinite(upper)) hi = std::max(hi, upper);
  const double pad = 0.05 * std::max(hi - lo, 0.1);
  auto h = RPlot::create();
  {
    const std::size_t bins = 30;
    const double width = std::max(gmax - gmin, 1e-9) / static_cast<double>(bins);
    std::vector<double> count(bins, 0.0);
    for (double g : result.g) count[std::min(bins - 1, static_cast<std::size_t>((g - gmin) / width))] += 1;
    for (std::size_t b = 0; b < bins; ++b)
      if (count[b] > 0) {
        const double a = gmin + width * static_cast<double>(b), e = a + width;
        h.polygon({a, e, e, a}, {0, 0, count[b], count[b]}, RGBA{37, 99, 235, 0.6}, true);
      }
  }
  h.abline_v(1.0, kInk, 1.2);
  if (std::isfinite(lower)) h.abline_v(lower, kRed, 1.6);
  if (std::isfinite(upper)) h.abline_v(upper, kRed, 1.6);
  h.title("Calibration factors")
      .subtitle(std::format("g from {:.2g} to {:.2g}; effective n {:.1f} → {:.1f}", gmin, gmax, kish(base_weights), kish(result.weights)))
      .x_label(std::isfinite(lower) || std::isfinite(upper) ? "g = calibrated / design weight (red: bounds)" : "g = calibrated / design weight")
      .y_label("Units")
      .x_limits(lo - pad, hi + pad);
  auto layout = RLayout::create(1, covariate.empty() ? 1 : 2);
  layout.add(h);
  if (!covariate.empty()) {
    auto s = RPlot::create();
    s.points(covariate, result.g, RGBA{37, 99, 235, 0.45}, 3.5);
    s.abline_h(1.0, kInk, 1.0);
    if (std::isfinite(lower)) s.abline_h(lower, kRed, 1.4);
    if (std::isfinite(upper)) s.abline_h(upper, kRed, 1.4);
    s.title("Factor against " + (covariate_name.empty() ? std::string("covariate") : covariate_name))
        .subtitle("each point is a respondent")
        .x_label(covariate_name.empty() ? "Covariate" : covariate_name)
        .y_label("g")
        .y_limits(lo - pad, hi + pad);
    layout.add(s);
  }
  return layout;
}

} // namespace datamunge::stats
