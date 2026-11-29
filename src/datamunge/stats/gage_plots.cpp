/// @file gage_plots.cpp
/// @brief Gage R&R six-pack display.

#include <datamunge/stats/gage_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

const std::array<RGBA, 6> kOps{RGBA{37, 99, 235}, RGBA{220, 38, 38}, RGBA{22, 163, 74}, RGBA{217, 119, 6}, RGBA{124, 58, 237},
                               RGBA{8, 145, 178}};

const GageComponent* find(const GageStudy& g, const std::string& name) {
  for (const auto& c : g.components)
    if (c.source == name) return &c;
  return nullptr;
}

} // namespace

RLayout plot_gage_rr(const std::vector<double>& values, std::size_t parts, std::size_t operators, std::size_t replicates,
                     const GageOptions& options, const std::vector<std::string>& operator_names, const std::string& units) {
  const auto g = gage_rr(values, parts, operators, replicates, options);
  if (!operator_names.empty() && operator_names.size() != operators)
    throw std::invalid_argument("plot_gage_rr: one name per operator");
  std::vector<std::string> on = operator_names;
  if (on.empty())
    for (std::size_t o = 0; o < operators; ++o) on.push_back(std::format("Operator {}", static_cast<char>('A' + o % 26)));
  const auto at = [&](std::size_t p, std::size_t o, std::size_t r) { return values[(p * operators + o) * replicates + r]; };
  const std::string ylab = units.empty() ? "Measurement" : units;
  const bool tol = std::isfinite(options.tolerance);
  // 1. Components of variation.
  auto comp = RPlot::create();
  const char* names[4]{"Total Gage R&R", "Repeatability", "Reproducibility", "Part-to-Part"};
  const char* short_names[4]{"Gage R&R", "Repeat", "Reprod", "Part-to-part"};
  const std::size_t measures = tol ? 3 : 2;
  const double bw = 0.8 / static_cast<double>(measures);
  const RGBA mc[3]{kBlue, RGBA{147, 179, 245}, kGrey};
  const char* mlab[3]{"% contribution", "% study variation", "% tolerance"};
  std::vector<double> pos;
  std::vector<std::string> lab;
  double top = 0;
  for (std::size_t k = 0; k < 4; ++k) {
    const auto* c = find(g, names[k]);
    if (!c) continue;
    const double vals[3]{c->percent_contribution, c->percent_study_variation, c->percent_tolerance};
    for (std::size_t m = 0; m < measures; ++m) {
      const double x0 = static_cast<double>(k) - 0.4 + bw * static_cast<double>(m);
      if (std::isfinite(vals[m])) {
        comp.polygon({x0, x0 + bw * 0.92, x0 + bw * 0.92, x0}, {0, 0, vals[m], vals[m]}, mc[m], true);
        top = std::max(top, vals[m]);
      }
    }
    pos.push_back(static_cast<double>(k)), lab.push_back(short_names[k]);
  }
  for (std::size_t m = 0; m < measures; ++m) comp.lines({kNaN}, {kNaN}, mlab[m], mc[m], 6.0);
  comp.abline_h(10, RGBA{148, 163, 184}, 1.0).abline_h(30, RGBA{148, 163, 184}, 1.0);
  comp.x_ticks(pos, lab);
  const auto* grr = find(g, "Total Gage R&R");
  comp.title("Components of variation")
      .subtitle(std::format("Gage R&R {:.1f}% of study variation{}; {} distinct categories", grr ? grr->percent_study_variation : kNaN,
                            tol && grr ? std::format(", {:.1f}% of tolerance", grr->percent_tolerance) : std::string(), g.distinct_categories))
      .x_label("")
      .y_label("Percent")
      .x_limits(-0.6, 3.6)
      .y_limits(0, std::max(110.0, 1.35 * top));
  // 2. By part.
  auto bp = RPlot::create();
  std::vector<double> px, pm;
  for (std::size_t p = 0; p < parts; ++p) {
    double s = 0;
    for (std::size_t o = 0; o < operators; ++o)
      for (std::size_t r = 0; r < replicates; ++r) {
        const double off = operators > 1 ? -0.2 + 0.4 * static_cast<double>(o) / static_cast<double>(operators - 1) : 0.0;
        bp.points({static_cast<double>(p + 1) + off}, {at(p, o, r)}, RGBA{100, 116, 139, 0.6}, 3);
        s += at(p, o, r);
      }
    px.push_back(static_cast<double>(p + 1)), pm.push_back(s / static_cast<double>(operators * replicates));
  }
  bp.lines(px, pm, kInk, 1.6).points(px, pm, kInk, 5);
  bp.title("Measurements by part").subtitle("grey: all measurements; black: part means").x_label("Part").y_label(ylab);
  // 3. By operator.
  auto bo = RPlot::create();
  std::vector<double> ox, om;
  for (std::size_t o = 0; o < operators; ++o) {
    std::vector<double> ys;
    for (std::size_t p = 0; p < parts; ++p)
      for (std::size_t r = 0; r < replicates; ++r) ys.push_back(at(p, o, r));
    std::vector<double> xs;
    for (std::size_t k = 0; k < ys.size(); ++k) xs.push_back(static_cast<double>(o + 1) - 0.18 + 0.36 * static_cast<double>(k % 7) / 6.0);
    RGBA col = kOps[o % kOps.size()];
    col.alpha = 0.45;
    bo.points(xs, ys, col, 3.2);
    double m = 0;
    for (double v : ys) m += v / static_cast<double>(ys.size());
    ox.push_back(static_cast<double>(o + 1)), om.push_back(m);
  }
  bo.lines(ox, om, kInk, 1.6).points(ox, om, kInk, 6);
  bo.x_ticks(ox, on);
  bo.title("Measurements by operator").subtitle("black: operator means").x_label("").y_label(ylab).x_limits(0.5, static_cast<double>(operators) + 0.5);
  // 4. Interaction.
  auto ip = RPlot::create();
  double mlo = 1e300, mhi = -1e300;
  for (std::size_t o = 0; o < operators; ++o) {
    std::vector<double> m;
    for (std::size_t p = 0; p < parts; ++p) {
      double s = 0;
      for (std::size_t r = 0; r < replicates; ++r) s += at(p, o, r);
      m.push_back(s / static_cast<double>(replicates));
      mlo = std::min(mlo, m.back()), mhi = std::max(mhi, m.back());
    }
    ip.lines(px, m, on[o], kOps[o % kOps.size()], 1.8).points(px, m, kOps[o % kOps.size()], 4);
  }
  double ip_p = kNaN;
  for (const auto& a : g.anova)
    if (a.source == "Part x Operator") ip_p = a.p_value;
  ip.title("Operator × part interaction")
      .subtitle(g.interaction_pooled ? std::format("interaction pooled into repeatability (p > {:g})", options.pool_interaction_above)
                : std::isfinite(ip_p)  ? std::format("interaction p = {:.3g}", ip_p)
                                       : std::string("means of the replicates"))
      .x_label("Part")
      .y_label(ylab)
      .y_limits(mlo - 0.05 * (mhi - mlo), mhi + 0.35 * (mhi - mlo));
  auto layout = RLayout::create(2, 2);
  layout.add(comp).add(bp).add(bo).add(ip);
  return layout;
}

} // namespace datamunge::stats
