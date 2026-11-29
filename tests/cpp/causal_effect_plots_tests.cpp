/// @file causal_effect_plots_tests.cpp
/// @brief Checks the causal-effect figures (balance, RD, DiD, synthetic control, mediation,
/// sensitivity, weak instruments, MSM, heterogeneity, DAG paths) against the quantities they draw.

#include <datamunge/causal/balance_plots.hpp>
#include <datamunge/causal/dag_plots.hpp>
#include <datamunge/causal/did_plots.hpp>
#include <datamunge/causal/evalue.hpp>
#include <datamunge/causal/heterogeneity.hpp>
#include <datamunge/causal/heterogeneity_plots.hpp>
#include <datamunge/causal/mediation_plots.hpp>
#include <datamunge/causal/msm_plots.hpp>
#include <datamunge/causal/rd_plots.hpp>
#include <datamunge/causal/sensitivity_plots.hpp>
#include <datamunge/causal/synthetic_control_plots.hpp>
#include <datamunge/causal/weak_iv_plots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace dc = datamunge::causal;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;
using Matrix = datamunge::linalg::DenseMatrix<double>;

namespace {

std::vector<const g::DataSeries*> of_kind(const g::Plot& p, Kind k) {
  std::vector<const g::DataSeries*> out;
  for (const auto& d : p.series())
    if (d.kind == k) out.push_back(&d);
  return out;
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

} // namespace

TEST(BalancePlots, LovePlotDrawsAbsoluteDifferences) {
  dc::CovariateBalance before, after;
  before.standardized_difference = {0.4, -0.3};
  before.variance_ratio = {2.0, std::nan("")};
  after.standardized_difference = {0.05, -0.02};
  after.variance_ratio = {1.1, std::nan("")};
  const auto l = dc::plot_balance({before, after}, {"before", "after"}, {"age", "male"});
  const auto pts = of_kind(l.panel(0), Kind::Scatter);
  ASSERT_EQ(pts.size(), 2u);
  EXPECT_DOUBLE_EQ(pts[0]->x[0], 0.4);
  EXPECT_DOUBLE_EQ(pts[0]->x[1], 0.3);
  EXPECT_DOUBLE_EQ(pts[1]->x[1], 0.02);
  // Variance ratios are drawn on the log10 scale; the binary covariate is skipped.
  const auto vr = of_kind(l.panel(1), Kind::Scatter);
  ASSERT_EQ(vr[0]->x.size(), 1u);
  EXPECT_NEAR(vr[0]->x[0], std::log10(2.0), 1e-12);
  EXPECT_TRUE(has(l.panel(0).subtitle_text(), "before 0.400, after 0.050"));
}

TEST(BalancePlots, OverlapAndWeightSummaries) {
  const auto p = dc::plot_propensity_overlap({0.2, 0.5, 0.9, 0.1, 0.4, 0.6}, {1, 1, 1, 0, 0, 0});
  EXPECT_TRUE(has(p.subtitle_text(), "1 treated, 1 controls"));
  // ESS = (sum w)^2 / sum w^2: treated (1 + 1 + 2)^2 / 6, controls 2.
  const auto w = dc::plot_weights({1, 1, 2, 1, 1}, {1, 1, 1, 0, 0}, {1.5});
  EXPECT_TRUE(has(w.subtitle_text(), "treated 2.67 of 3, controls 2 of 2; 1 above 1.5"));
}

TEST(RdPlots, DensityTestDetectsHeaping) {
  std::mt19937_64 rng(5);
  std::uniform_real_distribution<double> u(-1, 1);
  std::vector<double> clean, moved;
  for (int i = 0; i < 4000; ++i) {
    const double x = u(rng);
    clean.push_back(x);
    moved.push_back(x < 0 && x > -0.2 && i % 2 == 0 ? -x : x);
  }
  const auto a = dc::rd_density_test(clean);
  const auto b = dc::rd_density_test(moved);
  EXPECT_LT(std::abs(a.z), 2.5);
  EXPECT_GT(b.z, 5);
  // The histogram is a density: heights times bin width sum to one.
  double area = 0;
  for (double h : a.bin_heights) area += h * a.bin_width;
  EXPECT_NEAR(area, 1.0, 1e-12);
  EXPECT_NEAR(a.density_left, 0.5, 0.1);
  const auto p = dc::plot_rd_density(b);
  const auto seg = of_kind(p, Kind::Segment);
  ASSERT_FALSE(seg.empty());
  EXPECT_DOUBLE_EQ(seg.back()->y[0], b.density_left);
  EXPECT_DOUBLE_EQ(seg.back()->y[1], b.density_right);
}

TEST(RdPlots, BandwidthPanelRefitsAtEachScale) {
  std::vector<double> x, y;
  for (int i = 0; i < 400; ++i) {
    x.push_back(-1 + 2 * (i + 0.5) / 400);
    y.push_back(x.back() + (x.back() >= 0) + 0.3 * std::sin(37.0 * i));
  }
  const auto fit = dc::regression_discontinuity(y, x);
  const auto l = dc::plot_rd(y, x, {}, 10, {0.5, 1.0, 2.0});
  const auto pts = of_kind(l.panel(1), Kind::Scatter);
  ASSERT_EQ(pts.size(), 1u);
  ASSERT_EQ(pts[0]->x.size(), 3u);
  EXPECT_NEAR(pts[0]->x[1], fit.h_left, 1e-12);
  // At the selected bandwidth (with b at least h) the estimate matches the default fit.
  auto o = dc::RdOptions{};
  o.bandwidth = fit.h_left;
  o.bias_bandwidth = std::max(fit.b_left, fit.h_left);
  EXPECT_NEAR(pts[0]->y[1], dc::regression_discontinuity(y, x, o).conventional.estimate, 1e-12);
  // The red jump segment joins the two boundary limits.
  const auto seg = of_kind(l.panel(0), Kind::Segment);
  EXPECT_DOUBLE_EQ(seg.back()->y[0], fit.left_limit);
  EXPECT_DOUBLE_EQ(seg.back()->y[1], fit.right_limit);
}

TEST(DidPlots, EventStudyCountsExcludingPreIntervals) {
  dc::StaggeredDid r;
  r.event_study = {{-3, 0.5, 0.1, 0.3, 0.7}, {-2, 0.0, 0.1, -0.2, 0.2}, {0, 1.0, 0.1, 0.8, 1.2}};
  r.dynamic_overall = {0, 1.0, 0.1, 0.8, 1.2};
  const auto p = dc::plot_event_study(r, {0, 0, 1});
  EXPECT_TRUE(has(p.subtitle_text(), "1 of 2 intervals exclude 0"));
  EXPECT_EQ(of_kind(p, Kind::Line).size(), 1u);
}

TEST(DidPlots, CounterfactualFollowsTheNeverTreatedChange) {
  // Treated cohort (adopts in 2): 1 -> 3; never treated: 1 -> 1.5. Counterfactual at t = 2 is 1.5.
  const auto p = dc::plot_did_trends({0, 0, 1, 1}, {1, 2, 1, 2}, {2, 2, 0, 0}, {1, 3, 1, 1.5});
  const auto seg = of_kind(p, Kind::Segment);
  ASSERT_EQ(seg.size(), 1u);
  for (std::size_t k = 0; k < seg[0]->x.size(); ++k)
    EXPECT_NEAR(seg[0]->y[k], 1 + 0.5 * (seg[0]->x[k] - 1), 1e-12);
}

TEST(SyntheticControlPlots, PanelsMatchTheFit) {
  dc::SyntheticControlData d;
  d.treated_predictors = {2.0, 3.0};
  d.donor_predictors = Matrix(2, 3, {1, 3, 5, 2, 4, 9});
  d.treated_outcome = {2, 3, 9};
  d.donor_outcomes = Matrix(3, 3, {1, 3, 6, 2, 4, 8, 3, 3, 9});
  d.fit_periods = {0, 1};
  d.treatment_period = 2;
  const auto r = dc::synthetic_control_placebos(d, {.predictor_weights = {1, 1}});
  const auto l = dc::plot_synthetic_control(d, r);
  ASSERT_EQ(l.panel_count(), 4u);
  const auto gap = of_kind(l.panel(1), Kind::Line);
  ASSERT_EQ(gap.size(), 1u);
  for (std::size_t t = 0; t < 3; ++t) EXPECT_DOUBLE_EQ(gap[0]->y[t], r.treated.gap[t]);
  // One grey line per included placebo plus the treated gap.
  EXPECT_EQ(of_kind(l.panel(3), Kind::Line).size(), r.included.size() + 1);
  EXPECT_TRUE(has(l.panel(3).subtitle_text(), std::format("p = {:.3f}", r.p_value)));
}

TEST(MediationPlots, DiagramShowsPathsAndEffects) {
  dc::MediationResult r;
  r.mediator_coefficients = {0.5, 0.8};
  r.outcome_coefficients = {0.2, 0.4, 0.6, 0.5};
  r.indirect_treated = {0.88, 0.1, 0.7, 1.05};
  r.direct_control = {0.65, 0.1, 0.45, 0.85};
  r.total = {1.53, 0.1, 1.3, 1.75};
  r.proportion_mediated = {0.58, 0.05, 0.48, 0.68};
  const auto svg = dc::mediation_diagram(r, true).to_svg();
  EXPECT_FALSE(svg.empty());
  EXPECT_THROW((void)dc::mediation_diagram(r, true, {"a", "b"}), std::invalid_argument);
  r.outcome_coefficients.pop_back();
  EXPECT_THROW((void)dc::mediation_diagram(r, true), std::invalid_argument);
  EXPECT_NO_THROW((void)dc::mediation_diagram(r, false));
}

TEST(Sensitivity, EValuesAndBiasFactor) {
  const auto e = dc::e_value(3.9, 1.8, 8.7);
  EXPECT_NEAR(e.point, 3.9 + std::sqrt(3.9 * 2.9), 1e-12);
  EXPECT_NEAR(e.limit, 3.0, 1e-12);
  // Protective estimates use the reciprocal and the upper limit.
  const auto p = dc::e_value(0.5, 0.3, 0.8);
  EXPECT_NEAR(p.point, 2 + std::sqrt(2.0), 1e-12);
  EXPECT_NEAR(p.limit, 1.25 + std::sqrt(1.25 * 0.25), 1e-12);
  EXPECT_DOUBLE_EQ(dc::e_value(1.3, 0.9, 1.8).limit, 1.0);
  // A confounder with both ratios equal to the E-value just explains the estimate away.
  for (double rr : {1.2, 2.0, 5.0}) EXPECT_NEAR(dc::bias_factor(dc::e_value(rr).point, dc::e_value(rr).point), rr, 1e-10);
  EXPECT_THROW((void)dc::bias_factor(0.9, 2), std::invalid_argument);
}

TEST(Sensitivity, PlotsTraceTheirCurves) {
  const auto ev = dc::plot_evalue(1.43, 1.25, 1.62, {2.25}, {2.5}, {"U"});
  const auto lines = of_kind(ev, Kind::Line);
  ASSERT_EQ(lines.size(), 2u);
  for (std::size_t k = 0; k < lines[0]->x.size(); ++k)
    EXPECT_NEAR(dc::bias_factor(lines[0]->x[k], lines[0]->y[k]), 1.43, 1e-9);
  std::vector<dc::RosenbaumBound> b(3);
  b[0].gamma = 1, b[0].p_upper = 0.01;
  b[1].gamma = 2, b[1].p_upper = 0.09;
  b[2].gamma = 3, b[2].p_upper = 0.4;
  EXPECT_TRUE(has(dc::plot_rosenbaum(b).subtitle_text(), "Γ ≈ 1.50"));
  b[1].gamma = 0.5;
  EXPECT_THROW((void)dc::plot_rosenbaum(b), std::invalid_argument);
}

TEST(WeakIvPlots, CurveIsTheAndersonRubinPValue) {
  std::vector<double> y, d;
  Matrix z(100, 1);
  for (int i = 0; i < 100; ++i) {
    z(i, 0) = std::sin(1.7 * i);
    d.push_back(z(i, 0) + 0.5 * std::cos(2.3 * i));
    y.push_back(2 * d.back() + 0.5 * std::sin(3.1 * i));
  }
  const auto l = dc::plot_weak_iv(y, d, z, {}, {}, {1.0, 2.0, 3.0});
  const auto curve = of_kind(l.panel(1), Kind::Line);
  ASSERT_EQ(curve.size(), 1u);
  for (std::size_t k = 0; k < 3; ++k) {
    const auto f = dc::weak_iv_inference(y, d, z, {}, {.null_value = curve[0]->x[k]});
    EXPECT_DOUBLE_EQ(curve[0]->y[k], f.ar_p_value);
  }
  const auto fit = dc::weak_iv_inference(y, d, z);
  EXPECT_TRUE(has(l.panel(0).subtitle_text(), std::format("F = {:.3g}", fit.first_stage_f)));
}

TEST(MsmPlots, DoseResponseAndBandUseTheCovariance) {
  dc::MsmFit fit;
  fit.coefficients = {2.0, -1.0};
  fit.covariance = {0.04, -0.01, -0.01, 0.01};
  const auto l = dc::plot_msm({1.0, 0.8, 1.3, 0.9}, {0, 0, 1, 1}, fit, dc::MsmFamily::linear, {0, 2});
  const auto line = of_kind(l.panel(1), Kind::Line);
  ASSERT_EQ(line.size(), 1u);
  EXPECT_DOUBLE_EQ(line[0]->y[0], 2.0);
  EXPECT_DOUBLE_EQ(line[0]->y[1], 0.0);
  // Means by interval are drawn on the log10 scale.
  const auto mean = of_kind(l.panel(0), Kind::Scatter);
  ASSERT_EQ(mean.size(), 1u);
  EXPECT_NEAR(mean[0]->y[0], std::log10(0.9), 1e-12);
  EXPECT_NEAR(mean[0]->y[1], std::log10(1.1), 1e-12);
  fit.covariance.pop_back();
  EXPECT_THROW((void)dc::plot_msm({1.0}, {0}, fit, dc::MsmFamily::linear, {0, 1}), std::invalid_argument);
}

TEST(MsmFit, CovarianceDiagonalMatchesStandardErrors) {
  std::mt19937_64 rng(9);
  std::normal_distribution<double> nd;
  Matrix x(60, 1);
  std::vector<double> y(60), w(60, 1.0);
  std::vector<std::size_t> id(60);
  for (std::size_t i = 0; i < 60; ++i) {
    x(i, 0) = nd(rng), y[i] = 1 + 2 * x(i, 0) + nd(rng), id[i] = i / 2;
  }
  const auto f = dc::fit_marginal_structural_model(y, x, w, id, dc::MsmFamily::linear);
  ASSERT_EQ(f.covariance.size(), 4u);
  EXPECT_NEAR(std::sqrt(f.covariance[0]), f.standard_errors[0], 1e-12);
  EXPECT_NEAR(std::sqrt(f.covariance[3]), f.standard_errors[1], 1e-12);
  EXPECT_DOUBLE_EQ(f.covariance[1], f.covariance[2]);
}

TEST(Heterogeneity, SubgroupsAndLinearProjection) {
  const auto s = dc::subgroup_effects({1, 3, 5, 7, 6}, {"a", "a", "b", "b", "b"});
  ASSERT_EQ(s.size(), 2u);
  EXPECT_EQ(s[1].size, 3u);
  EXPECT_DOUBLE_EQ(s[1].estimate, 6.0);
  EXPECT_NEAR(s[1].standard_error, std::sqrt(1.0 / 3), 1e-12);
  // Simple regression: slope Sxy / Sxx and HC1 variance sum (x - mean)^2 e^2 / Sxx^2 * n / (n - 2).
  const std::vector<double> xv{0, 1, 2, 3, 5}, yv{1, 3.5, 4.5, 7, 10};
  Matrix x(5, 1, xv);
  const auto b = dc::best_linear_projection(yv, x);
  double mx = 0, my = 0;
  for (std::size_t i = 0; i < 5; ++i) mx += xv[i] / 5, my += yv[i] / 5;
  double sxx = 0, sxy = 0;
  for (std::size_t i = 0; i < 5; ++i) sxx += (xv[i] - mx) * (xv[i] - mx), sxy += (xv[i] - mx) * (yv[i] - my);
  const double slope = sxy / sxx, icpt = my - slope * mx;
  double meat = 0;
  for (std::size_t i = 0; i < 5; ++i) {
    const double e = yv[i] - icpt - slope * xv[i];
    meat += (xv[i] - mx) * (xv[i] - mx) * e * e;
  }
  EXPECT_NEAR(b.coefficients[1], slope, 1e-12);
  EXPECT_NEAR(b.standard_errors[1], std::sqrt(meat / (sxx * sxx) * 5.0 / 3.0), 1e-12);
  EXPECT_NEAR(b.cate[4], icpt + slope * 5, 1e-12);
  const auto l = dc::plot_heterogeneous_effects(b, s, 4.0);
  const auto line = of_kind(l.panel(0), Kind::Line);
  ASSERT_EQ(line.size(), 1u);
  EXPECT_TRUE(std::ranges::is_sorted(line[0]->y));
}

TEST(DagPaths, ColliderAndMediatorRules) {
  // 0 L, 1 A, 2 Y, 3 M, 4 C, 5 U1, 6 U2 (the report's M-structure).
  const dc::DAG g(7, {{0, 1}, {0, 2}, {1, 3}, {3, 2}, {1, 2}, {5, 1}, {5, 4}, {6, 4}, {6, 2}});
  const auto count = [&](const std::vector<std::size_t>& z, bool causal, bool open) {
    std::size_t c = 0;
    for (const auto& p : dc::dag_paths(g, 1, 2, z)) c += p.causal == causal && p.open == open;
    return c;
  };
  EXPECT_EQ(dc::dag_paths(g, 1, 2).size(), 4u);
  EXPECT_EQ(count({}, false, true), 1u);      // only the path through L is open
  EXPECT_EQ(count({0}, false, true), 0u);     // L blocks it; C stays closed
  EXPECT_EQ(count({0, 4}, false, true), 1u);  // conditioning on the collider opens the M-path
  EXPECT_EQ(count({0, 3}, true, true), 1u);   // adjusting for M blocks the mediated path
  // Path status agrees with the backdoor criterion.
  EXPECT_TRUE(g.is_backdoor_adjustment(1, 2, {0}));
  EXPECT_FALSE(g.is_backdoor_adjustment(1, 2, {0, 4}));
  const auto svg = dc::dag_adjustment_diagram(g, 1, 2, {0, 4}, {{6, 3.4}, {0, 0}, {12, 0}, {6, -3}, {6, 7.5}, {0, 7.5}, {12, 7.5}})
                       .to_svg();
  EXPECT_FALSE(svg.empty());
}
