/// @file bayes_inference_plots_tests.cpp
/// @brief Checks predictive-check, calibration, comparison and approximate-inference figures
/// against the quantities they draw.

#include <datamunge/bayes/autodiff_model.hpp>
#include <datamunge/bayes/inference_plots.hpp>
#include <datamunge/bayes/predictive_plots.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <random>
#include <string>

namespace by = datamunge::bayes;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {

std::vector<const g::DataSeries*> of_kind(const g::Plot& p, Kind k) {
  std::vector<const g::DataSeries*> out;
  for (const auto& d : p.series())
    if (d.kind == k) out.push_back(&d);
  return out;
}

bool contains(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

} // namespace

TEST(BayesInferencePlots, PpcStatisticReportsTheTailProbability) {
  const std::vector<double> y{0, 1, 2, 3, 10};
  by::Replicates yrep;
  for (int r = 0; r < 40; ++r) yrep.push_back({0, 1, 2, 3, static_cast<double>(r % 20)});
  const auto mx = [](const std::vector<double>& v) { return *std::ranges::max_element(v); };
  const auto p = by::plot_ppc_statistic(y, yrep, mx, "max");
  // Replicates with max >= 10: r % 20 in 10..19, i.e. half.
  EXPECT_TRUE(contains(p.subtitle_text(), "observed 10; Pr(T(y_rep) ≥ T(y)) = 0.500 over 40 replicates"));
  EXPECT_THROW((void)by::plot_ppc_statistic(y, {{1, 2}}, mx, "max"), std::invalid_argument);
}

TEST(BayesInferencePlots, PredictiveIntervalsAreReplicateQuantiles) {
  by::Replicates yrep;
  for (int r = 0; r < 101; ++r) yrep.push_back({static_cast<double>(r), static_cast<double>(2 * r)});
  const auto p = by::plot_predictive_intervals({50, 300}, yrep);
  const auto seg = of_kind(p, Kind::Segment);
  ASSERT_GE(seg.size(), 2u);
  // First segment layer: 90% intervals, endpoints (x, q05) -> (x, q95).
  EXPECT_NEAR(seg[0]->y[0], 5.0, 1e-9);
  EXPECT_NEAR(seg[0]->y[1], 95.0, 1e-9);
  EXPECT_NEAR(seg[0]->y[3], 190.0, 1e-9);
  EXPECT_TRUE(contains(p.subtitle_text(), "1 of 2 observations outside"));
}

TEST(BayesInferencePlots, DiscretePpcShowsObservedShares) {
  const std::vector<double> y{0, 0, 0, 1};
  const auto p = by::plot_ppc_density(y, {{0, 1, 1, 2}, {0, 0, 1, 1}}, 10, true);
  const auto bars = of_kind(p, Kind::Polygon);
  ASSERT_EQ(bars.size(), 2u);  // values 0 and 1 observed
  EXPECT_NEAR(*std::ranges::max_element(bars[0]->y), 0.75, 1e-12);
  EXPECT_NEAR(*std::ranges::max_element(bars[1]->y), 0.25, 1e-12);
}

TEST(BayesInferencePlots, LooPitEqualsTheCdfWhenDrawsAgree) {
  // Identical draws give equal weights, so the PIT is the common CDF value.
  const std::vector<std::vector<double>> ll(30, {-1.0, -2.0});
  const std::vector<std::vector<double>> cdf(30, {0.25, 0.8});
  const auto pit = by::loo_pit(ll, cdf);
  EXPECT_NEAR(pit[0], 0.25, 1e-12);
  EXPECT_NEAR(pit[1], 0.8, 1e-12);
}

TEST(BayesInferencePlots, EcdfBandHasItsSimultaneousCoverage) {
  const auto band = by::uniform_ecdf_band(100, 50, 0.05, 2000, 3);
  std::mt19937_64 rng(11);
  std::uniform_real_distribution<double> u;
  int outside = 0;
  const int trials = 1000;
  for (int t = 0; t < trials; ++t) {
    std::vector<double> v(100);
    for (double& x : v) x = u(rng);
    std::ranges::sort(v);
    bool out = false;
    std::size_t c = 0;
    for (std::size_t k = 0; k < band.z.size(); ++k) {
      while (c < v.size() && v[c] <= band.z[k]) ++c;
      const double d = static_cast<double>(c) / 100.0 - band.z[k];
      out = out || d < band.lower[k] - 1e-12 || d > band.upper[k] + 1e-12;
    }
    outside += out;
  }
  EXPECT_GT(outside, 20);
  EXPECT_LT(outside, 85);
  EXPECT_LT(band.gamma, 0.05);  // pointwise level is stricter than the simultaneous one
}

TEST(BayesInferencePlots, LooPitFlagsOverconfidentPredictions) {
  std::vector<double> pit;
  for (int i = 0; i < 100; ++i) pit.push_back(i % 2 == 0 ? 0.01 + 0.0005 * i : 0.99 - 0.0005 * i);
  const auto l = by::plot_loo_pit(pit);
  EXPECT_FALSE(contains(l.panel(1).subtitle_text(), "outside at 0 of"));
  std::vector<double> uniform;
  for (int i = 0; i < 100; ++i) uniform.push_back((i + 0.5) / 100.0);
  EXPECT_TRUE(contains(by::plot_loo_pit(uniform).panel(1).subtitle_text(), "outside at 0 of"));
}

TEST(BayesInferencePlots, ParetoKMarksObservationsAboveTheThreshold) {
  by::PsisLooResult r;
  r.k_threshold = 0.7;
  for (double k : {0.1, 0.9, 0.3, 1.2}) r.pointwise.push_back({.pareto_k = k});
  const auto p = by::plot_pareto_k(r);
  const auto pts = of_kind(p, Kind::Scatter);
  ASSERT_EQ(pts.size(), 2u);
  EXPECT_EQ(pts[1]->x, (std::vector<double>{2, 4}));
  EXPECT_TRUE(contains(p.subtitle_text(), "2 of 4 above 0.7 (red); 1 above 1"));
}

TEST(BayesInferencePlots, ModelComparisonDrawsPairedDifferences) {
  by::PsisLooResult a, b;
  a.pointwise = {{.elpd = -1.0}, {.elpd = -2.0}, {.elpd = -1.5}};
  b.pointwise = {{.elpd = -1.4}, {.elpd = -2.1}, {.elpd = -2.5}};
  a.elpd_loo = -4.5, b.elpd_loo = -6.0, a.se_elpd_loo = b.se_elpd_loo = 1.0;
  const auto p = by::plot_model_comparison({b, a}, {"B", "A"});
  EXPECT_TRUE(contains(p.subtitle_text(), "best: A"));
  const auto c = by::loo_compare(a, b);
  const auto pts = of_kind(p, Kind::Scatter);
  ASSERT_EQ(pts.size(), 2u);
  EXPECT_NEAR(pts[1]->x[0], a.elpd_loo + c.elpd_diff, 1e-12);
}

TEST(BayesInferencePlots, SbcHistogramMatchesRankCounts) {
  by::SbcResult r;
  r.posterior_draws = 19;
  by::SbcParameter q;
  for (std::size_t i = 0; i < 40; ++i) q.ranks.push_back(i % 2 == 0 ? 0 : 19);
  q.histogram = {20, 0, 0, 20};
  r.parameters.push_back(q);
  const auto l = by::plot_sbc(r, {"θ"});
  // Bars after the grey band polygon: density = count × bins / n = 20 × 4 / 40 = 2 at the ends.
  const auto polys = of_kind(l.panel(0), Kind::Polygon);
  ASSERT_EQ(polys.size(), 5u);
  EXPECT_NEAR(*std::ranges::max_element(polys[1]->y), 2.0, 1e-12);
  EXPECT_NEAR(*std::ranges::max_element(polys[2]->y), 0.0, 1e-12);
}

TEST(BayesInferencePlots, VariationalReportsTheSdRatio) {
  by::AdviResult fit;
  fit.elbo_history = {-3, -2, -1.9};
  std::vector<std::vector<double>> ref;
  for (int i = 0; i < 200; ++i) {
    const double z = (i - 99.5) / 50.0;
    fit.draws.push_back({z});
    ref.push_back({2 * z});
  }
  const auto l = by::plot_variational(fit, {"θ"}, ref, 50);
  EXPECT_TRUE(contains(l.panel(1).subtitle_text(), "SD ratio (variational / reference) 0.50"));
  const auto pts = of_kind(l.panel(0), Kind::Scatter);
  ASSERT_EQ(pts.size(), 1u);
  EXPECT_EQ(pts[0]->x, (std::vector<double>{50, 100, 150}));
  EXPECT_EQ(pts[0]->y, fit.elbo_history);
}

TEST(BayesInferencePlots, SmcGenealogyCountsSurvivingAncestors) {
  by::SmcResult r;
  r.particles.assign(4, {0.0});
  by::SmcStage a{.temperature = 0.3, .ess = 1.0, .resampled = true, .acceptance_rate = 0.5, .scale = 1};
  a.ancestors = {0, 0, 2, 2};
  by::SmcStage b{.temperature = 1.0, .ess = 3.0, .resampled = true, .acceptance_rate = 0.4, .scale = 1};
  b.ancestors = {2, 2, 2, 3};
  r.stages = {a, b};
  const auto l = by::plot_smc(r);
  // Final particles descend from stage-1 particles {2, 3}, whose parent is particle 2.
  EXPECT_TRUE(contains(l.panel(3).subtitle_text(), "descend from 1 of 4 initial particles"));
  EXPECT_TRUE(contains(l.panel(1).subtitle_text(), "resampled at 2 of 2 stages"));
}

TEST(BayesInferencePlots, SmcRecordsAncestorsWhenResampling) {
  const auto res = by::sequential_monte_carlo(
      [](const std::vector<double>& t) { return -0.5 * t[0] * t[0]; },
      [](const std::vector<double>& t) { return -8.0 * (t[0] - 1) * (t[0] - 1); },
      [](datamunge::random::SplitMix64& g) { return std::vector<double>{g.normal()}; }, {.particles = 200, .seed = 4});
  bool any = false;
  for (const auto& s : res.stages) {
    EXPECT_EQ(s.ancestors.empty(), !s.resampled);
    if (s.resampled) {
      any = true;
      EXPECT_EQ(s.ancestors.size(), 200u);
      EXPECT_TRUE(std::ranges::is_sorted(s.ancestors));  // systematic resampling
    }
  }
  EXPECT_TRUE(any);
}

TEST(BayesInferencePlots, ImportanceWeightsAreNormalisedAndTheTailFitIsReported) {
  std::mt19937_64 rng(2);
  std::normal_distribution<double> z;
  std::vector<double> lr;
  for (int i = 0; i < 2000; ++i) {
    const double x = 0.6 * z(rng);  // narrow proposal for a N(0, 1) target
    lr.push_back(-0.5 * x * x + 0.5 * x * x / 0.36);
  }
  const auto l = by::plot_importance_weights(lr);
  const auto pts = of_kind(l.panel(0), Kind::Scatter);
  ASSERT_EQ(pts.size(), 1u);
  EXPECT_NEAR(std::accumulate(pts[0]->y.begin(), pts[0]->y.end(), 0.0), 1.0, 1e-9);
  const auto s = by::pareto_smoothed_importance_sampling(lr);
  EXPECT_TRUE(contains(l.panel(1).subtitle_text(), std::format("k = {:.2f}", s.pareto_k)));
  EXPECT_GT(s.pareto_k, 0.5);
  EXPECT_TRUE(std::isfinite(s.pareto_sigma));
  EXPECT_GT(s.tail_cutoff, 0.0);
  EXPECT_LT(s.tail_cutoff, 1.0);
}

TEST(BayesInferencePlots, GridHdrShadesTheSmallestSetWithTheMass) {
  by::LogDensity f([](const std::vector<double>& t) { return -0.5 * (t[0] * t[0] + t[1] * t[1] / 4); });
  const auto post = by::grid_posterior(f, {-6, -10}, {6, 10}, 120);
  // The joint density integrates to 1 over the grid.
  const double cell = (12.0 / 120) * (20.0 / 120);
  double total = 0;
  for (const auto& row : post.joint_density) total += std::accumulate(row.begin(), row.end(), 0.0) * cell;
  EXPECT_NEAR(total, 1.0, 1e-9);
  const auto l = by::plot_grid_posterior(post, {"a", "b"}, 0.9);
  // Shaded cells of the first marginal hold at least 90% of the mass, and dropping the lowest
  // shaded cell would leave less than 90%.
  const double h = 0.1;
  std::vector<double> shaded;
  for (const auto* p : of_kind(l.panel(0), Kind::Polygon)) shaded.push_back(*std::ranges::max_element(p->y));
  double mass = 0;
  for (double v : shaded) mass += v * h;
  EXPECT_GE(mass, 0.9 - 1e-9);
  EXPECT_LT(mass - *std::ranges::min_element(shaded) * h, 0.9);
  EXPECT_TRUE(contains(l.panel(0).subtitle_text(), "in 1 piece"));
  EXPECT_EQ(l.panel_count(), 3u);
}

TEST(BayesInferencePlots, InlaMarginalIsWeightPerVolumeAndIntervalsAreMixtureQuantiles) {
  by::INLAResult r;
  r.theta_dim = 1;
  r.theta_grid = {1.0, 0.5, 1.5};
  r.theta_grid_weights = {0.5, 0.25, 0.25};
  r.theta_grid_cell_volumes = {0.5, 0.5, 0.5};
  r.theta_log_posterior = {0, -1, -1};
  r.conditional_means = {{2.0}, {2.0}, {2.0}};
  r.conditional_covariances.assign(3, datamunge::linalg::DenseMatrix<double>(1, 1, 4.0));
  const auto l = by::plot_inla(r, {"τ"});
  const auto lines = of_kind(l.panel(0), Kind::Line);
  ASSERT_EQ(lines.size(), 1u);
  EXPECT_EQ(lines[0]->x, (std::vector<double>{0.5, 1.0, 1.5}));  // sorted by theta
  EXPECT_EQ(lines[0]->y, (std::vector<double>{0.5, 1.0, 0.5}));
  // All components equal N(2, 2^2): the 95% interval is 2 ± 1.95996 × 2.
  const auto seg = of_kind(l.panel(2), Kind::Segment);
  ASSERT_EQ(seg.size(), 1u);
  EXPECT_NEAR(seg[0]->x[0], 2 - 1.959964 * 2, 1e-4);
  EXPECT_NEAR(seg[0]->x[1], 2 + 1.959964 * 2, 1e-4);
}
