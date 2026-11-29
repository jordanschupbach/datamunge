/// @file stats_glm_plots_tests.cpp
/// @brief Checks GLM and count-model figures against the fitted models and direct computations.

#include <datamunge/stats/glm_plots.hpp>

#include <datamunge/datasets/datasets.hpp>
#include <datamunge/random/distributions.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace s = datamunge::stats;
namespace ds = datamunge::datasets;
namespace rnd = datamunge::random;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::dstruct::DataFrame;
using datamunge::linalg::DenseMatrix;

namespace {

/// Poisson data with a log-linear mean, simulated from the model itself.
DataFrame poisson_data(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = -1 + 2.0 * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = static_cast<double>(std::poisson_distribution<int>(std::exp(1 + 0.8 * x[i]))(rng));
  }
  DataFrame d;
  d.add_column("x", x);
  d.add_column("y", y);
  return d;
}

const datamunge::graphics::DataSeries& first_of(const datamunge::graphics::RPlot& p, Kind k, std::size_t skip = 0) {
  for (const auto& s : p.series())
    if (s.kind == k && skip-- == 0) return s;
  throw std::runtime_error("series not found");
}

} // namespace

TEST(GlmPlots, BinnedResidualsMatchDirectComputation) {
  const auto mt = ds::mtcars();
  const s::GLM fit(mt, "am ~ wt", {.family = s::GLMFamily::Binomial});
  const auto b = s::binned_residuals(fit.fitted_values(), fit.response(), 4);
  ASSERT_EQ(b.size.size(), 4u);
  EXPECT_EQ(std::accumulate(b.size.begin(), b.size.end(), std::size_t{0}), 32u);
  // The bins partition the sorted fitted values; the first bin holds the 8 smallest.
  std::vector<std::size_t> idx(32);
  std::iota(idx.begin(), idx.end(), 0);
  std::ranges::stable_sort(idx, [&](auto a, auto c) { return fit.fitted_values()[a] < fit.fitted_values()[c]; });
  double r = 0;
  for (std::size_t k = 0; k < 8; ++k) r += fit.response()[idx[k]] - fit.fitted_values()[idx[k]];
  EXPECT_NEAR(b.residual[0], r / 8, 1e-12);
  double v = 0;
  for (std::size_t k = 0; k < 8; ++k) v += fit.fitted_values()[idx[k]] * (1 - fit.fitted_values()[idx[k]]);
  EXPECT_NEAR(b.bound[0], 2 * std::sqrt(v) / 8, 1e-12);
  // Binomial maximum likelihood with an intercept: residuals sum to zero.
  double total = 0;
  for (std::size_t g = 0; g < 4; ++g) total += b.residual[g] * static_cast<double>(b.size[g]);
  EXPECT_NEAR(total, 0.0, 1e-6);
  const auto plot = s::plot_binned_residuals(b);
  std::vector<double> drawn;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Scatter) drawn.insert(drawn.end(), sr.y.begin(), sr.y.end());
  EXPECT_EQ(drawn.size(), 4u);
}

TEST(GlmPlots, QuantileResidualsAreExactForGaussianAndBracketedForCounts) {
  const auto mt = ds::mtcars();
  const s::GLM g(mt, "mpg ~ wt");
  const auto rg = s::randomized_quantile_residuals(g);
  const double sd = std::sqrt(g.dispersion());
  for (std::size_t i = 0; i < rg.size(); ++i)
    EXPECT_NEAR(rg[i], (g.response()[i] - g.fitted_values()[i]) / sd, 1e-9);

  const auto d = poisson_data(200, 3);
  const s::GLM p(d, "y ~ x", {.family = s::GLMFamily::Poisson});
  const auto rp = s::randomized_quantile_residuals(p, 11);
  for (std::size_t i = 0; i < rp.size(); ++i) {
    const auto k = static_cast<std::size_t>(p.response()[i]);
    const double mu = p.fitted_values()[i];
    const double lo = k ? rnd::normal_quantile(rnd::poisson_cdf(k - 1, mu)) : -8.0;
    const double hi = rnd::normal_quantile(rnd::poisson_cdf(k, mu));
    EXPECT_GE(rp[i], lo - 1e-9);
    EXPECT_LE(rp[i], hi + 1e-9);
  }
  // A correctly specified model gives roughly standard normal residuals.
  const double mean = std::accumulate(rp.begin(), rp.end(), 0.0) / rp.size();
  double var = 0;
  for (double v : rp) var += (v - mean) * (v - mean);
  EXPECT_NEAR(mean, 0.0, 0.2);
  EXPECT_NEAR(var / (rp.size() - 1), 1.0, 0.25);
  EXPECT_EQ(s::randomized_quantile_residuals(p, 11), rp);  // reproducible
  EXPECT_EQ(s::plot_quantile_residuals(p.fitted_values(), rp).panel_count(), 2u);
}

TEST(GlmPlots, HalfNormalEnvelopeSortsResidualsAndCoversAGoodModel) {
  const auto d = poisson_data(80, 5);
  const s::GLM fit(d, "y ~ x", {.family = s::GLMFamily::Poisson});
  const auto e = s::half_normal_envelope(fit, d, 39, 2);
  ASSERT_EQ(e.observed.size(), 80u);
  auto a = fit.standardized_residuals();
  for (double& v : a) v = std::abs(v);
  std::ranges::sort(a);
  for (std::size_t i = 0; i < a.size(); ++i) EXPECT_DOUBLE_EQ(e.observed[i], a[i]);
  EXPECT_NEAR(e.quantile.front(), rnd::normal_quantile((1 + 80 - 0.125) / 160.5), 1e-12);
  std::size_t outside = 0;
  for (std::size_t i = 0; i < 80; ++i) {
    EXPECT_LE(e.lower[i], e.median[i]);
    EXPECT_LE(e.median[i], e.upper[i]);
    outside += e.observed[i] > e.upper[i] || e.observed[i] < e.lower[i];
  }
  EXPECT_LT(outside, 20u);
  // Overdispersed counts fitted as Poisson leave the envelope at the top.
  std::mt19937_64 rng(9);
  auto od = d;
  for (std::size_t i = 0; i < 80; ++i) {
    const double mu = std::exp(1 + 0.8 * od.get_column("x").values()[i]);
    od.set_value("y", i, static_cast<double>(std::negative_binomial_distribution<int>(1, 1 / (1 + mu))(rng)));
  }
  const s::GLM bad(od, "y ~ x", {.family = s::GLMFamily::Poisson});
  const auto eb = s::half_normal_envelope(bad, od, 39, 2);
  EXPECT_GT(eb.observed.back(), eb.upper.back());
}

TEST(GlmPlots, LogisticCurveIsTheFittedProbability) {
  const auto mt = ds::mtcars();
  const s::GLM fit(mt, "am ~ wt", {.family = s::GLMFamily::Binomial});
  const auto plot = s::plot_logistic_curve(fit, mt, "wt");
  const auto& line = first_of(plot, Kind::Line);
  DataFrame q;
  q.add_column("wt", std::vector<double>{line.x[0], line.x[50]});
  const auto p = fit.predict(q);
  EXPECT_NEAR(line.y[0], p[0], 1e-12);
  EXPECT_NEAR(line.y[50], p[1], 1e-12);
  EXPECT_THROW((void)s::plot_logistic_curve(fit, mt, "hp"), std::invalid_argument);
  const s::GLM two(mt, "am ~ wt + hp", {.family = s::GLMFamily::Binomial});
  EXPECT_NO_THROW((void)s::plot_logistic_surface(two, mt, "wt", "hp", 12));
}

TEST(GlmPlots, OddsRatiosAreDrawnOnTheLogScale) {
  const auto mt = ds::mtcars();
  const s::GLM fit(mt, "am ~ wt + hp", {.family = s::GLMFamily::Binomial});
  const auto set = s::coefficient_set(fit, "ML", 0.9);
  ASSERT_EQ(set.terms.size(), 2u);
  const auto ci = fit.confidence_intervals(0.9);
  EXPECT_DOUBLE_EQ(set.terms[0].lower, ci[1].lower);
  const auto plot = s::plot_odds_ratios({set});
  const auto& pts = first_of(plot, Kind::Scatter);
  EXPECT_DOUBLE_EQ(pts.x[0], fit.coefficients()[1]);  // log odds ratio as position
  EXPECT_EQ(plot.title_text(), "Odds ratios");
}

TEST(GlmPlots, RootogramExpectedFrequenciesSumToTheSampleSize) {
  const auto d = poisson_data(150, 4);
  const s::GLM fit(d, "y ~ x", {.family = s::GLMFamily::Poisson});
  std::vector<std::size_t> counts;
  for (double v : fit.response()) counts.push_back(static_cast<std::size_t>(v));
  const auto r = s::rootogram(counts, s::poisson_probabilities(fit.fitted_values()), "Poisson", 60);
  EXPECT_NEAR(std::accumulate(r.expected.begin(), r.expected.end(), 0.0), 150.0, 1e-6);
  EXPECT_EQ(std::accumulate(r.observed.begin(), r.observed.end(), 0.0), 150.0);
  // Poisson maximum likelihood with an intercept matches the observed mean exactly.
  double mean_obs = 0, mean_exp = 0;
  for (std::size_t k = 0; k < r.count.size(); ++k) mean_obs += k * r.observed[k], mean_exp += k * r.expected[k];
  EXPECT_NEAR(mean_obs, mean_exp, 1e-5);
  // Zero-augmented probabilities sum to one, and the hurdle zero probability is the fitted one.
  DenseMatrix<double> x(counts.size(), 2);
  for (std::size_t i = 0; i < counts.size(); ++i) x(i, 0) = 1, x(i, 1) = d.get_column("x").values()[i];
  const auto h = s::hurdle_count_regression(x, x, counts);
  const auto ph = s::zero_augmented_probabilities(h);
  double total = 0;
  for (std::size_t k = 0; k < 80; ++k) total += ph(3, k);
  EXPECT_NEAR(total, 1.0, 1e-9);
  EXPECT_NEAR(ph(3, 0), h.fitted.zero_component_probability[3], 1e-12);
  const auto zi = s::zero_inflated_count_regression(x, x, counts);
  EXPECT_NEAR(s::zero_augmented_probabilities(zi)(5, 0), zi.fitted.zero_probability[5], 1e-9);
  const auto plot = s::plot_rootogram(r);
  const auto& curve = first_of(plot, Kind::Line);
  EXPECT_NEAR(curve.y[2], std::sqrt(r.expected[2]), 1e-12);
  EXPECT_NEAR(s::negative_binomial_probabilities({3.0}, 0.0)(0, 2), rnd::poisson_pdf(2, 3.0), 1e-12);
}

TEST(GlmPlots, MeanVarianceGroupsByFittedMean) {
  const auto m = s::mean_variance({1, 3, 10, 30}, {2, 2, 20, 20}, 2);
  EXPECT_DOUBLE_EQ(m.mean[0], 2);
  EXPECT_DOUBLE_EQ(m.variance[0], 1);
  EXPECT_DOUBLE_EQ(m.variance[1], 100);
  const auto plot = s::plot_mean_variance(m, {{"Poisson", [](double v) { return v; }}});
  const auto& pts = first_of(plot, Kind::Scatter);
  EXPECT_NEAR(pts.x[1], std::log10(20.0), 1e-12);
  EXPECT_NEAR(pts.y[1], 2.0, 1e-12);
}

TEST(GlmPlots, SeparationShowsGrowingCoefficients) {
  DataFrame d;
  d.add_column("x", std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8});
  d.add_column("y", std::vector<double>{0, 0, 0, 0, 1, 1, 1, 1});
  const s::GLM fit(d, "y ~ x", {.family = s::GLMFamily::Binomial});
  const auto plot = s::plot_coefficient_iterations(fit);
  const auto& slope = first_of(plot, Kind::Line, 1);
  ASSERT_GE(slope.y.size(), 5u);
  EXPECT_GT(slope.y.back(), slope.y[2] + 1.0);  // still increasing
  EXPECT_DOUBLE_EQ(slope.y.back(), fit.coefficients()[1]);
}

TEST(GlmPlots, OrdinalCurvesCrossOneHalfAtTheCutPoints) {
  std::mt19937_64 rng(2);
  const std::size_t n = 300;
  DenseMatrix<double> x(n, 1);
  std::vector<std::int64_t> y(n);
  std::uniform_real_distribution<double> unif(1e-9, 1 - 1e-9);
  const auto noise = [&](auto& g) { const double u = unif(g); return std::log(u / (1 - u)); };
  for (std::size_t i = 0; i < n; ++i) {
    x(i, 0) = -3 + 6.0 * i / (n - 1);
    const double latent = 1.2 * x(i, 0) + noise(rng);
    y[i] = latent < -1 ? 0 : latent < 1 ? 1 : 2;
  }
  const auto fit = s::ordinal_regression(x, y);
  const auto layout = s::plot_ordinal_probabilities(fit, x, 0, {"low", "mid", "high"}, "x");
  ASSERT_EQ(layout.panel_count(), 2u);
  const auto sw = s::sweep_design(x, 0, 121);
  const auto pr = fit.predict(sw.design);
  for (std::size_t i = 0; i < 121; ++i) EXPECT_NEAR(pr(i, 0) + pr(i, 1) + pr(i, 2), 1.0, 1e-12);
  // P(Y <= low) = 1/2 exactly where x * beta equals the first cut-point.
  DenseMatrix<double> at(1, 1);
  at(0, 0) = fit.cutpoints[0] / fit.coefficients[0];
  EXPECT_NEAR(fit.predict(at)(0, 0), 0.5, 1e-9);
  const auto t = s::threshold_slopes(x, y, fit, {"x"}, {"low", "mid", "high"});
  ASSERT_EQ(t.splits.size(), 2u);
  for (std::size_t k = 0; k < 2; ++k) EXPECT_NEAR(t.estimate[k][0], 1.2, 0.5);  // data satisfy proportional odds
  EXPECT_EQ(s::plot_threshold_slopes(t).panel_count(), 1u);
}

TEST(GlmPlots, TwoLevelThresholdSlopeEqualsThePooledSlope) {
  DenseMatrix<double> x(10, 1);
  const std::vector<std::int64_t> y{0, 0, 1, 0, 0, 1, 1, 0, 1, 1};
  for (std::size_t i = 0; i < 10; ++i) x(i, 0) = static_cast<double>(i);
  const auto fit = s::ordinal_regression(x, y);
  const auto t = s::threshold_slopes(x, y, fit, {"x"}, {"no", "yes"});
  EXPECT_NEAR(t.estimate[0][0], t.pooled[0], 1e-6);
  EXPECT_NEAR(t.lower[0][0], t.pooled_lower[0], 1e-5);
}

TEST(GlmPlots, StackedClassProbabilitiesFillTheUnitInterval) {
  DenseMatrix<double> p(2, 3);
  p(0, 0) = .2, p(0, 1) = .3, p(0, 2) = .5, p(1, 0) = .6, p(1, 1) = .3, p(1, 2) = .1;
  const auto plot = s::plot_class_probabilities({0, 1}, p, {"a", "b", "c"}, true);
  const auto& last = first_of(plot, Kind::Polygon, 2);
  EXPECT_NEAR(*std::ranges::max_element(last.y), 1.0, 1e-12);
}

TEST(GlmPlots, BetaWeightedResidualsFollowTheirDefinition) {
  s::BetaRegressionResult f{};
  f.fitted = {{.3, .6}, {10, 20}};
  const auto r = s::beta_weighted_residuals(f, {.4, .5});
  const double a = 3, b = 7;
  const double want = (std::log(.4 / .6) - (rnd::digamma(a) - rnd::digamma(b))) /
                      std::sqrt(rnd::trigamma(a) + rnd::trigamma(b));
  EXPECT_NEAR(r[0], want, 1e-12);
  EXPECT_THROW((void)s::beta_weighted_residuals(f, {0.0, .5}), std::invalid_argument);
}

TEST(GlmPlots, TernaryCoordinatesAndDirichletPath) {
  const auto c = s::ternary_xy(0, 0, 2);
  EXPECT_NEAR(c[0], 0.5, 1e-12);
  EXPECT_NEAR(c[1], std::sqrt(3.0) / 2, 1e-12);
  const auto m = s::ternary_xy(1, 1, 1);
  EXPECT_NEAR(m[0], 0.5, 1e-12);
  EXPECT_NEAR(m[1], std::sqrt(3.0) / 6, 1e-12);
  std::mt19937_64 rng(1);
  std::gamma_distribution<double> g1(4), g2(3), g3(2);
  const std::size_t n = 40;
  DenseMatrix<double> x(n, 2), z(n, 1), y(n, 3);
  for (std::size_t i = 0; i < n; ++i) {
    x(i, 0) = 1, x(i, 1) = static_cast<double>(i) / n, z(i, 0) = 1;
    const double a = g1(rng) * (1 + 2 * x(i, 1)), b = g2(rng), cc = g3(rng);
    y(i, 0) = a / (a + b + cc), y(i, 1) = b / (a + b + cc), y(i, 2) = cc / (a + b + cc);
  }
  const auto fit = s::dirichlet_regression(x, z, y);
  const auto plot = s::plot_dirichlet_paths(fit, x, z, y, 1, {"A", "B", "C"}, "x");
  const auto sw = s::sweep_design(x, 1, 101);
  DenseMatrix<double> zz(101, 1, 1.0);
  const auto pr = fit.predict(sw.design, zz);
  const auto want = s::ternary_xy(pr.mean(0, 0), pr.mean(0, 1), pr.mean(0, 2));
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Line && sr.x.size() == 101) found = std::abs(sr.x[0] - want[0]) < 1e-12 && std::abs(sr.y[0] - want[1]) < 1e-12;
  EXPECT_TRUE(found);
}

TEST(GlmPlots, ProfileIntervalsMatchTheCutOff) {
  // Poisson rate with 4 events: profile in the log rate is not quadratic.
  const double k = 4;
  const auto ll = [&](double t) { return k * t - std::exp(t); };
  const auto p = s::likelihood_profile("log rate", std::log(k), 1 / std::sqrt(k), ll);
  const double cut = rnd::chi_squared_quantile(0.95, 1);
  EXPECT_NEAR(2 * (ll(std::log(k)) - ll(p.lower)), cut, 1e-5);
  EXPECT_NEAR(2 * (ll(std::log(k)) - ll(p.upper)), cut, 1e-5);
  EXPECT_GT(std::log(k) - p.lower, p.upper - std::log(k));  // longer lower tail
  EXPECT_NEAR(p.wald_upper - std::log(k), 1.959964 / 2, 1e-5);
  EXPECT_EQ(s::plot_likelihood_profile(p).x_label_text(), "log rate");

  s::TweedieRegressionResult t{};
  t.power = 1.5;
  for (double q = 1.1; q < 1.91; q += 0.1) t.profile.push_back({q, 1, -50 * (q - 1.5) * (q - 1.5)});
  const auto plot = s::plot_tweedie_profile(t);
  const double half = std::sqrt(cut / 100);  // where 50 (p - 1.5)^2 = cut / 2
  EXPECT_NE(plot.subtitle_text().find(std::format("{:.3f}", 1.5 - half).substr(0, 4)), std::string::npos);
}

TEST(GlmPlots, GeeStandardErrorsAreDrawn) {
  s::GEEFit f{};
  f.coefficients = {1, 2};
  f.correlation_parameter = 0.4;
  f.model_covariance = DenseMatrix<double>(2, 2, 0.0);
  f.sandwich_covariance = DenseMatrix<double>(2, 2, 0.0);
  f.model_covariance(0, 0) = 4, f.model_covariance(1, 1) = 1;
  f.sandwich_covariance(0, 0) = 9, f.sandwich_covariance(1, 1) = 1;
  const auto layout = s::plot_gee_correlation(f, s::GEECorrelation::AR1, 4, {"a", "b"});
  ASSERT_EQ(layout.panel_count(), 2u);
  const auto& se = layout.panel(1);
  bool found = false;
  for (const auto& sr : se.series())
    if (sr.kind == Kind::Scatter) found = sr.x == std::vector<double>{2, 1} && sr.y == std::vector<double>{3, 1};
  EXPECT_TRUE(found);
  // AR(1) cell (0, 3) holds 0.4^3; heatmap text shows it.
  bool cell = false;
  for (const auto& sr : layout.panel(0).series())
    if (sr.kind == Kind::Text && sr.label == "0.06") cell = true;
  EXPECT_TRUE(cell);
  EXPECT_THROW((void)s::plot_gee_correlation(f, s::GEECorrelation::AR1, 4, {"a"}), std::invalid_argument);
}
