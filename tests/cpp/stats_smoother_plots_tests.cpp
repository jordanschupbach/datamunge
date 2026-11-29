/// @file stats_smoother_plots_tests.cpp
/// @brief Checks GAM, spline, LOWESS, kernel-density and Gaussian-process figures against the
///        fitted models and direct computations.

#include <datamunge/stats/smoother_plots.hpp>

#include <datamunge/fda/pspline.hpp>
#include <datamunge/plot/heatmap.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::dstruct::DataFrame;

namespace {

const datamunge::graphics::DataSeries& nth(const datamunge::graphics::Plot& p, Kind k, std::size_t skip = 0) {
  for (const auto& sr : p.series())
    if (sr.kind == k && skip-- == 0) return sr;
  throw std::runtime_error("series not found");
}

struct Curve {
  std::vector<double> x, y;
};

Curve noisy_sine(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> e(0, 0.2);
  Curve c;
  for (std::size_t i = 0; i < n; ++i) {
    c.x.push_back(static_cast<double>(i) / static_cast<double>(n - 1));
    c.y.push_back(std::sin(6 * c.x.back()) + e(rng));
  }
  return c;
}

} // namespace

TEST(SmootherPlots, LinearGamTermMatchesLeastSquares) {
  // A GAM with only a linear term is ordinary least squares: edf 1 for the slope and
  // se(s(x)) = se(slope) * |x - mean(x)|.
  const auto c = noisy_sine(40, 1);
  const auto fit = s::fit_gam(c.y, {c.x}, {.smooths = {{.basis_size = 0}}});
  EXPECT_NEAR(fit.term_edf(0), 1.0, 1e-9);
  EXPECT_NEAR(fit.effective_degrees_of_freedom(), 2.0, 1e-9);
  const double n = 40, xbar = std::accumulate(c.x.begin(), c.x.end(), 0.0) / n;
  double sxx = 0, sxy = 0, ybar = std::accumulate(c.y.begin(), c.y.end(), 0.0) / n;
  for (std::size_t i = 0; i < 40; ++i) sxx += (c.x[i] - xbar) * (c.x[i] - xbar), sxy += (c.x[i] - xbar) * (c.y[i] - ybar);
  const double b = sxy / sxx;
  double rss = 0;
  for (std::size_t i = 0; i < 40; ++i) rss += std::pow(c.y[i] - ybar - b * (c.x[i] - xbar), 2);
  const double se_b = std::sqrt(rss / (n - 2) / sxx);
  EXPECT_NEAR(fit.dispersion(), rss / (n - 2), 1e-9);
  const auto se = fit.smooth_se(0, {0.0, 1.0});
  EXPECT_NEAR(se[0], se_b * xbar, 1e-9);
  EXPECT_NEAR(se[1], se_b * (1 - xbar), 1e-9);
}

TEST(SmootherPlots, GamTermPanelDrawsSmoothBandAndPartialResiduals) {
  const auto c = noisy_sine(60, 2);
  const auto fit = s::fit_gam(c.y, {c.x}, {.smooths = {{.basis_size = 10, .lambda = 1}}});
  EXPECT_GT(fit.term_edf(0), 2.0);
  EXPECT_LT(fit.term_edf(0), 10.0);
  const auto layout = s::plot_gam_terms(fit, {"x"}, 0.95, 50);
  ASSERT_EQ(layout.panel_count(), 1u);
  const auto& panel = layout.panel(0);
  const auto& pts = nth(panel, Kind::Scatter);
  const auto at = fit.smooth(0, c.x);
  for (std::size_t i = 0; i < c.x.size(); ++i) EXPECT_NEAR(pts.y[i], at[i] + c.y[i] - fit.fitted_values()[i], 1e-10);
  const auto& line = nth(panel, Kind::Line);
  const auto f = fit.smooth(0, line.x);
  for (std::size_t i = 0; i < f.size(); ++i) EXPECT_NEAR(line.y[i], f[i], 1e-12);
  EXPECT_EQ(panel.subtitle_text(), std::format("edf {:.2f}", fit.term_edf(0)));
}

TEST(SmootherPlots, GamCheckUsesDevianceResiduals) {
  const auto c = noisy_sine(30, 3);
  const auto fit = s::fit_gam(c.y, {c.x});
  const auto layout = s::plot_gam_check(fit);
  ASSERT_EQ(layout.panel_count(), 4u);
  auto r = fit.deviance_residuals();
  for (std::size_t i = 0; i < r.size(); ++i) EXPECT_NEAR(r[i], c.y[i] - fit.fitted_values()[i], 1e-12);  // Gaussian
  std::ranges::sort(r);
  EXPECT_EQ(nth(layout.panel(0), Kind::Scatter).y, r);
  EXPECT_EQ(nth(layout.panel(3), Kind::Scatter).y, c.y);
}

TEST(SmootherPlots, WeightedBasisSumsToTheCurve) {
  const auto basis = datamunge::fda::BSplineBasis::open_uniform(3, 7);
  const std::vector<double> coef(7, 1.0);
  const auto layout = s::plot_spline_basis(basis, coef, 41);
  ASSERT_EQ(layout.panel_count(), 2u);
  // With unit coefficients the sum is the partition of unity.
  const auto& sum = *std::ranges::find_if(layout.panel(1).series(), [](const auto& sr) { return !sr.label.empty(); });
  for (double v : sum.y) EXPECT_NEAR(v, 1.0, 1e-12);
}

TEST(SmootherPlots, SmoothingCriteriaMatchPsplineFits) {
  const auto c = noisy_sine(80, 4);
  const auto basis = datamunge::fda::BSplineBasis::open_uniform(3, 20);
  std::vector<double> lambdas;
  for (int k = -4; k <= 4; ++k) lambdas.push_back(std::pow(10.0, k));
  const auto crit = s::pspline_smoothing_criteria(c.x, c.y, basis, lambdas);
  for (std::size_t i = 0; i < lambdas.size(); ++i) {
    const auto fit = datamunge::fda::fit_pspline(c.x, c.y, basis, {.lambda = lambdas[i]});
    EXPECT_NEAR(crit.edf[i], fit.effective_degrees_of_freedom, 1e-10);
    EXPECT_NEAR(crit.gcv[i], fit.gcv(), 1e-10 * crit.gcv[i]);
    if (i) EXPECT_LT(crit.edf[i], crit.edf[i - 1]);
  }
  // A smooth sine with moderate noise: neither extreme is chosen.
  EXPECT_GT(crit.best_reml, 0u);
  EXPECT_LT(crit.best_reml, lambdas.size() - 1);
  EXPECT_GT(crit.best_gcv, 0u);
  const auto layout = s::plot_smoothing_criteria(crit);
  EXPECT_EQ(nth(layout.panel(0), Kind::Scatter).y.front(), crit.gcv[crit.best_gcv]);
}

TEST(SmootherPlots, LowessBandBracketsTheFit) {
  const auto c = noisy_sine(50, 5);
  const auto band = s::lowess_band(c.x, c.y, 0.4, 3, 200, 0.9, 7);
  std::size_t inside = 0;
  for (std::size_t i = 0; i < band.fit.y.size(); ++i) inside += band.lower[i] <= band.fit.y[i] && band.fit.y[i] <= band.upper[i];
  EXPECT_EQ(inside, 50u);
  const auto plot = s::plot_lowess(c.x, c.y, band);
  EXPECT_EQ(plot.subtitle_text(), "span 0.4 (20 of 50 points per local fit); 90% bootstrap band");
  EXPECT_EQ(nth(plot, Kind::Line).y, band.fit.y);
}

TEST(SmootherPlots, KdeCurveAndLscvScore) {
  const std::vector<double> sample{-2.1, -1.9, -2.0, -1.7, -2.3, 2.0, 1.8, 2.2, 2.1, 1.9};
  const auto best = s::kde_lscv_bandwidth(sample);
  EXPECT_NEAR(s::kde_lscv_objective(sample, best.bandwidth), best.objective, 1e-12);
  const s::GaussianKernelDensity kde(sample, best.bandwidth, s::KdeBoundary{-3});
  const auto plot = s::plot_kde(kde, 50);
  const auto& line = nth(plot, Kind::Line);
  EXPECT_DOUBLE_EQ(line.x.front(), -3.0);
  for (std::size_t i = 0; i < line.x.size(); i += 37) EXPECT_DOUBLE_EQ(line.y[i], kde.density(line.x[i]));
  const auto layout = s::plot_bandwidths(sample, {0.1, best.bandwidth, 1.5}, {"small", "LSCV", "large"});
  EXPECT_EQ(layout.panel(1).subtitle_text(), std::format("minimum at h = {}", datamunge::graphics::format_value(best.bandwidth, 3)));
}

TEST(SmootherPlots, GaussianProcessFiguresUseTheFit) {
  DataFrame d;
  std::vector<double> x, y;
  for (int i = 0; i < 25; ++i) x.push_back(i * 0.4), y.push_back(std::sin(i * 0.4) + 0.1 * std::cos(7.0 * i));
  d.add_column("x", x);
  d.add_column("y", y);
  const s::GaussianProcessRegression gp(d, "y ~ x", {.n_length_scale_grid = 8, .n_noise_grid = 6});
  const double signal = gp.signal_variance() * gp.response_scale() * gp.response_scale();
  const auto prior = gp.prior_covariance(d);
  EXPECT_NEAR(prior(3, 3), signal, 1e-10 * signal);
  // Prior covariance at distance one length scale (original units) is exp(-1/2) of the variance.
  const double ell = gp.length_scale() * gp.feature_scales()[0];
  DataFrame two;
  two.add_column("x", std::vector<double>{1.0, 1.0 + ell});
  EXPECT_NEAR(gp.prior_covariance(two)(0, 1), signal * std::exp(-0.5), 1e-10 * signal);
  const auto samples = s::plot_gp_samples(gp, d, "x", "y", 3, 1, 40);
  ASSERT_EQ(samples.panel_count(), 2u);
  const auto& mean = *std::ranges::find_if(samples.panel(1).series(), [](const auto& sr) { return sr.kind == Kind::Line && sr.stroke_width > 2; });
  DataFrame g;
  g.add_column("x", mean.x);
  const auto detail = gp.predict_detail(g);
  for (std::size_t i = 0; i < mean.y.size(); ++i) EXPECT_NEAR(mean.y[i], detail.fit[i], 1e-10);
  const auto kernel = s::plot_gp_kernel(gp, d, "x");
  EXPECT_NEAR(nth(kernel.panel(0), Kind::Line).y.front(), signal, 1e-10 * signal);
  const auto surface = s::plot_gp_likelihood(gp);
  const auto& chosen = nth(surface, Kind::Scatter, std::ranges::count_if(surface.series(), [](const auto& sr) { return sr.kind == Kind::Scatter; }) - 1);
  EXPECT_NEAR(chosen.x[0], std::log10(gp.length_scale()), 1e-12);
  EXPECT_THROW((void)s::plot_gp_likelihood(s::GaussianProcessRegression(d, "y ~ x", {.length_scale = 1})), std::invalid_argument);
}
