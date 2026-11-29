/// @file stats_time_series_plots_tests.cpp
/// @brief Checks time-series figures against the models and statistics they draw.

#include <datamunge/stats/time_series_plots.hpp>

#include <datamunge/stats/time_series.hpp>
#include <datamunge/stats/unit_root.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <numbers>
#include <random>

namespace s = datamunge::stats;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {

template <class P>
const g::DataSeries& find(const P& p, Kind kind, const std::string& label) {
  for (const auto& d : p.series())
    if (d.kind == kind && d.label == label) return d;
  throw std::runtime_error("series not found: " + label);
}

std::vector<double> ar1(std::size_t n, double phi, unsigned seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  std::vector<double> x{z(rng)};
  for (std::size_t t = 1; t < n; ++t) x.push_back(phi * x.back() + z(rng));
  return x;
}

} // namespace

TEST(TimeSeriesPlots, ForecastFansMatchStandardErrors) {
  const std::vector<double> mean{5, 6, 7}, se{0.5, 0.8, 1.0};
  const auto p = s::plot_forecast({1, 2, 3, 4}, mean, se, {0.8, 0.95});
  EXPECT_EQ(find(p, Kind::Line, "forecast").y, (std::vector<double>{4, 5, 6, 7}));
  const double top95 = 7 + 1.959963984540054 * 1.0, top80 = 7 + 1.2815515655446004 * 1.0;
  int matched = 0;
  for (const auto& sr : p.series())
    if (sr.kind == Kind::Polygon) {
      const double hi = *std::ranges::max_element(sr.y);
      matched += std::abs(hi - top95) < 1e-6 || std::abs(hi - top80) < 1e-6;
    }
  EXPECT_EQ(matched, 2);
  const auto y = ar1(120, 0.6, 1);
  const s::ARIMA fit(y, {.p = 1});
  const auto [m, e] = fit.forecast_with_intervals(6);
  EXPECT_EQ(find(s::plot_forecast(fit, y, 6), Kind::Line, "forecast").y.back(), m.back());
}

TEST(TimeSeriesPlots, ExponentialSmoothingStatesAndStandardErrors) {
  const std::vector<double> y{3, 5, 4, 6, 7, 6, 8, 9, 8, 10, 11, 10};
  const s::ExponentialSmoothing simple(y, {.alpha = 0.4});
  const auto& c = simple.components();
  // The level after t follows l_t = l_{t-1} + alpha * residual_t.
  for (std::size_t t = 1; t < y.size(); ++t)
    if (std::isfinite(c.level[t - 1])) EXPECT_NEAR(c.level[t], c.level[t - 1] + 0.4 * simple.residuals()[t], 1e-12);
  const auto se = simple.forecast_standard_errors(4);
  for (std::size_t h = 1; h <= 4; ++h)
    EXPECT_NEAR(se[h - 1] * se[h - 1], simple.sigma2() * (1 + (h - 1) * 0.16), 1e-12);
  const s::ExponentialSmoothing holt(y, {.trend = s::TrendType::Additive, .alpha = 0.5, .beta = 0.2});
  const auto hs = holt.forecast_standard_errors(3);
  const double c1 = 0.5 + 0.5 * 0.2 * 1, c2 = 0.5 + 0.5 * 0.2 * 2;
  EXPECT_NEAR(hs[2] * hs[2], holt.sigma2() * (1 + c1 * c1 + c2 * c2), 1e-12);
  EXPECT_EQ(s::plot_ets_components(holt, y).panel_count(), 3u);
  const s::ExponentialSmoothing mult(y, {.seasonal = s::SeasonalType::Multiplicative, .seasonal_period = 4});
  EXPECT_THROW((void)mult.forecast_standard_errors(2), std::invalid_argument);
}

TEST(TimeSeriesPlots, CorrelogramsAndResidualChecks) {
  const auto x = ar1(200, 0.7, 2);
  const auto layout = s::plot_time_series(x, 12);
  const auto r = s::acf(x, 12);
  for (const auto& sr : layout.panel(1).series())
    if (sr.kind == Kind::Segment)
      for (std::size_t k = 0; k < 12; ++k) EXPECT_DOUBLE_EQ(sr.y[2 * k + 1], r[k + 1]);
  const auto diag = s::plot_residual_diagnostics(x, 1, 10);
  for (const auto& sr : diag.panel(3).series())
    if (sr.kind == Kind::Scatter) {
      ASSERT_EQ(sr.y.size(), 9u);
      EXPECT_DOUBLE_EQ(sr.y[0], s::ljung_box_test(x, 2, 1).p_value);
    }
}

TEST(TimeSeriesPlots, InverseRootsOfKnownPolynomials) {
  const auto layout = s::plot_unit_roots({0.5}, {0.4});
  const auto& ar = find(layout.panel(0), Kind::Scatter, "inside");
  EXPECT_NEAR(ar.x[0], 0.5, 1e-9);
  EXPECT_NEAR(ar.y[0], 0.0, 1e-9);
  const auto& ma = find(layout.panel(1), Kind::Scatter, "inside");
  EXPECT_NEAR(ma.x[0], -0.4, 1e-9);
  // AR(2) with complex roots: modulus sqrt(-phi2).
  const auto complex_layout = s::plot_unit_roots({1.0, -0.64}, {});
  const auto& c = find(complex_layout.panel(0), Kind::Scatter, "inside");
  ASSERT_EQ(c.x.size(), 2u);
  EXPECT_NEAR(std::hypot(c.x[0], c.y[0]), 0.8, 1e-9);
  const auto explosive = s::plot_unit_roots({1.2}, {});
  EXPECT_NO_THROW((void)find(explosive.panel(0), Kind::Scatter, "on or outside"));
}

TEST(TimeSeriesPlots, DecompositionSeasonalAndLags) {
  std::vector<double> y;
  std::mt19937_64 rng(3);
  std::normal_distribution<double> z;
  for (int t = 0; t < 48; ++t) y.push_back(0.2 * t + 3 * std::sin(2 * std::numbers::pi * t / 12) + 0.3 * z(rng));
  const auto stl = s::stl_decomposition(y, {.period = 12, .seasonal_window = 13});
  const auto d = s::plot_decomposition(y, stl);
  ASSERT_EQ(d.panel_count(), 4u);
  // Every scale bar has the same height in data units.
  double first = -1;
  for (std::size_t k = 0; k < 4; ++k)
    for (const auto& sr : d.panel(k).series())
      if (sr.kind == Kind::Polygon) {
        const auto [lo, hi] = std::ranges::minmax(sr.y);
        if (first < 0) first = hi - lo;
        EXPECT_NEAR(hi - lo, first, 1e-12);
      }
  const auto seasonal = s::plot_seasonal(y, 12);
  double jan = 0;
  for (int c = 0; c < 4; ++c) jan += y[12 * c] / 4;
  bool found = false;
  for (const auto& sr : seasonal.panel(1).series())
    if (sr.kind == Kind::Segment && std::abs(sr.y[0] - jan) < 1e-12) found = true;
  EXPECT_TRUE(found);
  const auto lags = s::plot_lags(y, 4);
  EXPECT_EQ(lags.panel(1).subtitle_text(), std::format("r = {:.2f}", s::acf(y, 4)[2]));
  const auto bsm = s::fit_structural(y, {.model = s::StructuralModel::basic_seasonal, .period = 12});
  EXPECT_EQ(s::plot_decomposition(y, bsm).panel_count(), 5u);
}

TEST(TimeSeriesPlots, VolatilityBandsForecastAndNewsImpact) {
  std::mt19937_64 rng(4);
  std::normal_distribution<double> z;
  std::vector<double> y;
  double s2 = 1, e = 0;
  for (int t = 0; t < 800; ++t) {
    s2 = 0.1 + 0.1 * e * e + 0.8 * s2;
    e = std::sqrt(s2) * z(rng);
    y.push_back(e);
  }
  const auto fit = s::fit_garch(y);
  const auto layout = s::plot_volatility(fit, y, 10);
  ASSERT_EQ(layout.panel_count(), 6u);
  const auto vol = layout.panel(1);
  const auto& sd = find(vol, Kind::Line, "fitted");
  for (std::size_t i = 0; i < y.size(); i += 97) EXPECT_NEAR(sd.y[i], std::sqrt(fit.conditional_variance[i]), 1e-12);
  const auto f = s::forecast_garch_variance(fit, 10);
  const auto& fc = find(vol, Kind::Line, "forecast");
  ASSERT_EQ(fc.y.size(), 11u);
  EXPECT_NEAR(fc.y.back(), std::sqrt(f.back()), 1e-12);
  // News impact: minimum at zero shock equals omega + beta * unconditional variance.
  const auto news = layout.panel(2);
  const g::DataSeries* curve = nullptr;
  for (const auto& d : news.series())
    if (d.kind == Kind::Line && d.x.size() > 100) curve = &d;
  ASSERT_NE(curve, nullptr);
  const double lowest = *std::ranges::min_element(curve->y);
  EXPECT_NEAR(lowest, fit.omega + fit.beta[0] * fit.unconditional_variance, 1e-9);
  EXPECT_NEAR(curve->y.front(), lowest + fit.alpha[0] * curve->x.front() * curve->x.front(), 1e-9);
  // The squared-residual correlogram reports Engle's test on the standardized residuals.
  const auto lm = s::arch_lm_test(fit.standardized_residuals, 5);
  EXPECT_NE(layout.panel(4).subtitle_text().find(std::format("p = {:.3f}", lm.lm_p_value)), std::string::npos);
  EXPECT_THROW((void)s::plot_volatility(fit, {1, 2, 3}), std::invalid_argument);
}

TEST(TimeSeriesPlots, ImpulseResponsesAndVarianceShares) {
  datamunge::linalg::DenseMatrix<double> y(300, 2);
  std::mt19937_64 rng(6);
  std::normal_distribution<double> z;
  for (std::size_t t = 1; t < 300; ++t) {
    const double e = z(rng);
    y(t, 0) = 0.5 * y(t - 1, 0) + e;
    y(t, 1) = 0.4 * y(t - 1, 0) + 0.2 * y(t - 1, 1) + 0.5 * e + z(rng);
  }
  const auto m = s::fit_var(y, {.lags = 1});
  const auto irf = s::var_impulse_response(m, 6, {.draws = 200});
  const auto grid = s::plot_impulse_responses(irf, {"a", "b"});
  ASSERT_EQ(grid.panel_count(), 4u);
  // Panel (row 1, column 0) is the response of b to shock a.
  const auto& p = grid.panel(2);
  EXPECT_EQ(p.title_text(), "a → b");
  const g::DataSeries* line = nullptr;
  for (const auto& d : p.series())
    if (d.kind == Kind::Line && d.x.size() == 7) line = &d;
  ASSERT_NE(line, nullptr);
  for (std::size_t h = 0; h < 7; ++h) EXPECT_DOUBLE_EQ(line->y[h], irf.responses[h](1, 0));
  const auto shares = s::var_variance_decomposition(m, 5);
  const auto bars = s::plot_variance_decomposition(shares, {"a", "b"});
  ASSERT_EQ(bars.panel_count(), 2u);
  EXPECT_NE(bars.panel(1).subtitle_text().find(std::format("{:.0f}% own", 100 * shares[4](1, 1))), std::string::npos);
  EXPECT_THROW((void)s::plot_impulse_responses(irf, {"a"}), std::invalid_argument);
  EXPECT_THROW((void)s::plot_variance_decomposition({}, {}), std::invalid_argument);
}

TEST(TimeSeriesPlots, CrossCorrelationRawAndPrewhitened) {
  // y(t) = x(t - 3) + noise: the prewhitened CCF peaks at lag -3.
  const auto x = ar1(500, 0.7, 9);
  std::mt19937_64 rng(10);
  std::normal_distribution<double> z;
  std::vector<double> y(500);
  for (std::size_t t = 0; t < 500; ++t) y[t] = (t >= 3 ? x[t - 3] : 0.0) + 0.5 * z(rng);
  const auto r = s::ccf(x, y, 8);
  ASSERT_EQ(r.size(), 17u);
  EXPECT_EQ(std::ranges::max_element(r) - r.begin(), 8 - 3);
  const auto layout = s::plot_cross_correlation(x, y, 8, {"x", "y"}, 1);
  ASSERT_EQ(layout.panel_count(), 2u);
  const auto& raw = layout.panel(0);
  const g::DataSeries* stems = nullptr;
  for (const auto& d : raw.series())
    if (d.kind == Kind::Segment) stems = &d;
  ASSERT_NE(stems, nullptr);
  for (std::size_t k = 0; k < r.size(); ++k) EXPECT_DOUBLE_EQ(stems->y[2 * k + 1], r[k]);
  EXPECT_NE(layout.panel(1).subtitle_text().find("at lag -3"), std::string::npos);
  // Yule-Walker on an AR(1) recovers the coefficient.
  EXPECT_NEAR(s::yule_walker(x, 1)[0], 0.7, 0.06);
  EXPECT_THROW((void)s::ccf(x, {1, 2}, 1), std::invalid_argument);
  EXPECT_THROW((void)s::yule_walker(x, 0), std::invalid_argument);
}

TEST(TimeSeriesPlots, SpectrumCoherenceAndLombScargle) {
  const auto x = ar1(1024, 0.8, 11);
  const auto w = s::welch_spectrum(x, {.segment_length = 128});
  const auto p = s::plot_spectrum({w}, {"Welch"}, true, 0);
  const auto& line = find(p, Kind::Line, "Welch");
  ASSERT_EQ(line.x.size(), w.frequencies.size() - 1);  // zero frequency omitted
  EXPECT_DOUBLE_EQ(line.y[4], 10 * std::log10(w.density[5]));
  EXPECT_THROW((void)s::plot_spectrum({w}, {"a", "b"}), std::invalid_argument);
  EXPECT_THROW((void)s::plot_spectrum({w}, {"a"}, true, 1), std::invalid_argument);

  // y(t) = x(t - 2) + noise: high coherence, phase -2 pi f 2.
  std::mt19937_64 rng(12);
  std::normal_distribution<double> z;
  std::vector<double> y(x.size(), 0.0);
  for (std::size_t t = 2; t < x.size(); ++t) y[t] = x[t - 2] + 0.2 * z(rng);
  const auto c = s::welch_coherence(x, y, {.segment_length = 128});
  EXPECT_EQ(c.segments, 15u);
  EXPECT_NEAR(c.threshold, 1 - std::pow(0.05, 1.0 / 14), 1e-12);
  EXPECT_GT(c.coherence[6], 0.9);
  EXPECT_NEAR(c.phase[6], -2 * std::numbers::pi * c.frequencies[6] * 2, 0.08);
  const auto layout = s::plot_coherence(c);
  ASSERT_EQ(layout.panel_count(), 2u);
  const g::DataSeries* phase = nullptr;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Scatter) phase = &d;
  ASSERT_NE(phase, nullptr);
  for (double f : phase->x) {
    const auto k = static_cast<std::size_t>(std::lround(f * 128));
    EXPECT_GT(c.coherence[k], c.threshold);
  }
  EXPECT_THROW((void)s::welch_coherence(x, {1, 2}), std::invalid_argument);
  EXPECT_THROW((void)s::welch_coherence(x, y, {.segment_length = 1024}), std::invalid_argument);

  std::vector<double> t, v;
  for (int i = 0; i < 80; ++i) t.push_back(i * 1.37 + 0.1 * std::sin(i)), v.push_back(std::sin(2 * std::numbers::pi * t.back() / 5.0) + 0.2 * z(rng));
  const auto ls = s::plot_lomb_scargle(t, v, {}, {}, {0.01});
  const auto r = s::lomb_scargle(t, v);
  const auto& level = find(ls.panel(0), Kind::Line, "1% false alarm");
  EXPECT_NEAR(level.y[0], s::lomb_scargle_false_alarm_level(0.01, t, v, {}), 1e-12);
  const auto& model = find(ls.panel(1), Kind::Line, "fitted sinusoid");
  EXPECT_NEAR(*std::ranges::max_element(model.y) - *std::ranges::min_element(model.y), 2 * r.amplitude, 1e-3);
  EXPECT_THROW((void)s::plot_lomb_scargle(t, v, {}, {}, {1.0}), std::invalid_argument);
}

TEST(TimeSeriesPlots, ChangepointSegmentsAndPenaltyPath) {
  std::mt19937_64 rng(13);
  std::normal_distribution<double> z;
  std::vector<double> x;
  for (int i = 0; i < 300; ++i) x.push_back((i >= 100 ? 3.0 : 0.0) - (i >= 220 ? 2.0 : 0.0) + z(rng));
  const auto fit = s::pelt_changepoints(x);
  ASSERT_EQ(fit.changepoints.size(), 2u);
  const auto path = s::changepoint_penalty_path(x, {}, 1, 5000);
  // Path: decreasing changes, contiguous intervals, and PELT at an interior penalty agrees.
  for (std::size_t i = 0; i + 1 < path.size(); ++i) {
    EXPECT_GT(path[i].changes, path[i + 1].changes);
    EXPECT_DOUBLE_EQ(path[i].penalty_high, path[i + 1].penalty_low);
    const double mid = 0.5 * (path[i].penalty_low + path[i].penalty_high);
    const auto r = s::pelt_changepoints(x, {.penalty = s::ChangePenalty::manual, .penalty_value = mid});
    EXPECT_EQ(r.changepoints, path[i].changepoints);
  }
  EXPECT_EQ(path.back().changes, 0u);
  const auto layout = s::plot_changepoints(x, fit, path, true);
  ASSERT_EQ(layout.panel_count(), 3u);
  const auto& means = find(layout.panel(0), Kind::Line, "segment mean");
  ASSERT_EQ(means.y.size(), 6u);
  for (std::size_t j = 0; j < 3; ++j) EXPECT_DOUBLE_EQ(means.y[2 * j], fit.means[j]);
  EXPECT_DOUBLE_EQ(means.x[1], static_cast<double>(fit.changepoints[0]) - 0.5);
  EXPECT_THROW((void)s::plot_changepoints({1, 2}, fit), std::invalid_argument);
  EXPECT_THROW((void)s::changepoint_penalty_path(x, {}, 5, 1), std::invalid_argument);
}

TEST(TimeSeriesPlots, RegimeProbabilitiesFromHmmAndMatrix) {
  const datamunge::algorithms::GaussianHmm m{{0.5, 0.5}, {{0.9, 0.1}, {0.2, 0.8}}, {0.0, 4.0}, {1.0, 1.0}};
  const std::vector<double> x{0.1, -0.3, 4.2, 3.9, 0.2, 4.4};
  const auto post = datamunge::algorithms::gaussian_hmm_posteriors(m, x);
  const auto layout = s::plot_regimes(m, x, {"low", "high"});
  ASSERT_EQ(layout.panel_count(), 2u);
  // The stacked bars: one rectangle per period and state, state "low" first; heights are posteriors.
  std::vector<const g::DataSeries*> bars;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Polygon) bars.push_back(&d);
  ASSERT_EQ(bars.size(), 2 * x.size());
  EXPECT_EQ(bars[0]->label, "low");
  EXPECT_EQ(bars[x.size()]->label, "high");
  for (std::size_t t = 0; t < x.size(); ++t) {
    EXPECT_NEAR(bars[t]->y[2] - bars[t]->y[0], post[t][0], 1e-12);
    EXPECT_NEAR(bars[x.size() + t]->y[2] - bars[x.size() + t]->y[0], post[t][1], 1e-12);
  }
  // Most-probable counts in the subtitle, and agreement with a true path.
  EXPECT_EQ(layout.panel(0).subtitle_text(), "periods: low 3, high 3");
  const auto truth = s::plot_regimes(x, post, {"low", "high"}, "p", {0, 0, 1, 1, 0, 1});
  EXPECT_NE(truth.panel(1).subtitle_text().find("correct in 100.0%"), std::string::npos);
  EXPECT_THROW((void)s::plot_regimes(x, post, {"one"}), std::invalid_argument);
  EXPECT_THROW((void)s::plot_regimes({1, 2}, {{0.5, 0.6}, {0.5, 0.5}}, {"a", "b"}), std::invalid_argument);
  EXPECT_THROW((void)s::plot_regimes(x, post, {"low", "high"}, "p", {0, 0, 2, 1, 0, 1}), std::invalid_argument);
}

TEST(TimeSeriesPlots, CointegrationErrorAndAdjustment) {
  std::mt19937_64 rng(14);
  std::normal_distribution<double> z;
  datamunge::linalg::DenseMatrix<double> y(300, 2);
  double w = 0, gap = 0;
  for (std::size_t t = 0; t < 300; ++t) {
    w += z(rng);
    gap = 0.5 * gap + z(rng);
    y(t, 0) = w;
    y(t, 1) = w + gap;
  }
  const auto m = s::fit_vecm(y, {.rank = 1, .constant = s::VecmTerm::inside});
  const auto layout = s::plot_cointegration(y, m, {"a", "b"});
  ASSERT_EQ(layout.panel_count(), 3u);
  // The equilibrium error includes the restricted constant.
  const g::DataSeries* err = nullptr;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Line && d.x.size() == 300) err = &d;
  ASSERT_NE(err, nullptr);
  for (std::size_t t : {0u, 150u, 299u})
    EXPECT_NEAR(err->y[t], y(t, 0) + m.beta(1, 0) * y(t, 1) + m.beta_deterministic(0, 0), 1e-12);
  const auto adf = s::augmented_dickey_fuller(err->y);
  EXPECT_NE(layout.panel(1).subtitle_text().find(std::format("ADF {:.2f}", adf.statistic)), std::string::npos);
  EXPECT_THROW((void)s::plot_cointegration(y, m, {"a"}), std::invalid_argument);
}

TEST(TimeSeriesPlots, RollingOriginAccuracyAndLossDifferential) {
  const auto y = ar1(120, 0.6, 15);
  const s::Forecaster mean0 = [](const std::vector<double>&, std::size_t k) { return std::vector<double>(k, 0.0); };
  const s::Forecaster last = [](const std::vector<double>& h, std::size_t k) { return std::vector<double>(k, h.back()); };
  const auto a = s::rolling_origin_errors(y, mean0, 60, 3);
  const auto b = s::rolling_origin_errors(y, last, 60, 3);
  ASSERT_EQ(a.size(), 60u);
  EXPECT_DOUBLE_EQ(b[0][2], y[62] - y[59]);
  EXPECT_TRUE(std::isnan(a.back()[1]));
  const auto acc = s::plot_forecast_accuracy({a, b}, {"zero", "last"});
  const auto& line = find(acc.panel(0), Kind::Line, "zero");
  double ss = 0;
  int count = 0;
  for (const auto& row : a)
    if (std::isfinite(row[1])) ss += row[1] * row[1], ++count;
  EXPECT_NEAR(line.y[1], std::sqrt(ss / count), 1e-12);
  // The differential band excludes zero exactly when the two-sided 5% test rejects.
  std::vector<double> e1, e2;
  for (const auto& row : a) e1.push_back(row[0]);
  for (const auto& row : b) e2.push_back(row[0]);
  const auto test = s::diebold_mariano_test(e1, e2);
  const auto ld = s::plot_loss_differential(e1, e2);
  const g::DataSeries* band = nullptr;
  for (const auto& d : ld.panel(0).series())
    if (d.kind == Kind::Polygon) band = &d;
  ASSERT_NE(band, nullptr);
  const bool excludes = band->y[0] > 0 || band->y[2] < 0;
  EXPECT_EQ(excludes, test.p_value < 0.05);
  EXPECT_NEAR(0.5 * (band->y[0] + band->y[2]), test.mean_differential, 1e-12);
  EXPECT_THROW((void)s::rolling_origin_errors(y, mean0, 0, 3), std::invalid_argument);
  EXPECT_THROW((void)s::plot_forecast_accuracy({a}, {"x"}, 2, 4), std::invalid_argument);
}

TEST(TimeSeriesPlots, HawkesIntensityAndResiduals) {
  const s::HawkesParameters p{.mu = 0.4, .alpha = 0.5, .beta = 1.0};
  const std::vector<double> t{1.0, 1.5, 4.0, 4.2, 9.0};
  const auto layout = s::plot_hawkes(t, p, 0, 10);
  ASSERT_EQ(layout.panel_count(), 2u);
  // The intensity just after the second event: mu + alpha (e^{-0.5 beta} + 1).
  const g::DataSeries* lam = nullptr;
  for (const auto& d : layout.panel(0).series())
    if (d.kind == Kind::Line && d.x.size() > 100) lam = &d;
  ASSERT_NE(lam, nullptr);
  bool found_before = false, found_after = false;
  for (std::size_t i = 0; i + 1 < lam->x.size(); ++i)
    if (lam->x[i] == 1.5 && lam->x[i + 1] == 1.5) {
      EXPECT_NEAR(lam->y[i], 0.4 + 0.5 * std::exp(-0.5), 1e-12);
      EXPECT_NEAR(lam->y[i + 1], 0.4 + 0.5 * (std::exp(-0.5) + 1), 1e-12);
      found_before = found_after = true;
    }
  EXPECT_TRUE(found_before && found_after);
  // QQ points are the sorted residuals against exponential quantiles.
  auto r = s::hawkes_residuals(t, p);
  std::ranges::sort(r);
  const g::DataSeries* pts = nullptr;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Scatter) pts = &d;
  ASSERT_NE(pts, nullptr);
  for (std::size_t i = 0; i < r.size(); ++i) {
    EXPECT_DOUBLE_EQ(pts->y[i], r[i]);
    EXPECT_NEAR(pts->x[i], -std::log(1 - (i + 0.5) / r.size()), 1e-12);
  }
  EXPECT_THROW((void)s::plot_hawkes({1.0}, p), std::invalid_argument);
  EXPECT_THROW((void)s::plot_hawkes({2.0, 1.0}, p), std::invalid_argument);
}
