/// @file stats_linear_model_plots_tests.cpp
/// @brief Checks linear-model figures against the fitted models and direct computations.

#include <datamunge/stats/linear_model_plots.hpp>

#include <datamunge/datasets/datasets.hpp>
#include <datamunge/stats/factorial_design.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/quantile_regression.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>

namespace s = datamunge::stats;
namespace ds = datamunge::datasets;
using Kind = datamunge::graphics::DataSeries::Kind;

TEST(LinearModelPlots, CoefficientPlotDrawsEstimates) {
  const auto mt = ds::mtcars();
  const s::LM fit(mt, "mpg ~ wt + hp");
  const auto set = s::coefficient_set(fit, "m", 0.9);
  ASSERT_EQ(set.terms.size(), 2u);
  const auto ci = fit.confidence_intervals(0.9);
  EXPECT_DOUBLE_EQ(set.terms[1].estimate, fit.coefficients()[2]);
  EXPECT_DOUBLE_EQ(set.terms[1].lower, ci[2].lower);
  const auto plot = s::plot_coefficients({set});
  const auto& pts = plot.series()[1];
  ASSERT_EQ(pts.kind, Kind::Scatter);
  EXPECT_DOUBLE_EQ(pts.x[0], fit.coefficients()[1]);
  EXPECT_DOUBLE_EQ(pts.y[0], 1.0);  // first term drawn at the top row
}

TEST(LinearModelPlots, AddedVariablesFollowFrischWaughLovell) {
  const auto mt = ds::mtcars();
  const s::LM fit(mt, "mpg ~ wt + hp + qsec");
  const auto av = s::added_variables(fit, mt);
  ASSERT_EQ(av.size(), 3u);
  for (std::size_t j = 0; j < 3; ++j) {
    EXPECT_NEAR(av[j].slope, fit.coefficients()[j + 1], 1e-9);
    for (std::size_t i = 0; i < av[j].y_residual.size(); ++i)
      EXPECT_NEAR(av[j].y_residual[i] - av[j].slope * av[j].x_residual[i], fit.residuals()[i], 1e-9);
  }
  EXPECT_EQ(s::plot_added_variables(fit, mt).panel_count(), 3u);
  const auto pr = s::partial_residuals(fit, mt);
  for (std::size_t i = 0; i < pr[0].x.size(); ++i)
    EXPECT_NEAR(pr[0].partial[i] - pr[0].slope * pr[0].x[i], fit.residuals()[i], 1e-12);
}

TEST(LinearModelPlots, InfluenceMatchesModelAndCaseDeletion) {
  const auto mt = ds::mtcars();
  const s::LM fit(mt, "mpg ~ wt + hp");
  const auto m = s::influence_measures(fit, mt);
  for (std::size_t i = 0; i < m.leverage.size(); ++i) {
    EXPECT_NEAR(m.leverage[i], fit.leverage()[i], 1e-10);
    EXPECT_NEAR(m.cooks[i], fit.cooks_distance()[i], 1e-10);
    EXPECT_NEAR(m.studentized[i], fit.studentized_residuals()[i], 1e-10);
  }
  // DFBETAS of case 17 against an explicit refit without it.
  const std::size_t drop = 16;
  std::vector<double> mpg, wt, hp;
  const auto a = mt.get_column("mpg").values(), b = mt.get_column("wt").values(), c = mt.get_column("hp").values();
  for (std::size_t i = 0; i < a.size(); ++i)
    if (i != drop) mpg.push_back(a[i]), wt.push_back(b[i]), hp.push_back(c[i]);
  datamunge::dstruct::DataFrame d;
  d.add_column("mpg", mpg), d.add_column("wt", wt), d.add_column("hp", hp);
  const s::LM reduced(d, "mpg ~ wt + hp");
  for (std::size_t j = 0; j < 3; ++j) {
    const double unscaled = (fit.coefficients()[j] - reduced.coefficients()[j]) /
                            (reduced.sigma() * fit.standard_errors()[j] / fit.sigma());
    EXPECT_NEAR(m.dfbetas[drop][j], unscaled, 1e-8);
  }
  EXPECT_NEAR(m.dffits[drop], m.studentized[drop] * std::sqrt(m.leverage[drop] / (1 - m.leverage[drop])), 1e-12);
  const auto bubble = s::plot_influence_bubble(m);
  EXPECT_DOUBLE_EQ(bubble.series()[drop].x[0], m.leverage[drop]);
  EXPECT_DOUBLE_EQ(bubble.series()[drop].y[0], m.studentized[drop]);
  EXPECT_EQ(s::plot_influence_index(m).panel_count(), 6u);
}

TEST(LinearModelPlots, EffectsAverageOverOtherPredictors) {
  const auto mt = ds::mtcars();
  const s::LM fit(mt, "mpg ~ wt + hp");
  const auto e = s::effect(fit, mt, "wt", 0.95, 5);
  const auto hp = mt.get_column("hp").values();
  const double mean_hp = std::accumulate(hp.begin(), hp.end(), 0.0) / hp.size();
  for (std::size_t k = 0; k < e.x.size(); ++k) {
    EXPECT_NEAR(e.estimate[k], fit.coefficients()[0] + fit.coefficients()[1] * e.x[k] + fit.coefficients()[2] * mean_hp, 1e-9);
    EXPECT_LT(e.lower[k], e.estimate[k]);
  }
  const auto plot = s::plot_effect(e);
  EXPECT_EQ(plot.series().back().y, e.estimate);
  // Factor effect: in a one-way model the level means are the group means.
  const auto iris = ds::iris();
  const s::LM oneway(iris, "Sepal.Length ~ Species");
  const auto f = s::effect(oneway, iris, "Species");
  ASSERT_TRUE(f.categorical);
  EXPECT_NEAR(f.estimate[0], 5.006, 1e-9);
  const auto tg = ds::tooth_growth();
  const auto inter = s::plot_interaction(s::LM(tg, "len ~ supp * dose"), tg, "dose", "supp");
  EXPECT_EQ(inter.title_text(), "Interaction of dose and supp");
}

TEST(LinearModelPlots, MarginalMeansComparisonMatchesPooledTTests) {
  const auto iris = ds::iris();
  const s::LM fit(iris, "Sepal.Length ~ Species");
  const auto c = s::marginal_means_comparison(fit, iris, "Species");
  EXPECT_NEAR(c.estimate[1], 5.936, 1e-9);
  // Pooled two-sample t test between versicolor and virginica, Bonferroni over 3 pairs.
  const double se = fit.sigma() * std::sqrt(2.0 / 50), t = (6.588 - 5.936) / se;
  const double p = std::min(1.0, 3 * 2 * (1 - datamunge::random::student_t_cdf(t, 147)));
  EXPECT_NEAR(c.p_values[1][2], p, 1e-9);
  // Equal group sizes give equal arrows whose pairwise sum is the Bonferroni half-width.
  const double w = datamunge::random::student_t_quantile(1 - 0.05 / 6, 147) * se;
  EXPECT_NEAR(c.arrow[0] + c.arrow[1], w, 1e-9);
  EXPECT_EQ(s::plot_anova_decomposition(fit, iris, "Species").panel_count(), 2u);
}

TEST(LinearModelPlots, BoxCoxAndSpreadLevel) {
  const auto mt = ds::mtcars();
  const s::LM fit(mt, "mpg ~ wt + hp");
  const auto b = s::box_cox_profile(fit, mt, -1, 1, 21);
  // At λ = 1 the profile is −n/2 log(RSS/n) of the untransformed fit.
  EXPECT_NEAR(b.log_likelihood[20], -16 * std::log(fit.rss() / 32), 1e-9);
  EXPECT_GE(b.estimate, b.lower);
  EXPECT_LE(b.estimate, b.upper);
  const auto sl = s::spread_level(fit);
  const auto plot = s::plot_spread_level(sl);
  EXPECT_NEAR(sl.power, 1 - sl.slope, 1e-15);
  EXPECT_EQ(plot.series()[0].x, sl.log_fitted);
  const auto acf = s::plot_residual_acf({1, 2, 1, 2}, 2, 0.5);
  EXPECT_EQ(acf.subtitle_text(), "Durbin–Watson d = 0.300, p = 0.5000");
}

TEST(LinearModelPlots, QuantileFanUsesFittedQuantiles) {
  const auto mt = ds::mtcars();
  const auto plot = s::plot_quantile_fan(mt, "mpg", "wt", {0.5});
  s::QuantileRegressionOptions o;
  o.quantile = 0.5;
  const s::QuantileRegression q(mt, "mpg ~ wt", o);
  const auto& line = plot.series()[1];
  EXPECT_NEAR(line.y[0], q.coefficients()[0] + q.coefficients()[1] * line.x[0], 1e-9);
  const auto proc = s::quantile_process(mt, "mpg ~ wt", {0.25, 0.5, 0.75});
  const s::LM ols(mt, "mpg ~ wt");
  EXPECT_EQ(s::plot_quantile_process(proc, &ols).panel_count(), 2u);
}

TEST(LinearModelPlots, SegmentedNonlinearAndIsotonic) {
  const std::vector<double> x{0, 1, 2, 3, 4, 5, 6, 7}, y{0, 1.1, 1.9, 3.1, 3.4, 3.6, 3.9, 4.1};
  const auto seg = s::segmented_regression(x, y, {.profile_intervals = false});
  const auto sp = s::plot_segmented(x, y, seg);
  const auto& broken = sp.series()[1];
  EXPECT_DOUBLE_EQ(broken.x[1], seg.breakpoints[0]);
  EXPECT_NEAR(broken.y.back(), seg.fitted.back(), 1e-9);
  // A model linear in its parameters has exactly linear profile traces: τ = (θ − θ̂)/SE.
  const std::vector<double> xs{1, 2, 3, 4, 5, 6}, ys{2.1, 3.9, 6.2, 7.8, 10.1, 12.2};
  const s::CurveModel line = [](double t, const std::vector<double>& b) { return b[0] + b[1] * t; };
  const auto fit = s::nonlinear_least_squares(ys, {0, 1}, [&](const std::vector<double>& b) {
    std::vector<double> m;
    for (double t : xs) m.push_back(line(t, b));
    return m;
  });
  const auto prof = s::nls_profile(xs, ys, line, fit, {"a", "b"}, 2, 5);
  EXPECT_NEAR(prof.tau[1].back(), 2.0, 1e-4);
  EXPECT_NEAR(prof.tau[0].front(), -2.0, 1e-4);
  EXPECT_EQ(s::plot_nls_profile(prof).panel_count(), 3u);
  const auto nls = s::plot_nls_fit(xs, ys, line, fit);
  EXPECT_NEAR(nls.series()[1].y.front(), fit.parameters[0] + fit.parameters[1], 1e-9);
  const std::vector<double> ix{1, 2, 3, 4}, iy{1, 3, 2, 4};
  const auto iso = s::fit_isotonic(ix, iy);
  const auto ip = s::plot_isotonic(ix, iy, iso);
  EXPECT_EQ(ip.subtitle_text(), "3 blocks from 4 points (1 pooled)");
}

TEST(LinearModelPlots, PassingBablokAndLineFits) {
  const std::vector<double> x{1, 2, 3, 4, 5}, y{3, 5, 7, 9, 11};
  const auto pb = s::passing_bablok_regression(x, y);
  EXPECT_DOUBLE_EQ(pb.slope, 2.0);
  EXPECT_DOUBLE_EQ(pb.intercept, 1.0);
  // Slopes below −1 shift the median: the estimator is symmetric under swapping the axes.
  const std::vector<double> u{1, 2, 3, 4, 5, 6}, v{1.2, 1.9, 3.3, 3.8, 5.4, 5.9};
  EXPECT_NEAR(s::passing_bablok_regression(u, v).slope, 1.0 / s::passing_bablok_regression(v, u).slope, 0.15);
  EXPECT_THROW((void)s::passing_bablok_regression({1, 1}, {2, 3}), std::invalid_argument);
  const auto plot = s::plot_line_fits(x, y);
  EXPECT_EQ(plot.series().size(), 6u);
}

TEST(LinearModelPlots, FactorialEffectsAndLenth) {
  const auto d = s::full_factorial_design(3);
  std::vector<double> y;
  for (std::size_t r = 0; r < 8; ++r) y.push_back(10 + 3 * d.runs(r, 0) + d.runs(r, 1) * d.runs(r, 2));
  const auto e = s::factorial_effects(d.runs, y);
  ASSERT_EQ(e.labels, (std::vector<std::string>{"A", "B", "AB", "C", "AC", "BC", "ABC"}));
  EXPECT_DOUBLE_EQ(e.effects[0], 6.0);
  EXPECT_DOUBLE_EQ(e.effects[5], 2.0);
  EXPECT_DOUBLE_EQ(e.effects[1], 0.0);
  EXPECT_DOUBLE_EQ(e.pse, 0.0);
  EXPECT_EQ(s::plot_factorial(d.runs, y).panel_count(), 4u);
  EXPECT_THROW((void)s::factorial_effects(datamunge::linalg::DenseMatrix<double>(2, 1, 0.5), {1, 2}), std::invalid_argument);
  // A 2^(4-1) design with D = ABC has 7 alias sets; main effects keep their own labels.
  const auto half = s::fractional_factorial_design(4, {"ABC"});
  std::vector<double> z;
  for (std::size_t r = 0; r < half.runs.rows(); ++r) z.push_back(half.runs(r, 3) * 2 + half.runs(r, 0) * half.runs(r, 1));
  const auto f = s::factorial_effects(half.runs, z);
  ASSERT_EQ(f.labels.size(), 7u);
  const auto at = [&](const std::string& l) { return f.effects[std::ranges::find(f.labels, l) - f.labels.begin()]; };
  EXPECT_DOUBLE_EQ(at("D"), 4.0);
  EXPECT_DOUBLE_EQ(at("AB"), 2.0);
}

TEST(LinearModelPlots, DesignVarianceAndResponseSurface) {
  const auto d = s::full_factorial_design(2);
  EXPECT_NEAR(s::scaled_prediction_variance(d.runs, s::DesignModel::first_order, {0, 0}), 1.0, 1e-12);
  EXPECT_NEAR(s::scaled_prediction_variance(d.runs, s::DesignModel::first_order, {1, 1}), 3.0, 1e-12);
  EXPECT_THROW((void)s::scaled_prediction_variance(d.runs, s::DesignModel::second_order, {0, 0}), std::invalid_argument);
  const auto ccd = s::central_composite_design(2);
  std::vector<double> y;
  for (std::size_t r = 0; r < ccd.runs.rows(); ++r) {
    const double a = ccd.runs(r, 0) - 0.4, b = ccd.runs(r, 1) + 0.3;
    y.push_back(20 - a * a - 2 * b * b);
  }
  const auto surf = s::fit_quadratic_surface(ccd.runs, y);
  const auto plot = s::plot_response_surface(surf, ccd.runs);
  const auto& sp = plot.series().back();
  EXPECT_NEAR(sp.x[0], 0.4, 1e-9);
  EXPECT_NEAR(sp.y[0], -0.3, 1e-9);
  EXPECT_EQ(s::plot_design_variance({{"CCD", ccd.runs}, {"2^2", d.runs}}, s::DesignModel::first_order).panel_count(), 2u);
}

TEST(LinearModelPlots, DesignFollowsFitContrastsAndRejectsWeights) {
  const auto iris = ds::iris();
  const s::LM sum(iris, "Sepal.Length ~ Petal.Width + Species",
                  {.contrasts = {{"Species", s::FactorContrast::Sum}}});
  const auto av = s::added_variables(sum, iris);
  for (std::size_t j = 0; j < av.size(); ++j) EXPECT_NEAR(av[j].slope, sum.coefficients()[j + 1], 1e-9);
  auto weighted = iris;
  weighted.add_column("w", std::vector<double>(iris.nrows(), 2.0));
  const s::LM wfit(weighted, "Sepal.Length ~ Petal.Width", {.weights_column = "w"});
  EXPECT_THROW((void)s::model_design(wfit, weighted), std::invalid_argument);
  // Means and effects use the model itself, so weighted fits are fine there.
  EXPECT_NO_THROW((void)s::effect(wfit, weighted, "Petal.Width"));
}

TEST(LinearModelPlots, EffectsIgnoreMissingValues) {
  const auto penguins = ds::penguins();
  const s::LM fit(penguins, "body_mass_g ~ flipper_length_mm + species");
  const auto e = s::effect(fit, penguins, "flipper_length_mm", 0.95, 3);
  EXPECT_DOUBLE_EQ(e.x.front(), 172.0);  // the shortest recorded flipper, not a null read as zero
  EXPECT_DOUBLE_EQ(e.x.back(), 231.0);
}
