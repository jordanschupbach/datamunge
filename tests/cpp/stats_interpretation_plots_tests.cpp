/// @file stats_interpretation_plots_tests.cpp
/// @brief Checks model-agnostic interpretation against closed-form answers for known models.

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/stats/random_forest_regressor.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace s = datamunge::stats;
using Rows = std::vector<std::vector<double>>;
using Kind = datamunge::graphics::DataSeries::Kind;

namespace {
/// @brief Data with three independent uniform features.
Rows uniform_rows(std::size_t n, unsigned seed = 1) {
  std::mt19937 g(seed);
  std::uniform_real_distribution<double> u(-1, 1);
  Rows r(n, std::vector<double>(3));
  for (auto& row : r)
    for (auto& v : row) v = u(g);
  return r;
}
/// @brief f = 2 x0 + x1 x2 (an additive part and an interaction).
std::vector<double> model(const Rows& r) {
  std::vector<double> o;
  for (const auto& v : r) o.push_back(2 * v[0] + v[1] * v[2]);
  return o;
}
} // namespace

TEST(InterpretationPlots, PartialDependenceOfAKnownModel) {
  const auto x = uniform_rows(200);
  const auto pd = s::partial_dependence(x, model, 0, {-1, 0, 1});
  double mean12 = 0;
  for (const auto& r : x) mean12 += r[1] * r[2] / x.size();
  EXPECT_NEAR(pd.average[2] - pd.average[0], 4.0, 1e-12);  // slope 2 over [-1, 1]
  EXPECT_NEAR(pd.average[1], mean12, 1e-12);
  EXPECT_NEAR(pd.ice[7][2], 2 + x[7][1] * x[7][2], 1e-12);
  const auto plot = s::plot_partial_dependence(pd, "x0", {.ice = true, .centered = true, .max_curves = 10});
  std::size_t lines = 0;
  for (const auto& sr : plot.series()) lines += sr.kind == Kind::Line;
  EXPECT_EQ(lines, 11u);
  const auto pd2 = s::partial_dependence_2d(x, model, 1, 2, 5);
  EXPECT_NEAR(pd2.z[4][4] - pd2.z[0][4], pd2.x[4] * pd2.y[4] - pd2.x[0] * pd2.y[4], 1e-12);
}

TEST(InterpretationPlots, AleRecoversSlopesAndInteractions) {
  const auto x = uniform_rows(400, 2);
  const auto a = s::accumulated_local_effects(x, model, 0, 10);
  // Linear in x0 with slope 2: effect difference equals 2 × edge difference.
  EXPECT_NEAR(a.effect.back() - a.effect.front(), 2 * (a.edges.back() - a.edges.front()), 1e-9);
  // x1 alone has no main effect when x2 is centred.
  const auto b = s::accumulated_local_effects(x, model, 1, 10);
  for (double e : b.effect) EXPECT_NEAR(e, 0.0, 0.08);
  // The additive pair (x0, x1) has no second-order effect; (x1, x2) does.
  const auto add = s::accumulated_local_effects_2d(x, model, 0, 1, 5);
  for (const auto& r : add.z)
    for (double v : r) EXPECT_NEAR(v, 0.0, 1e-9);
  const auto inter = s::accumulated_local_effects_2d(x, model, 1, 2, 5);
  EXPECT_GT(std::abs(inter.z.back().back()), 0.3);
}

TEST(InterpretationPlots, ShapleyValuesAreExactForAdditiveAndInteractionTerms) {
  const auto bg = uniform_rows(30, 3);
  const Rows explain{{0.5, 0.4, -0.6}, {-0.2, 0.9, 0.9}};
  const auto sv = s::shapley_values(explain, bg, model);
  EXPECT_TRUE(sv.exact);
  double m0 = 0, m1 = 0, m2 = 0, m12 = 0;
  for (const auto& r : bg) m0 += r[0] / 30, m1 += r[1] / 30, m2 += r[2] / 30, m12 += r[1] * r[2] / 30;
  for (std::size_t i = 0; i < explain.size(); ++i) {
    const auto& x = explain[i];
    EXPECT_NEAR(sv.values[i][0], 2 * (x[0] - m0), 1e-12);
    // Interaction x1 x2 splits: phi1 = ½[(x1 x2 − x1 m2) + (m1 x2 − m12)] etc.
    EXPECT_NEAR(sv.values[i][1], 0.5 * ((x[1] * m2 - m12) + (x[1] * x[2] - m1 * x[2])), 1e-12);
    double sum = sv.baseline;
    for (double v : sv.values[i]) sum += v;
    EXPECT_NEAR(sum, model({x})[0], 1e-12);
  }
  // Sampled orderings also add up exactly.
  const auto sampled = s::shapley_values(explain, bg, model, 20, 4);
  double sum = sampled.baseline;
  for (double v : sampled.values[0]) sum += v;
  EXPECT_NEAR(sum, model({explain[0]})[0], 1e-12);
  const std::vector<std::string> names{"a", "b", "c"};
  const auto wf = s::plot_shap_waterfall(sv, 0, names, 2);
  EXPECT_NE(wf.subtitle_text().find(datamunge::graphics::format_value(model({explain[0]})[0], 4)), std::string::npos);
  EXPECT_EQ(s::plot_shap_summary(sv, names).x_label_text(), "Shapley value");
  // With many rows, x1's attribution varies with x2 beyond its trend in x1, so x2 colours it.
  const auto many = s::shapley_values(uniform_rows(60, 9), bg, model);
  EXPECT_EQ(s::plot_shap_dependence(many, 1, names).subtitle_text(), "coloured by c");
}

TEST(InterpretationPlots, PermutationImportanceAndSurrogates) {
  const auto x = uniform_rows(300, 5);
  const auto y = model(x);
  const auto neg_mse = [](const std::vector<double>& t, const std::vector<double>& p) {
    double e = 0;
    for (std::size_t i = 0; i < t.size(); ++i) e += (t[i] - p[i]) * (t[i] - p[i]);
    return -e / t.size();
  };
  const auto imp = s::permutation_importance(x, y, model, neg_mse, 5);
  EXPECT_DOUBLE_EQ(imp.baseline, 0.0);
  EXPECT_GT(imp.mean[0], imp.mean[1]);  // x0 carries most of the variance
  EXPECT_GT(imp.mean[1], 0.0);
  const auto lime = s::local_surrogate({0.2, 0.5, -0.5}, x, model, 3000, 0.0, 2);
  // Locally df/dx1 = x2 = -0.5 and df/dx0 = 2; coefficients are per SD (≈ 0.577 for U(-1, 1)).
  EXPECT_NEAR(lime.coefficients[0] / 0.577, 2.0, 0.1);
  EXPECT_LT(lime.coefficients[1], 0.0);
  const auto g = s::global_surrogate(x, {"a", "b", "c"}, model, 3);
  EXPECT_GT(g.fidelity, 0.8);
  EXPECT_LT(g.fidelity, 1.0);
  const auto h = s::friedman_h(x, model, 30);
  EXPECT_NEAR(h[0][1], 0.0, 1e-9);
  EXPECT_GT(h[1][2], 0.95);  // x1 x2 is (up to sample means) a pure interaction
  EXPECT_EQ(s::plot_ceteris_paribus(x[0], x, model, {"a", "b", "c"}).panel_count(), 3u);
  const auto gb = s::plot_group_breakdown({"u", "v", "u"}, {1, 2, 3}, {1, 2, 5});
  EXPECT_EQ(gb.series()[1].y, (std::vector<double>{3, 2}));  // mean outcome per group
}

TEST(InterpretationPlots, ModelFeatureImportanceMethod) {
  datamunge::dstruct::DataFrame d;
  const auto x = uniform_rows(80, 6);
  std::vector<double> a, b, y;
  for (const auto& r : x) a.push_back(r[0]), b.push_back(r[1]), y.push_back(3 * r[0] + 0.1 * r[1]);
  d.add_column("a", a), d.add_column("b", b), d.add_column("y", y);
  const s::RandomForestRegressor rf(d, "y ~ a + b");
  const auto plot = rf.plot_feature_importance();
  // The top bar (highest y position) is the larger importance.
  const auto imp = rf.feature_importance();
  EXPECT_DOUBLE_EQ(plot.series()[0].x[1], std::max(imp[0], imp[1]));
}
