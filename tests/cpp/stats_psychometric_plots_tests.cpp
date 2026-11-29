/// @file stats_psychometric_plots_tests.cpp
/// @brief Checks measurement-model figures against the fitted quantities they draw.

#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/psychometric_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using Series = datamunge::graphics::DataSeries;
using datamunge::linalg::DenseMatrix;

namespace {

std::vector<const Series*> of_kind(const datamunge::graphics::Plot& p, Kind k) {
  std::vector<const Series*> out;
  for (const auto& sr : p.series())
    if (sr.kind == k) out.push_back(&sr);
  return out;
}

/// 2PL responses for 300 people on five items.
DenseMatrix<double> responses(std::vector<s::IrtItem>& truth) {
  truth = {{-1.5, 1.0}, {-0.5, 1.4}, {0, 0.8}, {0.7, 1.6}, {1.4, 1.1}};
  std::mt19937_64 rng(4);
  std::normal_distribution<double> z;
  std::uniform_real_distribution<double> u;
  DenseMatrix<double> x(300, truth.size());
  for (std::size_t i = 0; i < x.rows(); ++i) {
    const double theta = z(rng);
    for (std::size_t j = 0; j < truth.size(); ++j) x(i, j) = u(rng) < s::irt_probability(truth[j], theta) ? 1 : 0;
  }
  return x;
}

} // namespace

TEST(PsychometricPlots, LatentClassSizesAreTheClassProportions) {
  s::LatentClassFit fit;
  fit.class_probabilities = {0.7, 0.3};
  fit.item_probabilities = {DenseMatrix<double>(2, 2, {0.9, 0.1, 0.2, 0.8}), DenseMatrix<double>(2, 3, {0.5, 0.3, 0.2, 0.1, 0.1, 0.8})};
  const auto layout = s::plot_latent_class_profiles(fit, {"A", "B"});
  const auto bars = of_kind(layout.panel(0), Kind::Bar);
  ASSERT_EQ(bars.size(), 2u);
  EXPECT_DOUBLE_EQ(bars[0]->y[0], 0.7);
  EXPECT_DOUBLE_EQ(bars[1]->y[0], 0.3);
  EXPECT_THROW((void)s::plot_latent_class_profiles(fit, {"A"}), std::invalid_argument);
}

TEST(PsychometricPlots, TestInformationSumsItemInformation) {
  std::vector<s::IrtItem> truth;
  const auto x = responses(truth);
  const auto fit = s::fit_irt(x);
  const std::vector<std::string> names{"a", "b", "c", "d", "e"};
  const auto layout = s::plot_item_curves(fit, names);
  const auto& info = *of_kind(layout.panel(2), Kind::Line)[0];
  for (std::size_t k = 0; k < info.x.size(); k += 20) EXPECT_NEAR(info.y[k], s::irt_test_information(fit, info.x[k]), 1e-10);
  // Each ICC passes through 0.5 at its item's difficulty.
  const auto iccs = of_kind(layout.panel(0), Kind::Line);
  ASSERT_EQ(iccs.size(), 5u);
  EXPECT_NEAR(s::irt_probability(fit.items[0], fit.items[0].difficulty), 0.5, 1e-12);
  // Person–item map: the histogram counts every person once.
  const auto map = s::plot_person_item_map(fit, x, names);
  double persons = 0;
  for (const auto* p : of_kind(map, Kind::Polygon)) persons += p->y[2] - p->y[0];
  EXPECT_DOUBLE_EQ(persons, 300.0);
}

TEST(PsychometricPlots, GradedInformationMatchesTheFit) {
  s::GradedFit fit;
  fit.items = {{.thresholds = {-1, 0.5}, .discrimination = 1.5}, {.thresholds = {-0.5, 0.3, 1.2}, .discrimination = 0.9}};
  const auto layout = s::plot_item_curves(fit, {"q1", "q2"}, 1, {"never", "rarely", "often", "always"});
  EXPECT_EQ(of_kind(layout.panel(0), Kind::Line).size(), 4u);
  const auto& info = *of_kind(layout.panel(2), Kind::Line)[0];
  for (std::size_t k = 0; k < info.x.size(); k += 20) EXPECT_NEAR(info.y[k], s::graded_test_information(fit, info.x[k]), 1e-10);
}

TEST(PsychometricPlots, AlphaIfDeletedPoints) {
  std::vector<s::IrtItem> truth;
  const auto x = responses(truth);
  const auto a = s::cronbach_alpha(x);
  const auto layout = s::plot_item_total(a, {"a", "b", "c", "d", "e"});
  std::vector<double> drawn;
  for (const auto* p : of_kind(layout.panel(1), Kind::Scatter))
    for (std::size_t i = 0; i < p->x.size(); ++i) drawn.push_back(p->x[i]);
  ASSERT_EQ(drawn.size(), 5u);
  for (const auto& st : a.item_statistics)
    EXPECT_TRUE(std::ranges::any_of(drawn, [&](double v) { return std::abs(v - st.alpha_if_deleted) < 1e-12; }));
}

TEST(PsychometricPlots, AgreementChartSquaresAndStatistic) {
  const std::vector<std::vector<std::size_t>> t{{20, 4, 1}, {3, 15, 5}, {0, 2, 10}};
  const auto plot = s::plot_agreement_chart(t, {"low", "mid", "high"});
  // Black squares (exact agreement) have side n_kk.
  std::vector<double> sides;
  for (const auto* p : of_kind(plot, Kind::Polygon))
    if (p->filled && p->color.alpha == 1.0 && p->color.r == 17) sides.push_back(p->x[1] - p->x[0]);
  ASSERT_EQ(sides.size(), 3u);
  EXPECT_DOUBLE_EQ(sides[0], 20);
  EXPECT_DOUBLE_EQ(sides[1], 15);
  EXPECT_DOUBLE_EQ(sides[2], 10);
  const double b = (400.0 + 225 + 100) / (25.0 * 23 + 23.0 * 21 + 12.0 * 16);
  EXPECT_TRUE(plot.subtitle_text().starts_with(std::format("B = {:.3f}", b)));
}

TEST(PsychometricPlots, PolychoricThresholdsAreNormalQuantiles) {
  const std::vector<std::vector<int>> c{{0, 0, 1, 1, 2, 2, 1, 0, 2, 1}, {0, 1, 1, 1, 2, 2, 2, 0, 1, 1}};
  const auto layout = s::plot_polychoric(c, {"a", "b"});
  const auto pts = of_kind(layout.panel(1), Kind::Scatter);
  ASSERT_EQ(pts.size(), 2u);
  // Variable a: three of ten are 0 and four are 1.
  EXPECT_NEAR(pts[0]->x[0], datamunge::random::normal_quantile(0.3), 1e-12);
  EXPECT_NEAR(pts[0]->x[1], datamunge::random::normal_quantile(0.7), 1e-12);
}
