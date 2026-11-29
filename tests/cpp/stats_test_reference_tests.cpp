/// @file stats_test_reference_tests.cpp
/// @brief Checks null references and the test reference plot against the tests they describe.

#include <datamunge/stats/anova_test.hpp>
#include <datamunge/stats/nonparametric.hpp>
#include <datamunge/stats/t_test.hpp>
#include <datamunge/stats/test_reference_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>

namespace st = datamunge::stats;
using st::NullReference;
using Kind = datamunge::graphics::DataSeries::Kind;

TEST(NullReference, ExactRankDistributionsAreProbabilities) {
  for (std::size_t n : {1u, 4u, 12u}) {
    const auto v = NullReference::signed_rank(n);
    EXPECT_EQ(v.support.size(), n * (n + 1) / 2 + 1);
    EXPECT_NEAR(std::accumulate(v.mass.begin(), v.mass.end(), 0.0), 1.0, 1e-12);
    // Symmetric about n(n+1)/4.
    for (std::size_t k = 0; k < v.mass.size(); ++k) EXPECT_NEAR(v.mass[k], v.mass[v.mass.size() - 1 - k], 1e-14);
  }
  // Every ranking of 3 + 4 observations is equally likely: P(U = 0) = 1 / C(7, 3).
  const auto u = NullReference::rank_sum(3, 4);
  EXPECT_EQ(u.support.size(), 13u);
  EXPECT_NEAR(u.mass[0], 1.0 / 35, 1e-14);
  EXPECT_NEAR(std::accumulate(u.mass.begin(), u.mass.end(), 0.0), 1.0, 1e-12);
  // U(m, n) and U(n, m) have the same distribution.
  const auto w = NullReference::rank_sum(4, 3);
  for (std::size_t k = 0; k < 13; ++k) EXPECT_NEAR(u.mass[k], w.mass[k], 1e-14);
}

TEST(NullReference, PValuesMatchTheTests) {
  const auto t = st::t_test_one_sample({1, 2, 3, 4});
  EXPECT_NEAR(st::reference_p_value(NullReference::t(t.parameter1), t.statistic), t.p_value, 1e-10);
  const std::vector<double> values = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  const auto a = st::one_way_anova(values, {3, 3, 3});
  EXPECT_NEAR(st::reference_p_value(NullReference::f(a.parameter1, a.parameter2), a.statistic), a.p_value, 1e-10);
  const std::vector<double> d = {1.2, 2.3, -0.4, 3.1, 0.8, 1.9, -1.1, 2.6};
  const auto v = st::wilcoxon_signed_rank_exact_test(d);
  EXPECT_NEAR(st::reference_p_value(NullReference::signed_rank(d.size()), v.statistic), v.p_value, 1e-12);
}

TEST(NullReference, CriticalValuesHaveTheirSize) {
  const auto [lo, hi] = st::reference_critical_values(NullReference::standard_normal(), 0.05);
  EXPECT_NEAR(hi, 1.959963984540054, 1e-9);
  EXPECT_NEAR(lo, -hi, 1e-12);
  const auto chi = st::reference_critical_values(NullReference::chi_squared(2), 0.05);
  EXPECT_TRUE(std::isinf(chi.first));
  EXPECT_NEAR(chi.second, -2 * std::log(0.05), 1e-8);
  // Discrete: attained size at most alpha, and adding the next point would exceed it.
  const auto v = NullReference::signed_rank(10);
  const auto [l, h] = st::reference_critical_values(v, 0.05);
  const double size = v.cdf(l) + v.upper_tail(h);
  EXPECT_LE(size, 0.05);
  EXPECT_GT(v.cdf(l + 1) + v.upper_tail(h - 1), 0.05);
  // Three against three can never reach 5% two-sided.
  const auto r = st::reference_critical_values(NullReference::rank_sum(3, 3), 0.05);
  EXPECT_TRUE(std::isinf(r.first) && std::isinf(r.second));
}

TEST(TestReferencePlot, ShadesTheRejectionRegion) {
  const auto p = st::test_reference_plot(NullReference::standard_normal(), -1.75);
  std::size_t polygons = 0;
  for (const auto& s : p.series()) polygons += s.kind == Kind::Polygon;
  EXPECT_EQ(polygons, 2u);
  const auto q = st::test_reference_plot(NullReference::signed_rank(10), 50);
  // Rejected support points are drawn as the red segment layer.
  std::vector<const datamunge::graphics::DataSeries*> seg;
  for (const auto& s : q.series())
    if (s.kind == Kind::Segment) seg.push_back(&s);
  ASSERT_EQ(seg.size(), 2u);
  const auto [l, h] = st::reference_critical_values(NullReference::signed_rank(10), 0.05);
  for (std::size_t k = 0; k < seg[1]->x.size(); ++k) EXPECT_TRUE(seg[1]->x[k] <= l || seg[1]->x[k] >= h);
  EXPECT_NE(q.subtitle_text().find("size"), std::string::npos);
}
