/// @file stats_copula_plots_tests.cpp
/// @brief Checks copula figures against closed-form Gaussian copula quantities.

#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/copula_plots.hpp>
#include <datamunge/stats/polychoric.hpp>

#include <gtest/gtest.h>

#include <cmath>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::linalg::DenseMatrix;

TEST(CopulaPlots, GaussianChiCurveMatchesBivariateNormal) {
  const DenseMatrix<double> r(2, 2, {1, 0.6, 0.6, 1});
  const auto u = s::simulate_copula(r, s::CopulaFamily::gaussian, 0, 400, 3);
  const auto fit = s::fit_copula(u);
  const auto layout = s::plot_tail_dependence(u, {fit});
  const double rho = fit.correlation(0, 1);
  for (std::size_t side = 0; side < 2; ++side) {
    const auto& panel = layout.panel(side);
    const datamunge::graphics::DataSeries* curve = nullptr;
    for (const auto& sr : panel.series())
      if (sr.kind == Kind::Line) curve = &sr;
    ASSERT_NE(curve, nullptr);
    for (std::size_t k = 0; k < curve->x.size(); k += 7) {
      const double q = curve->x[k], z = datamunge::random::normal_quantile(1 - q);
      // Radial symmetry: P(both > q) = P(both <= 1 - q) = Phi2(z, z; rho).
      const double expected = 2 - std::log(s::bivariate_normal_cdf(z, z, rho)) / std::log(1 - q);
      EXPECT_NEAR(curve->y[k], expected, 1e-9) << "q = " << q;
    }
  }
}

TEST(CopulaPlots, EmpiricalChiAndContours) {
  const DenseMatrix<double> r(2, 2, {1, 0.5, 0.5, 1});
  const auto u = s::simulate_copula(r, s::CopulaFamily::student_t, 4, 300, 9);
  const auto fit = s::fit_copula(u, {.family = s::CopulaFamily::student_t});
  const auto layout = s::plot_tail_dependence(u, {fit}, 0, 1, 20000);
  const auto& upper = layout.panel(1);
  const datamunge::graphics::DataSeries* data = nullptr;
  for (const auto& sr : upper.series())
    if (sr.kind == Kind::Scatter) data = &sr;
  ASSERT_NE(data, nullptr);
  const double q = data->x[0], v = 1 - q;
  double count = 0;
  for (std::size_t i = 0; i < u.rows(); ++i) count += u(i, 0) <= v && u(i, 1) <= v;
  EXPECT_NEAR(data->y[0], 2 - std::log(count / u.rows()) / std::log(v), 1e-12);
  const auto fig = s::plot_copula_fit(u, fit);
  std::size_t contours = 0;
  for (const auto& sr : fig.panel(1).series()) contours += sr.kind != Kind::Scatter;
  EXPECT_GE(contours, 5u);
  EXPECT_THROW((void)s::plot_copula_fit(u, fit, 0, 0), std::invalid_argument);
}
