/// @file causal_sem_plots_tests.cpp
/// @brief Checks the SEM path diagram's labels against the fitted model.

#include <datamunge/causal/sem_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <random>

namespace c = datamunge::causal;
using datamunge::linalg::DenseMatrix;

TEST(SemPlots, StandardizedPathsAndUnexplainedShares) {
  const c::DAG g(3, {{0, 1}, {1, 2}, {0, 2}});
  std::mt19937_64 rng(2);
  std::normal_distribution<double> z;
  DenseMatrix<double> x(500, 3);
  for (std::size_t i = 0; i < 500; ++i) {
    x(i, 0) = 2 * z(rng);
    x(i, 1) = 0.5 * x(i, 0) + z(rng);
    x(i, 2) = -0.4 * x(i, 1) + 0.3 * x(i, 0) + 1.5 * z(rng);
  }
  const auto sem = c::fit_linear_sem(g, x);
  const auto svg = c::plot_sem_path(sem, {{0, 0}, {5, 3}, {10, 0}}, {"X", "M", "Y"}).to_svg();
  const auto cov = sem.moments().covariance;
  const auto beta = [&](std::size_t child, std::size_t parent) {
    return sem.coefficients()(child, parent) * std::sqrt(cov(parent, parent) / cov(child, child));
  };
  EXPECT_TRUE(svg.contains(std::format("{:.2f}", beta(1, 0))));
  EXPECT_TRUE(svg.contains(std::format("{:.2f}", beta(2, 1))));
  EXPECT_LT(beta(2, 1), 0);
  // 1 - R² of M: with one parent it is 1 - beta².
  const double unexplained = sem.residual_variances()[1] / cov(1, 1);
  EXPECT_NEAR(unexplained, 1 - beta(1, 0) * beta(1, 0), 1e-10);
  EXPECT_TRUE(svg.contains(std::format("1 − R² = {:.2f}", unexplained)));
  const auto raw = c::plot_sem_path(sem, {{0, 0}, {5, 3}, {10, 0}}, {"X", "M", "Y"}, false).to_svg();
  EXPECT_TRUE(raw.contains(std::format("{:.2f}", sem.coefficients()(1, 0))));
  EXPECT_THROW((void)c::plot_sem_path(sem, {{0, 0}}, {"X"}), std::invalid_argument);
}
