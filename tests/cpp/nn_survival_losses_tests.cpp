/// @file nn_survival_losses_tests.cpp
/// @brief Validate tied risk sets, censoring and component gradients.

#include <gtest/gtest.h>

#include <cmath>
#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/survival_losses.hpp>

namespace nn = datamunge::nn;

TEST(NnSurvivalLosses, CoxIncludesAllTiedSubjectsInEachRiskSet) {
  const auto dtype = nn::DType::Float64;
  auto       risk  = nn::zeros({3}, dtype).requires_grad_(true);
  const auto time  = nn::tensor({1., 1., 2.}, {3}, dtype);
  const auto event = nn::from_vector(std::vector<std::int64_t>{1, 1, 0});
  const auto loss  = nn::cox_partial_nll(risk, time, event);
  EXPECT_NEAR(loss.item(), std::log(3.0), 1e-15);
  const auto gradient = nn::grad({loss}, {risk})[0];
  EXPECT_NEAR(gradient.at({0}), -1.0 / 6.0, 1e-15);
  EXPECT_NEAR(gradient.at({1}), -1.0 / 6.0, 1e-15);
  EXPECT_NEAR(gradient.at({2}), 1.0 / 3.0, 1e-15);
  const auto censored = nn::cox_partial_nll(risk, time, nn::zeros_like(event));
  EXPECT_EQ(censored.item(), 0);
  EXPECT_EQ(nn::grad({censored}, {risk})[0].to_vector<double>(), (std::vector<double>{0, 0, 0}));
}

TEST(NnSurvivalLosses, DeepHitDifferentiatesLikelihoodAndComparablePairs) {
  const auto dtype = nn::DType::Float64;
  const auto mass =
      nn::tensor({.4, .1, .2, .1, .2, .2, .3, .1, .2, .2}, {2, 5}, dtype).requires_grad_(true);
  const auto time         = nn::tensor({.4, 1.2}, {2}, dtype);
  const auto cause        = nn::from_vector(std::vector<std::int64_t>{1, 0});
  const auto contribution = nn::deep_hit_loss(mass, time, cause, 2, 2);

  EXPECT_NEAR(contribution.nll.item(), -(std::log(.4) + std::log(.2)) / 2, 1e-15);
  const double expected_rank = std::exp(-.8);
  EXPECT_NEAR(contribution.ranking.item(), expected_rank, 1e-15);
  const auto likelihood = nn::grad({contribution.nll}, {mass})[0];
  EXPECT_EQ(likelihood.at({0, 0}), -1.25);
  EXPECT_EQ(likelihood.at({1, 4}), -2.5);
  EXPECT_EQ(likelihood.at({1, 0}), 0);
  const auto ranking = nn::grad({contribution.ranking}, {mass})[0];
  EXPECT_NEAR(ranking.at({0, 0}), -4.0 * expected_rank, 1e-15);
  EXPECT_NEAR(ranking.at({1, 0}), 4.0 * expected_rank, 1e-15);
  EXPECT_EQ(ranking.at({1, 4}), 0);
  const auto invalid = nn::from_vector(std::vector<std::int32_t>{1, 3});
  EXPECT_THROW((void)nn::deep_hit_loss(mass, time, invalid, 2, 2), std::invalid_argument);
}
