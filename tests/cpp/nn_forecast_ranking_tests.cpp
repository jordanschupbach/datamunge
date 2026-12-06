/// @file nn_forecast_ranking_tests.cpp
/// @brief Check quantile tie gradients and detached ranking targets through the C formulas.

#include <gtest/gtest.h>

#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/forecast_losses.hpp>
#include <datamunge/nn/ranking_losses.hpp>

namespace nn = datamunge::nn;

TEST(NnForecastRanking, PinballPreservesTheFirstBranchGradientAtAZeroResidual) {
  const auto dtype    = nn::DType::Float64;
  const auto forecast = nn::tensor({0., 2., 4.}, {1, 3}, dtype).requires_grad_(true);
  const auto actual   = nn::tensor({2.}, {1, 1}, dtype).requires_grad_(true);
  const auto levels   = nn::tensor({.1, .5, .9}, {3}, dtype).requires_grad_(true);
  const auto loss     = nn::quantile_forecast_loss(forecast, actual, levels);
  EXPECT_NEAR(loss.item(), .4 / 3, 1e-15);
  const auto gradients = nn::grad({loss}, {forecast, actual, levels});
  EXPECT_NEAR(gradients[0].at({0, 0}), -.1 / 3, 1e-15);
  EXPECT_NEAR(gradients[0].at({0, 1}), -.5 / 3, 1e-15);
  EXPECT_NEAR(gradients[0].at({0, 2}), .1 / 3, 1e-15);
  EXPECT_NEAR(gradients[1].item(), .5 / 3, 1e-15);
  EXPECT_NEAR(gradients[2].at({0}), 2. / 3, 1e-15);
  EXPECT_NEAR(gradients[2].at({2}), -2. / 3, 1e-15);
}

TEST(NnForecastRanking, OrderedGapsRemainInTheGradientGraph) {
  const auto raw      = nn::zeros({1, 3}, nn::DType::Float64).requires_grad_(true);
  const auto forecast = nn::ordered_quantile_forecast(raw);
  const auto dx       = nn::grad({nn::sum(forecast)}, {raw});
  EXPECT_EQ(dx[0].to_vector<double>(), (std::vector<double>{3, -.5, .5}));
}

TEST(NnForecastRanking, RankingTargetsStayDetached) {
  const auto dtype   = nn::DType::Float64;
  const auto scores  = nn::zeros({1, 2}, dtype).requires_grad_(true);
  const auto grades  = nn::tensor({1., 0.}, {1, 2}, dtype).requires_grad_(true);
  auto [ndcg, fixed] = nn::ranking_weights(scores, grades, false);
  EXPECT_EQ(ndcg, 1);
  auto       weights       = fixed.requires_grad_(true);
  const auto pair          = nn::pairwise_ranking_loss(scores, weights);
  const auto pair_gradient = nn::grad({pair}, {scores, weights}, {}, {.allow_unused = true});
  EXPECT_EQ(pair_gradient[0].to_vector<double>(), (std::vector<double>{-.5, .5}));
  EXPECT_FALSE(pair_gradient[1].defined());
  const auto list          = nn::listnet_loss(scores, grades);
  const auto list_gradient = nn::grad({list}, {scores, grades}, {}, {.allow_unused = true});
  EXPECT_LT(list_gradient[0].at({0, 0}), 0);
  EXPECT_FALSE(list_gradient[1].defined());
}
