/// @file nn_model_formulas_tests.cpp
/// @brief Verify Tensor recording through the native model formula dispatch.

#include <gtest/gtest.h>

#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/factorization_machine.hpp>
#include <datamunge/nn/federated_average.hpp>
#include <datamunge/nn/langevin.hpp>
#include <datamunge/nn/linear_prototypes.hpp>

namespace nn = datamunge::nn;
using nn::Tensor;

TEST(NnModelFormulas, FactorizedInteractionsRetainBothGradients) {
  const auto dtype = nn::DType::Float64;
  const auto x     = nn::tensor({2., 3.}, {1, 2}, dtype).requires_grad_(true);
  const auto v     = nn::tensor({4., 5.}, {2, 1}, dtype).requires_grad_(true);
  const auto score = nn::factorized_interactions(x, v);
  EXPECT_EQ(score.item(), 120.0);
  const auto gradient = nn::grad({score}, {x, v});
  EXPECT_EQ(gradient[0].to_vector<double>(), (std::vector<double>{60, 40}));
  EXPECT_EQ(gradient[1].to_vector<double>(), (std::vector<double>{30, 24}));
}

TEST(NnModelFormulas, LangevinCoefficientsRetainAllThreeGradients) {
  const auto dtype = nn::DType::Float64;
  const auto x     = nn::scalar(2, dtype).requires_grad_(true);
  const auto g     = nn::scalar(4, dtype).requires_grad_(true);
  const auto z     = nn::scalar(1, dtype).requires_grad_(true);
  const auto out   = nn::stochastic_gradient_langevin_step(x, g, z, .25);
  EXPECT_EQ(out.item(), 2.0);
  const auto gradient = nn::grad({out}, {x, g, z});
  EXPECT_EQ(gradient[0].item(), 1);
  EXPECT_EQ(gradient[1].item(), -.125);
  EXPECT_EQ(gradient[2].item(), .5);
}

TEST(NnModelFormulas, LinearPrototypesKeepClippingInTheGraph) {
  const auto directions = nn::tensor({2., 3.}, {1, 2}, nn::DType::Float64).requires_grad_(true);
  const auto images     = nn::fit_linear_prototypes(directions, 1, 2, .1);
  EXPECT_NEAR(images.at({0, 0}), .88, 1e-15);
  EXPECT_EQ(images.at({0, 1}), 1.0);
  const auto gradient = nn::grad({nn::sum(images)}, {directions});
  EXPECT_NEAR(gradient[0].at({0, 0}), .19, 1e-15);
  EXPECT_EQ(gradient[0].at({0, 1}), 0.0);
}

TEST(NnModelFormulas, FederatedAverageSkipsZeroCountClients) {
  const auto dtype  = nn::DType::Float64;
  const auto x      = nn::scalar(2, dtype).requires_grad_(true);
  const auto y      = nn::scalar(4, dtype).requires_grad_(true);
  const auto unused = nn::scalar(8, dtype).requires_grad_(true);
  const auto out    = nn::federated_average({x, y, unused}, {1, 3, 0});
  EXPECT_EQ(out.item(), 3.5);
  const auto gradient = nn::grad({out}, {x, y, unused}, {}, {.allow_unused = true});
  EXPECT_EQ(gradient[0].item(), .25);
  EXPECT_EQ(gradient[1].item(), .75);
  EXPECT_FALSE(gradient[2].defined());
}
