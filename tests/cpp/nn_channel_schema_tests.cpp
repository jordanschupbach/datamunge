/// @file nn_channel_schema_tests.cpp
/// @brief Check Tensor gathers and projection recording through native selection.

#include <gtest/gtest.h>

#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/channel_pruning.hpp>
#include <datamunge/nn/feature_schema.hpp>

namespace nn = datamunge::nn;

TEST(NnChannelSchema, PrunedChannelsGatherAndScatterGradients) {
  const auto dtype = nn::DType::Float64;
  const auto first =
      nn::tensor({1, -3, 5, 2, -2, 0, -4, -1}, {1, 2, 1, 4}, dtype).requires_grad_(true);
  const auto bias    = nn::tensor({1, 2, 3, 4}, {4}, dtype).requires_grad_(true);
  const auto second  = nn::ones({1, 1, 4, 2}, dtype).requires_grad_(true);
  const auto compact = nn::prune_conv_channels(first, bias, second, 2);
  EXPECT_EQ(compact.kept.to_vector<std::int32_t>(), (std::vector<std::int32_t>{2, 0}));
  EXPECT_EQ(compact.bias.to_vector<double>(), (std::vector<double>{3, 1}));
  const auto objective = nn::sum(compact.first) + nn::sum(compact.bias) + nn::sum(compact.second);
  const auto gradients = nn::grad({objective}, {first, bias, second});
  EXPECT_EQ(gradients[0].to_vector<double>(), (std::vector<double>{1, 0, 1, 0, 1, 0, 1, 0}));
  EXPECT_EQ(gradients[1].to_vector<double>(), (std::vector<double>{1, 0, 1, 0}));
  EXPECT_EQ(gradients[2].to_vector<double>(), (std::vector<double>{1, 1, 0, 0, 1, 1, 0, 0}));
}

TEST(NnChannelSchema, ConstantFeatureComparesInDtypeAndSeversReservedGradient) {
  const auto x =
      nn::tensor({1, 0.1, 2, 3, 0.2, 4}, {2, 3}, nn::DType::Float32).requires_grad_(true);
  const nn::ConstantFeature schema(1, 0.1);
  EXPECT_EQ(schema.valid_rows(x), (std::vector<std::int64_t>{0}));
  EXPECT_EQ(schema.valid_rows(nn::reverse(x, {0})), (std::vector<std::int64_t>{1}));
  const auto projected = schema.project(x);
  EXPECT_EQ(projected.to_vector<float>(), (std::vector<float>{1, .1f, 2, 3, .1f, 4}));
  const auto gradients = nn::grad({nn::sum(projected)}, {x});
  EXPECT_EQ(gradients[0].to_vector<float>(), (std::vector<float>{1, 0, 1, 1, 0, 1}));
}
