/// @file nn_sparse_graph_tests.cpp
/// @brief Verify sparse feature propagation and soft/hard graph pooling recording.

#include <gtest/gtest.h>

#include <cmath>
#include <datamunge/nn/autograd.hpp>
#include <datamunge/nn/coo.hpp>
#include <datamunge/nn/graph_pooling.hpp>

namespace nn = datamunge::nn;

TEST(NnSparseGraph, COOAccumulatesDuplicatesAndBackpropagates) {
  const auto indices = nn::from_vector(std::vector<std::int32_t>{0, 1, 0, 1}, {2, 2});
  const auto dtype   = nn::DType::Float64;
  const auto weights = nn::tensor({2., 3.}, {2}, dtype).requires_grad_(true);
  const auto x       = nn::tensor({1., 4.}, {2, 1}, dtype).requires_grad_(true);
  const auto y       = nn::coo_matmul(indices, weights, {3, 2}, x);
  EXPECT_EQ(y.to_vector<double>(), (std::vector<double>{20., 0., 0.}));
  const auto g = nn::grad({nn::sum(y)}, {weights, x});
  EXPECT_EQ(g[0].to_vector<double>(), (std::vector<double>{4., 4.}));
  EXPECT_EQ(g[1].to_vector<double>(), (std::vector<double>{0., 5.}));
  const auto z = nn::coo_matmul(indices, weights, {3, 2}, nn::ones({3, 1}, dtype), true);
  EXPECT_EQ(z.to_vector<double>(), (std::vector<double>{0., 5.}));
  const auto negative = nn::from_vector(std::vector<std::int64_t>{0, -1, 0, 1}, {2, 2});
  EXPECT_THROW((void)nn::coo_matmul(negative, weights, {3, 2}, x), std::out_of_range);
}

TEST(NnSparseGraph, GraphPoolingRetainsAssignmentAndUsesStableGates) {
  const auto dtype      = nn::DType::Float64;
  const auto x          = nn::tensor({2., 4.}, {1, 2, 1}, dtype).requires_grad_(true);
  const auto a          = nn::tensor({1., 2., 3., 4.}, {1, 2, 2}, dtype);
  const auto assignment = nn::tensor({.25, .75}, {1, 1, 2}, dtype).requires_grad_(true);
  const auto soft       = nn::coarsen_graph(x, a, assignment);
  EXPECT_TRUE(soft.assignment.is_same(assignment));
  EXPECT_EQ(soft.features.item(), 3.5);
  EXPECT_EQ(soft.adjacency.item(), 3.25);

  const auto scores = nn::ones({1, 2}, dtype).requires_grad_(true);
  const auto top    = nn::graph_topk_pool(x, a, scores, 1);
  EXPECT_EQ(top.assignment.to_vector<double>(), (std::vector<double>{1, 0}));
  EXPECT_EQ(top.adjacency.item(), 1);
  const auto   g    = nn::grad({nn::sum(top.features)}, {x, scores});
  const double gate = std::tanh(1.0);
  EXPECT_NEAR(g[0].at({0, 0, 0}), gate, 1e-15);
  EXPECT_NEAR(g[1].at({0, 0}), 2.0 * (1.0 - gate * gate), 1e-15);
  EXPECT_EQ(g[1].at({0, 1}), 0);
}
