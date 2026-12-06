/// @file nn_graph_walks_tests.cpp
/// @brief Verify ordered node2vec walks and caller-owned MT19937 compatibility.

#include <gtest/gtest.h>

#include <datamunge/nn/graph_walks.hpp>

namespace nn = datamunge::nn;

TEST(NnGraphWalks, ConsumesOneMT19937WordForEveryTransition) {
  const auto   graph = nn::tensor({0., 1., 1., 0.}, {2, 2}, nn::DType::Int32);
  std::mt19937 actual(7), expected(7);
  const auto   corpus = nn::node_walk_corpus(graph, 2, 5, 2, actual, .5, 2.);
  ASSERT_EQ(corpus.walks.shape(), (nn::Shape{4, 5}));
  EXPECT_EQ(corpus.pairs.shape(), (nn::Shape{56, 2}));
  for (const double draw : corpus.draws.to_vector<double>())
    EXPECT_EQ(draw, (static_cast<double>(expected()) + .5) / 4294967296.);
  EXPECT_EQ(actual, expected);
}

TEST(NnGraphWalks, InvalidAdjacencyDoesNotAdvanceTheCallerEngine) {
  const auto   graph = nn::from_vector(std::vector<std::int64_t>{0, -1, 1, 0}, {2, 2});
  std::mt19937 rng(9), snapshot(rng);
  EXPECT_THROW((void)nn::node_walk_corpus(graph, 1, 3, 1, rng), std::invalid_argument);
  EXPECT_EQ(rng, snapshot);
}
