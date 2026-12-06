/// @file
/// @brief Seeded graph walks and skip-gram context pairs.
#pragma once

#include <algorithm>
#include <cmath>
#include <datamunge/nn/tensor.hpp>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace datamunge::nn {

/// @brief Own a corpus of node walks, sampling draws, and ordered context pairs.
///
/// @par Example
/// @code
/// namespace n = dm::nn;
/// std::mt19937 rng(7);
/// const auto graph = n::tensor({0.,1.,1.,0.}, {2,2}, n::DType::Int32);
/// const auto corpus = n::node_walk_corpus(graph, 1, 3, 1, rng);
/// // corpus.walks contains [0,1,0] and [1,0,1].
/// @endcode
/// @see node_walk_corpus()
struct NodeWalkCorpus {
  Tensor walks; ///< Int32 [walks,length], including the starting node.
  Tensor draws; ///< Float64 [walks,length-1] uniforms consumed in sampling order.
  Tensor pairs; ///< Int32 [pairs,2], with the center ID before the context ID.
};

/// @brief Sample DeepWalk or node2vec walks and extract skip-gram pairs.
///
/// Uses a binary adjacency in source/destination order. Starts each node
/// once per round in ascending node order. The first transition is uniform.
/// Subsequent transitions weight a return by 1/p, an edge to a neighbor of
/// the previous node by 1, and an outward edge by 1/q. The supplied RNG
/// advances once per transition. The context window stays inside each walk.
/// The result owns CPU tensors.
///
/// @param adjacency Square Int32/64 binary adjacency with at least one outgoing edge per node.
/// @param per_node Positive number of walks per start node.
/// @param length Length of each walk, including its start, at least two.
/// @param window Positive context radius.
/// @param rng Caller-owned MT19937 engine, advanced in place.
/// @param p Positive finite return parameter. Default one.
/// @param q Positive finite outward parameter. Default one.
/// @return Walks, uniforms, and ordered skip-gram pairs.
/// @throws std::invalid_argument For invalid dimensions, graph entries or transition weights.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// std::mt19937 rng(7);
/// const auto graph = n::tensor({0.,1.,1.,0.}, {2,2}, n::DType::Int32);
/// const auto corpus = n::node_walk_corpus(graph, 1, 3, 1, rng, .5, 2.);
/// // corpus.pairs.shape() == {8,2}.
/// @endcode
/// @par References
/// - Perozzi, Al-Rfou, and Skiena (2014), DeepWalk, https://arxiv.org/abs/1403.6652
/// - Grover and Leskovec (2016), node2vec, https://arxiv.org/abs/1607.00653
/// @see NodeWalkCorpus, gather()
NodeWalkCorpus node_walk_corpus(
    const Tensor& adjacency,
    int           per_node,
    int           length,
    int           window,
    std::mt19937& rng,
    double        p = 1.,
    double        q = 1.);

} // namespace datamunge::nn
