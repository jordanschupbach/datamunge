/// @file game_search.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/game_search.h).
#include <datamunge/algorithms/game_search.h>
#include <datamunge/algorithms/game_search.hpp>
#include <datamunge/base/bridge.hpp>

#include <cmath>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;
using CNode = datamunge_algorithms_GameNode;

/// @brief Writes @p node into slot @p slot, children in a fresh contiguous block.
void flatten(const GameNode& node, std::vector<CNode>& out, std::size_t slot) {
    out[slot].leaf        = node.leaf;
    out[slot].value       = node.value;
    out[slot].child_count = node.children.size();
    out[slot].first_child = 0;
    if (node.children.empty()) return;
    const std::size_t first = out.size();
    out[slot].first_child   = first;
    out.resize(first + node.children.size());
    for (std::size_t c = 0; c < node.children.size(); ++c) flatten(node.children[c], out, first + c);
}

/// @brief Owns a flat copy of a C++ tree.
struct Flat {
    std::vector<CNode>            nodes;
    datamunge_algorithms_GameTree tree{};
    explicit Flat(const GameNode& root) : nodes(1) {
        flatten(root, nodes, 0);
        tree = {nodes.data(), nodes.size()};
    }
};

GameNode rebuild(const datamunge_algorithms_GameTree& t, std::size_t i) {
    const CNode& n = t.nodes[i];
    GameNode     out;
    out.leaf  = n.leaf;
    out.value = n.value;
    out.children.reserve(n.child_count);
    for (std::size_t c = 0; c < n.child_count; ++c) out.children.push_back(rebuild(t, n.first_child + c));
    return out;
}

/// @brief Owns a library-built C tree.
struct TreeOwner {
    datamunge_algorithms_GameTree t{};
    ~TreeOwner() { datamunge_algorithms_GameTree_free(&t); }
};

GameResult convert(const datamunge_algorithms_GameResult& r) {
    GameResult out;
    out.value            = r.value;
    out.leaves_evaluated = r.leaves_evaluated;
    out.nodes_visited    = r.nodes_visited;
    out.cutoffs          = r.cutoffs;
    out.best_child       = r.best_child;
    return out;
}
} // namespace

GameResult minimax(const GameNode& root, bool maximizing) {
    const Flat                      f(root);
    datamunge_algorithms_GameResult r{};
    b::check(datamunge_algorithms_minimax(&f.tree, maximizing, &r));
    return convert(r);
}

GameResult alpha_beta(const GameNode& root, bool maximizing) {
    return alpha_beta(root, maximizing, -INFINITY, INFINITY);
}

GameResult alpha_beta(const GameNode& root, bool maximizing, double alpha, double beta) {
    const Flat                      f(root);
    datamunge_algorithms_GameResult r{};
    b::check(datamunge_algorithms_alpha_beta(&f.tree, maximizing, alpha, beta, &r));
    return convert(r);
}

GameNode random_game_tree(int depth, int branching, std::uint64_t seed) {
    TreeOwner o;
    b::check(datamunge_algorithms_random_game_tree(depth, branching, seed, &o.t));
    return rebuild(o.t, 0);
}

GameNode order_moves(const GameNode& root, bool maximizing, MoveOrder order) {
    const Flat f(root);
    TreeOwner  o;
    b::check(datamunge_algorithms_order_moves(&f.tree, maximizing,
                                              static_cast<datamunge_algorithms_MoveOrder>(order), &o.t));
    return rebuild(o.t, 0);
}

long long minimal_tree_leaves(int branching, int depth) {
    long long out = 0;
    b::check(datamunge_algorithms_minimal_tree_leaves(branching, depth, &out));
    return out;
}

double alpha_beta_branching_factor(int branching) {
    double out = 0;
    b::check(datamunge_algorithms_alpha_beta_branching_factor(branching, &out));
    return out;
}

namespace tictactoe {

char winner(const std::string& board) {
    char out = '.';
    b::check(datamunge_algorithms_tictactoe_winner(b::text(board), &out));
    return out;
}

GameNode game_tree(const std::string& board) {
    TreeOwner o;
    b::check(datamunge_algorithms_tictactoe_game_tree(b::text(board), &o.t));
    return rebuild(o.t, 0);
}

bool x_to_move(const std::string& board) {
    bool out = false;
    b::check(datamunge_algorithms_tictactoe_x_to_move(b::text(board), &out));
    return out;
}

} // namespace tictactoe
} // namespace datamunge::algorithms
