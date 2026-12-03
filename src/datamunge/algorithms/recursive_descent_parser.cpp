/// @file recursive_descent_parser.cpp
/// @brief Recursive-descent evaluation and syntax-tree diagram (wrapper over the C API in
///        recursive_descent_parser.h).
#include <datamunge/algorithms/recursive_descent_parser.h>
#include <datamunge/algorithms/recursive_descent_parser.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/diagram.hpp"

#include <cstddef>
#include <type_traits>

/// @brief Canonical arithmetic parsing implementation.
namespace datamunge::algorithms {
/// @brief Private conversions between the C and C++ records.
namespace {

static_assert(static_cast<int>(RecursiveNodeKind::Number) == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_NUMBER);
static_assert(static_cast<int>(RecursiveNodeKind::Unary) == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_UNARY);
static_assert(static_cast<int>(RecursiveNodeKind::Binary) == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_BINARY);
static_assert(static_cast<int>(RecursiveNodeKind::Group) == DATAMUNGE_ALGORITHMS_RECURSIVE_NODE_GROUP);

/// @brief Owns a C result until it is converted.
struct CResult {
  datamunge_algorithms_RecursiveDescentResult r{}; ///< The C result.
  /// @brief Releases the C arrays.
  ~CResult() { datamunge_algorithms_RecursiveDescentResult_free(&r); }
};

/// @brief C options of C++ options.
/// @param o The options.
/// @return The C record.
datamunge_algorithms_RecursiveDescentOptions c_options(const RecursiveDescentOptions& o) noexcept {
  return {o.max_bytes, o.max_depth, o.max_calls, o.max_nodes};
}

/// @brief Runs the C producer and converts its result.
/// @param text Source.
/// @param o Policies.
/// @param capture Retain the syntax tree.
/// @return The C++ result.
RecursiveDescentResult produce(const std::string& text, const RecursiveDescentOptions& o, bool capture) {
  const auto co = c_options(o);
  CResult c;
  base::check(capture ? datamunge_algorithms_recursive_descent_trace(base::text(text), &co, &c.r)
                      : datamunge_algorithms_recursive_descent_run(base::text(text), &co, &c.r));
  RecursiveDescentResult out;
  out.value = c.r.value;
  out.expression.assign(c.r.expression, c.r.expression_size);
  out.nodes.reserve(c.r.n_nodes);
  for (std::size_t i = 0; i < c.r.n_nodes; ++i) {
    const auto& n = c.r.nodes[i];
    out.nodes.push_back({static_cast<RecursiveNodeKind>(n.kind), n.operation, n.begin, n.end, n.left, n.right, n.value});
  }
  out.root = c.r.root;
  out.calls = c.r.calls;
  out.max_depth = c.r.max_depth;
  out.numbers = c.r.numbers;
  out.unary_operations = c.r.unary_operations;
  out.binary_operations = c.r.binary_operations;
  out.groups = c.r.groups;
  return out;
}

} // namespace
RecursiveDescentResult recursive_descent_run(
    const std::string&             text,
    const RecursiveDescentOptions& o) {
  return produce(text, o, false);
}
RecursiveDescentResult recursive_descent_trace(
    const std::string&             text,
    const RecursiveDescentOptions& o) {
  return produce(text, o, true);
}
double recursive_descent_eval(const std::string& text) {
  double v = 0;
  base::check(datamunge_algorithms_recursive_descent_eval(base::text(text), &v));
  return v;
}
graphics::Diagram recursive_descent_diagram(
    const RecursiveDescentResult& t,
    std::size_t                   max_nodes) {
  std::vector<datamunge_algorithms_RecursiveNode> nodes;
  nodes.reserve(t.nodes.size());
  for (const auto& n : t.nodes)
    nodes.push_back({static_cast<datamunge_algorithms_RecursiveNodeKind>(n.kind), n.operation, n.begin, n.end, n.left,
                     n.right, n.value});
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_algorithms_recursive_descent_diagram(base::text(t.expression), nodes.data(), nodes.size(), t.root,
                                                             max_nodes, &d));
  return graphics::DiagramAccess::adopt(d);
}
} // namespace datamunge::algorithms
