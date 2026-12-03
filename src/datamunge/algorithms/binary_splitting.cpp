/// @file binary_splitting.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/binary_splitting.h).
#include <datamunge/algorithms/binary_splitting.h>
#include <datamunge/algorithms/binary_splitting.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
BinSplitResult binary_splitting_e(int terms) {
  datamunge_algorithms_BinSplitResult r{};
  base::check(datamunge_algorithms_binary_splitting_e(terms,&r));
  return {r.num,r.den,r.value};
}

BinSplitTrace binary_splitting_e_trace(int terms) {
  datamunge_algorithms_BinSplitTrace c{};
  base::check(datamunge_algorithms_binary_splitting_e_trace(terms,&c));
  BinSplitTrace trace;
  trace.terms=c.terms;
  trace.nodes.reserve(c.node_count);
  for (std::size_t k=0;k<c.node_count;++k) {
    const auto& n=c.nodes[k];
    trace.nodes.push_back({n.begin,n.end,n.num,n.den,n.left,n.right});
  }
  trace.result={c.result.num,c.result.den,c.result.value};
  return trace;
}
} // namespace datamunge::algorithms
