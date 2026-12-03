/// @file network_analysis.cpp
/// @brief C++ wrappers over the C PageRank system assembly (network_analysis.h) and TrustRank
///        (trust_rank.h).
#include <datamunge/algorithms/network_analysis.h>
#include <datamunge/algorithms/network_analysis.hpp>
#include <datamunge/algorithms/trust_rank.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies one C CSR matrix.
linalg::SparseCSR<double> convert(std::size_t n, const datamunge_algorithms_PageRankCSR& c) {
  linalg::SparseCSR<double> m;
  m.nrows = n;
  m.ncols = n;
  m.row_ptr.assign(c.row_ptr, c.row_ptr + n + 1);
  m.col_idx.assign(c.col_idx, c.col_idx + c.nnz);
  m.values.assign(c.values, c.values + c.nnz);
  return m;
}
} // namespace

PageRankSystem page_rank_system(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    double                                                  damping) {
  std::vector<std::size_t> flat;
  flat.reserve(2 * edges.size());
  for (const auto& [u, v] : edges) {
    flat.push_back(u);
    flat.push_back(v);
  }
  datamunge_algorithms_PageRankSystem c{};
  base::check(datamunge_algorithms_page_rank_system(n, flat.data(), edges.size(), damping, &c));
  base::Handle<datamunge_algorithms_PageRankSystem, datamunge_algorithms_PageRankSystem_free> owned(&c);
  return {convert(n, c.matrix), convert(n, c.transpose), std::vector<double>(c.rhs, c.rhs + n)};
}

std::vector<double> trust_rank(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::size_t>&                         seeds,
    double                                                  damping,
    double                                                  tolerance,
    std::size_t                                             max_iterations) {
  return trust_rank_work(n, edges, seeds, damping, tolerance, max_iterations).rank;
}

} // namespace datamunge::algorithms
