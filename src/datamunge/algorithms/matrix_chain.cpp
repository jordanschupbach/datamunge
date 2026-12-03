/// @file matrix_chain.cpp
/// @brief C++ wrapper over the C matrix-chain DP (datamunge/algorithms/matrix_chain.h).

#include <datamunge/algorithms/matrix_chain.h>
#include <datamunge/algorithms/matrix_chain.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Copies a C analysis.
MatrixChainAnalysis from_c(const datamunge_algorithms_MatrixChainAnalysis& a) {
  MatrixChainAnalysis out;
  out.result.cost             = a.cost;
  out.result.parenthesization = a.parenthesization ? a.parenthesization : "";
  out.costs.resize(a.side);
  out.splits.resize(a.side);
  for (std::size_t r = 0; r < a.side; ++r) {
    out.costs[r].assign(a.costs + r * a.side, a.costs + (r + 1) * a.side);
    out.splits[r].assign(a.splits + r * a.side, a.splits + (r + 1) * a.side);
  }
  out.work = {a.work.trials, a.work.improvements, a.work.cells};
  return out;
}
/// @brief Owns a C analysis.
struct AnalysisOwner {
  datamunge_algorithms_MatrixChainAnalysis a{};
  ~AnalysisOwner() { datamunge_algorithms_MatrixChainAnalysis_free(&a); }
};
} // namespace
MatrixChainResult matrix_chain_order(const std::vector<int>& dims) {
  AnalysisOwner o;
  base::check(datamunge_algorithms_matrix_chain_analyze(dims.data(), dims.size(), &o.a));
  return {o.a.cost, o.a.parenthesization};
}
MatrixChainAnalysis matrix_chain_analyze(const std::vector<int>& dims) {
  AnalysisOwner o;
  base::check(datamunge_algorithms_matrix_chain_analyze(dims.data(), dims.size(), &o.a));
  return from_c(o.a);
}
MatrixChainTrace matrix_chain_trace(const std::vector<int>& dims, std::size_t limit) {
  struct Owner {
    datamunge_algorithms_MatrixChainTrace t{};
    ~Owner() { datamunge_algorithms_MatrixChainTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_matrix_chain_trace(dims.data(), dims.size(), limit, &o.t));
  MatrixChainTrace out;
  out.dimensions.assign(o.t.dimensions, o.t.dimensions + o.t.dimension_count);
  out.analysis = from_c(o.t.analysis);
  out.trials.reserve(o.t.trial_count);
  for (std::size_t i = 0; i < o.t.trial_count; ++i) {
    const auto& t = o.t.trials[i];
    out.trials.push_back({t.i, t.j, t.k, t.left, t.right, t.product, t.cost, t.selected});
  }
  out.commits.reserve(o.t.commit_count);
  for (std::size_t i = 0; i < o.t.commit_count; ++i) {
    const auto& c = o.t.commits[i];
    out.commits.push_back({c.i, c.j, c.split, c.cost});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
long long matrix_chain_left_cost(const std::vector<int>& d) {
  long long v = 0;
  base::check(datamunge_algorithms_matrix_chain_left_cost(d.data(), d.size(), &v));
  return v;
}
long long matrix_chain_right_cost(const std::vector<int>& d) {
  long long v = 0;
  base::check(datamunge_algorithms_matrix_chain_right_cost(d.data(), d.size(), &v));
  return v;
}
std::vector<int> matrix_chain_demo_dimensions() {
  std::size_t n = 0;
  const int*  d = datamunge_algorithms_matrix_chain_demo_dimensions(&n);
  return std::vector<int>(d, d + n);
}
} // namespace datamunge::algorithms
