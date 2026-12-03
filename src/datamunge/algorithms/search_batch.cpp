/// @file search_batch.cpp
/// @brief C++ wrappers over the C search batch API (search_batch.h).
#include <datamunge/algorithms/search_batch.h>
#include <datamunge/algorithms/search_batch.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Edges = std::vector<std::pair<std::size_t, std::size_t>>;
std::vector<std::size_t> flat(const Edges& e) {
  std::vector<std::size_t> out;
  out.reserve(2 * e.size());
  for (const auto& [u, v] : e) {
    out.push_back(u);
    out.push_back(v);
  }
  return out;
}
template <class F>
UnweightedSearchResult convert(F&& call) {
  datamunge_algorithms_UnweightedSearchResult c{};
  base::check(call(&c));
  base::Handle<datamunge_algorithms_UnweightedSearchResult, datamunge_algorithms_UnweightedSearchResult_free> owned(&c);
  UnweightedSearchResult r;
  if (c.path_size)
    r.path.assign(c.path, c.path + c.path_size);
  if (c.order_size)
    r.order.assign(c.order, c.order + c.order_size);
  r.found = c.found;
  return r;
}
} // namespace
UnweightedSearchResult backtracking_search(std::size_t n, const Edges& e, std::size_t s, std::size_t goal, bool directed) {
  const auto f = flat(e);
  return convert([&](auto* out) {
    return datamunge_algorithms_backtracking_search(n, f.data(), e.size(), s, goal, directed, out);
  });
}
UnweightedSearchResult best_first_search(std::size_t n, const Edges& e, std::size_t s, std::size_t goal, const std::vector<double>& h, bool directed) {
  const auto f = flat(e);
  return convert([&](auto* out) {
    return datamunge_algorithms_best_first_search(n, f.data(), e.size(), s, goal, h.data(), h.size(), directed, out);
  });
}
UnweightedSearchResult beam_search(std::size_t n, const Edges& e, std::size_t s, std::size_t goal, const std::vector<double>& h, std::size_t width, bool directed) {
  const auto f = flat(e);
  return convert([&](auto* out) {
    return datamunge_algorithms_beam_search(n, f.data(), e.size(), s, goal, h.data(), h.size(), width, directed, out);
  });
}
UnweightedSearchResult beam_stack_search(std::size_t n, const Edges& e, std::size_t s, std::size_t goal, const std::vector<double>& h, std::size_t width, bool directed) {
  const auto f = flat(e);
  return convert([&](auto* out) {
    return datamunge_algorithms_beam_stack_search(
        n, f.data(), e.size(), s, goal, h.data(), h.size(), width, directed, out);
  });
}
UnweightedSearchResult bidirectional_search(std::size_t n, const Edges& e, std::size_t s, std::size_t goal) {
  const auto f = flat(e);
  return convert([&](auto* out) {
    return datamunge_algorithms_bidirectional_search(n, f.data(), e.size(), s, goal, out);
  });
}
} // namespace datamunge::algorithms
