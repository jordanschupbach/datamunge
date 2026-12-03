/// @file upgma.cpp
/// @brief UPGMA clustering and dendrogram (wrappers over datamunge/algorithms/upgma.h).
#include <datamunge/algorithms/upgma.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/algorithms/upgma.h>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <type_traits>

namespace datamunge::algorithms {
static_assert(std::is_standard_layout_v<UPGMAMerge> && sizeof(UPGMAMerge) == sizeof(datamunge_algorithms_UPGMAMerge));
static_assert(offsetof(UPGMAMerge, left) == offsetof(datamunge_algorithms_UPGMAMerge, left));
static_assert(offsetof(UPGMAMerge, right) == offsetof(datamunge_algorithms_UPGMAMerge, right));
static_assert(offsetof(UPGMAMerge, height) == offsetof(datamunge_algorithms_UPGMAMerge, height));
static_assert(offsetof(UPGMAMerge, id) == offsetof(datamunge_algorithms_UPGMAMerge, id));
static_assert(offsetof(UPGMAMerge, left_size) == offsetof(datamunge_algorithms_UPGMAMerge, left_size));
static_assert(offsetof(UPGMAMerge, right_size) == offsetof(datamunge_algorithms_UPGMAMerge, right_size));

UPGMAResult upgma(std::vector<std::vector<double>> dist) {
  std::vector<const double*> rows;
  std::vector<std::size_t> sizes;
  rows.reserve(dist.size());
  sizes.reserve(dist.size());
  for (const auto& r : dist) {
    rows.push_back(r.data());
    sizes.push_back(r.size());
  }
  UPGMAResult result;
  result.merges.reserve(dist.size() > 1 && dist.size() <= DATAMUNGE_ALGORITHMS_UPGMA_MAX_LEAVES ? dist.size() - 1 : 0);
  datamunge_algorithms_UPGMAResult c;
  base::check(datamunge_algorithms_upgma(rows.data(), sizes.data(), dist.size(), &c));
  const auto* first = reinterpret_cast<const UPGMAMerge*>(c.merges);
  result.merges.assign(first, first + c.merge_count);
  result.pair_checks = c.pair_checks;
  result.distance_updates = c.distance_updates;
  datamunge_algorithms_UPGMAResult_free(&c);
  return result;
}

graphics::RPlot upgma_plot(const UPGMAResult& result, std::size_t n, const std::vector<std::string>& labels) {
  const graphics::detail::TextArray l(labels);
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_upgma_plot(
        b.c(), reinterpret_cast<const datamunge_algorithms_UPGMAMerge*>(result.merges.data()), result.merges.size(), n,
        l.data(), l.size()));
  }
  return p;
}
} // namespace datamunge::algorithms
