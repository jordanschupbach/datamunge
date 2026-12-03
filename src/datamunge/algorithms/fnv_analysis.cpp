/// @file fnv_analysis.cpp
/// @brief FNV bucket plot (wrapper over datamunge/algorithms/fnv_analysis.h).
#include <datamunge/algorithms/fnv_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
graphics::RPlot FNVBucketProfile::plot() const {
  const datamunge_algorithms_FNVBucketProfile view{
      bits, keys, distinct_keys, bytes, bucket_pairs, hash_pairs, const_cast<std::size_t*>(counts.data()),
      counts.size()};
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_fnv_bucket_plot(b.c(), &view));
  }
  return p;
}
} // namespace datamunge::algorithms
