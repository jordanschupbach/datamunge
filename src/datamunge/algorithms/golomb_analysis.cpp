/// @file golomb_analysis.cpp
/// @brief Golomb length plot (wrapper over datamunge/algorithms/golomb_analysis.h).
#include <datamunge/algorithms/golomb_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
graphics::RPlot golomb_length_plot(const std::vector<std::uint64_t>& values, const std::vector<int>& parameters) {
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_golomb_length_plot(b.c(), values.data(), values.size(), parameters.data(),
                                                        parameters.size()));
  }
  return p;
}
} // namespace datamunge::algorithms
