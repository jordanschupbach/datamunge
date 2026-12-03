/// @file kabsch_analysis.cpp
/// @brief Kabsch xy projection plot (wrapper over datamunge/algorithms/kabsch_analysis.h).
#include <datamunge/algorithms/kabsch_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
static_assert(sizeof(Point3) == 3 * sizeof(double));
graphics::RPlot kabsch_xy_plot(const KabschAnalysis& a, std::size_t max_pairs) {
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_kabsch_xy_plot(
        b.c(), a.source.empty() ? nullptr : a.source.data()->data(), a.source.size(),
        a.target.empty() ? nullptr : a.target.data()->data(), a.target.size(),
        a.aligned.empty() ? nullptr : a.aligned.data()->data(), a.aligned.size(), max_pairs));
  }
  return p;
}
} // namespace datamunge::algorithms
