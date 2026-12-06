/// @file closest_pair.cpp
/// @brief C++ wrappers for the native checked pair scan and rectangle generator.
#include <datamunge/geometry/closest_pair.hpp>
#include <memory>

namespace datamunge::geometry {
/// @brief Convert native results to the existing C++ coordinate and trace types.
namespace {
/// @brief Copy the native selection into the original C++ result type.
/// @param value Borrowed indexed result.
/// @return Independent coordinate copies, indices and widened distance.
ClosestPairSelection selection(const datamunge_geometry_ClosestPairSelection& value) {
  return {value.first, value.second, {value.a.x, value.a.y}, {value.b.x, value.b.y}, value.distance};
}
} // namespace

ClosestPairSelection closest_pair_indexed(const std::vector<Point2D>& points, ClosestPairOptions options) {
  const datamunge_geometry_ClosestPairOptions limits{options.max_pair_visits, options.max_improvements};
  datamunge_geometry_ClosestPairSelection result{};
  base::check(datamunge_geometry_closest_pair_indexed(closest_pair_detail::borrow(points), &limits, &result));
  return selection(result);
}

ClosestPairTrace closest_pair_trace(const std::vector<Point2D>& points, ClosestPairOptions options) {
  const datamunge_geometry_ClosestPairOptions limits{options.max_pair_visits, options.max_improvements};
  datamunge_geometry_ClosestPairTrace trace{};
  const std::unique_ptr<datamunge_geometry_ClosestPairTrace, decltype(&datamunge_geometry_ClosestPairTrace_free)>
      release(&trace, datamunge_geometry_ClosestPairTrace_free);
  base::check(datamunge_geometry_closest_pair_trace(closest_pair_detail::borrow(points), &limits, &trace));
  const auto& work = trace.work;
  ClosestPairTrace result{selection(trace.result), {},
      {work.validated_points, work.pair_visits, work.distance_evaluations, work.improvements, work.ties,
       work.zero_pairs}};
  result.improvements.reserve(work.improvements);
  for (std::size_t i = 0; i < work.improvements; ++i) {
    const auto& item = trace.improvements[i];
    result.improvements.push_back({item.comparison, item.first, item.second, item.distance});
  }
  return result;
}

std::vector<Point2D> uniform_rectangle_points(
    std::size_t count, std::uint32_t seed, double x_min, double x_max, double y_min, double y_max) {
  datamunge_geometry_Point2D* samples = nullptr;
  const auto status = datamunge_geometry_uniform_rectangle_points(count, seed, x_min, x_max, y_min, y_max, &samples);
  std::vector<Point2D> result;
  if (status == DATAMUNGE_LENGTH_ERROR && count > result.max_size()) result.reserve(count);
  base::check(status);
  base::CBuffer<datamunge_geometry_Point2D> owned(samples);
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i) result.push_back({samples[i].x, samples[i].y});
  return result;
}
} // namespace datamunge::geometry
