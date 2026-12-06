/// @file icp_analysis.cpp
/// @brief C++ ownership adapters for native ICP fixtures, checked transforms and graphics.
#include <datamunge/geometry/icp_analysis.h>
#include <datamunge/geometry/icp_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::geometry {
/// @brief Adapt coordinate layouts for native ICP analysis.
namespace {
/// @brief Copy C++ coordinates into native point records.
std::vector<datamunge_geometry_Point2D> c_points(const std::vector<Point2D>& input) {
  std::vector<datamunge_geometry_Point2D> out;
  out.reserve(input.size());
  for (const auto& p : input) out.push_back({p.x, p.y});
  return out;
}

/// @brief Copy native point records into the existing C++ point type.
std::vector<Point2D> cpp_points(const datamunge_geometry_Point2D* input, std::size_t count) {
  std::vector<Point2D> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) out.push_back({input[i].x, input[i].y});
  return out;
}
} // namespace

std::vector<Point2D> icp_example_source() {
  datamunge_geometry_Point2D points[DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS];
  datamunge_geometry_icp_example_source(points);
  return cpp_points(points, DATAMUNGE_GEOMETRY_ICP_EXAMPLE_POINTS);
}

std::vector<Point2D> icp_transform_points(const std::vector<Point2D>& points, double angle, Point2D translation) {
  const auto input = c_points(points);
  datamunge_geometry_Point2D* output = nullptr;
  base::check(datamunge_geometry_icp_transform_points(
      input.data(), input.size(), angle, {translation.x, translation.y}, &output));
  base::CBuffer<datamunge_geometry_Point2D> owned(output);
  return cpp_points(output, input.size());
}

graphics::RPlot icp_alignment_plot(
    const std::vector<Point2D>& source, const std::vector<Point2D>& target, const IcpRun& run) {
  const auto c_source = c_points(source);
  const auto c_target = c_points(target);
  auto c_aligned = c_points(run.aligned);
  datamunge_geometry_IcpRun actual{};
  actual.aligned = c_aligned.data();
  actual.aligned_count = c_aligned.size();
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_geometry_icp_alignment_plot(
        builder.c(), c_source.data(), c_source.size(), c_target.data(), c_target.size(), &actual));
  }
  return plot;
}

graphics::Diagram icp_step_diagram(const IcpTrace& trace, std::size_t step, std::size_t max_points) {
  datamunge_geometry_IcpStepView view{};
  const auto* selected = step < trace.steps.size() ? &view : nullptr;
  if (selected) {
    const auto& s = trace.steps[step];
    view = {s.target_indices.data(), trace.source.size(), trace.target.size(), s.before.size(),
        s.after.size(), s.target_indices.size(), s.pre_rmse, s.post_fixed_rmse, s.post_nearest_rmse,
        s.incremental_angle, {s.incremental_translation.x, s.incremental_translation.y}};
  }
  datamunge_plot_Diagram* output = nullptr;
  base::check(datamunge_geometry_icp_step_diagram(selected, max_points, &output));
  return graphics::DiagramAccess::adopt(output);
}
} // namespace datamunge::geometry
