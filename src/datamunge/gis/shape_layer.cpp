/// @file shape_layer.cpp
/// @brief C++ API over the C shapefile layer helpers (datamunge/gis/shape_layer.h).
#include <datamunge/gis/shape_layer.h>
#include <datamunge/gis/shape_layer.hpp>

#include "../plot/detail/builder.hpp"
#include "shapefile_bridge.hpp"
#include <datamunge/base/bridge.hpp>

#include <memory>
#include <stdexcept>
#include <type_traits>

namespace datamunge::gis {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);

ShapeLayer ShapeLayer::read(const std::string& path) {
  datamunge_gis_ShapeLayer native{};
  const std::unique_ptr<datamunge_gis_ShapeLayer, decltype(&datamunge_gis_ShapeLayer_free)>
      release(&native, datamunge_gis_ShapeLayer_free);
  base::check(datamunge_gis_ShapeLayer_read(base::text(path), &native));
  auto geometry = shapefile_detail::copy_geometry(native.geometry);
  auto attributes = shapefile_detail::copy_attributes(native.attributes);
  return ShapeLayer(std::move(geometry.shapes), geometry.shape_type, geometry.bounds, std::move(attributes));
}

const Shape& ShapeLayer::shape(const std::size_t index) const {
  if (index >= shapes_.size()) {
    throw std::out_of_range("ShapeLayer::shape index out of range");
  }
  return shapes_[index];
}

graphics::RPlot ShapeLayer::plot(const graphics::RGB fill_color, const graphics::RGB border_color, const std::size_t width,
                                 const std::size_t height) const {
  // Borrowed C records: points and parts point into the shapes; part sizes are pooled here.
  std::vector<std::size_t> sizes;
  std::vector<std::vector<datamunge_geometry_Point2D>> joined(shapes_.size());
  std::vector<datamunge_gis_ShapefileShape> records(shapes_.size());
  std::size_t total_parts = 0;
  for (const auto& s : shapes_)
    total_parts += s.parts.size();
  sizes.reserve(total_parts);
  for (std::size_t i = 0; i < shapes_.size(); ++i) {
    const auto& s = shapes_[i];
    auto&       r = records[i];
    r.type        = static_cast<int>(s.type);
    r.points      = const_cast<datamunge_geometry_Point2D*>(
        reinterpret_cast<const datamunge_geometry_Point2D*>(s.points.data()));
    r.point_count = s.points.size();
    r.part_sizes  = sizes.data() + sizes.size();
    r.part_count  = s.parts.size();
    for (const auto& part : s.parts) {
      sizes.push_back(part.size());
      for (const auto& q : part)
        joined[i].push_back({q.x, q.y});
    }
    r.part_points = joined[i].data();
    r.bounds      = {{s.bounds.min.x, s.bounds.min.y}, {s.bounds.max.x, s.bounds.max.y}};
  }
  const datamunge_geometry_BoundingBox box{{bounds_.min.x, bounds_.min.y}, {bounds_.max.x, bounds_.max.y}};
  auto canvas = graphics::RPlot::create();
  {
    graphics::detail::Builder b(canvas);
    base::check(datamunge_gis_ShapeLayer_plot(b.c(), records.data(), records.size(), box,
                                              {fill_color.r, fill_color.g, fill_color.b, fill_color.alpha},
                                              {border_color.r, border_color.g, border_color.b, border_color.alpha},
                                              width, height));
  }
  return canvas;
}

} // namespace datamunge::gis
