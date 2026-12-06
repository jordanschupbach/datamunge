/// @file shapefile.cpp
/// @brief Shapefile readers (wrappers over datamunge/gis/shapefile.h).
#include "shapefile_bridge.hpp"

#include <datamunge/base/bridge.hpp>

#include <optional>
#include <utility>

namespace datamunge::gis {

/// @brief Local guards and conversion of native geometry bounds.
namespace {

/// @brief Releases a C shapefile on scope exit.
struct ShpGuard {
  datamunge_gis_ShapefileData* data; ///< The owned data.

  /// @brief Release the owned native geometry.
  ~ShpGuard() { datamunge_gis_ShapefileData_free(data); }
};

/// @brief Releases a C attribute table on scope exit.
struct DbfGuard {
  datamunge_gis_DbfTable* table; ///< The owned table.

  /// @brief Release the owned native attribute table.
  ~DbfGuard() { datamunge_gis_DbfTable_free(table); }
};

/// @brief The C++ box of a C box.
BoundingBox box_of(const datamunge_geometry_BoundingBox& b) { return BoundingBox{{b.min.x, b.min.y}, {b.max.x, b.max.y}}; }

} // namespace

ShapefileData shapefile_detail::copy_geometry(const datamunge_gis_ShapefileData& c) {
  ShapefileData data;
  data.shape_type = static_cast<ShapeType>(c.shape_type);
  data.bounds = box_of(c.bounds);
  data.shapes.reserve(c.shape_count);
  for (std::size_t i = 0; i < c.shape_count; ++i) {
    const auto& s = c.shapes[i];
    Shape shape;
    shape.type = static_cast<ShapeType>(s.type);
    shape.points.reserve(s.point_count);
    for (std::size_t p = 0; p < s.point_count; ++p) shape.points.push_back({s.points[p].x, s.points[p].y});
    shape.parts.resize(s.part_count);
    std::size_t offset = 0;
    for (std::size_t part = 0; part < s.part_count; ++part) {
      auto& out = shape.parts[part];
      out.reserve(s.part_sizes[part]);
      for (std::size_t p = 0; p < s.part_sizes[part]; ++p)
        out.push_back({s.part_points[offset + p].x, s.part_points[offset + p].y});
      offset += s.part_sizes[part];
    }
    shape.bounds = box_of(s.bounds);
    data.shapes.push_back(std::move(shape));
  }
  return data;
}

dstruct::DataFrame shapefile_detail::copy_attributes(const datamunge_gis_DbfTable& c) {
  dstruct::DataFrame attributes;
  for (std::size_t i = 0; i < c.column_count; ++i) {
    const auto& col = c.columns[i];
    std::string name(col.name, col.name_size);
    if (col.numeric) {
      std::vector<std::optional<double>> values;
      values.reserve(c.rows);
      for (std::size_t r = 0; r < c.rows; ++r)
        values.push_back(col.valid[r] ? std::optional<double>(col.numbers[r]) : std::nullopt);
      attributes.add_column(name, std::move(values));
    } else {
      std::vector<std::optional<std::string>> values;
      values.reserve(c.rows);
      for (std::size_t r = 0; r < c.rows; ++r)
        values.push_back(col.strings[r] ? std::optional<std::string>(std::string(col.strings[r], col.string_sizes[r]))
                                        : std::nullopt);
      attributes.add_column(name, std::move(values));
    }
  }
  return attributes;
}

ShapefileData read_shp(const std::string& path) {
  datamunge_gis_ShapefileData c{};
  const ShpGuard guard{&c};
  base::check(datamunge_gis_read_shp(path.c_str(), &c));
  return shapefile_detail::copy_geometry(c);
}

dstruct::DataFrame read_dbf(const std::string& path) {
  datamunge_gis_DbfTable c{};
  const DbfGuard guard{&c};
  base::check(datamunge_gis_read_dbf(path.c_str(), &c));
  return shapefile_detail::copy_attributes(c);
}

} // namespace datamunge::gis
