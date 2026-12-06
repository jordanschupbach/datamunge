#pragma once
/// @file shapefile_bridge.hpp
/// @brief Private C++ ownership conversions shared by the shapefile and layer readers.
#include <datamunge/gis/shapefile.h>
#include <datamunge/gis/shapefile.hpp>

/// @brief Copy native decoded shapefile storage into C++ public types.
namespace datamunge::gis::shapefile_detail {
/// @brief Copy a native geometry result into its independent C++ counterpart.
/// @param data Borrowed parsed geometry.
/// @return Owned C++ geometry.
ShapefileData copy_geometry(const datamunge_gis_ShapefileData& data);

/// @brief Copy a native attribute table into the C++ null-aware DataFrame.
/// @param table Borrowed parsed table.
/// @return Owned C++ DataFrame.
/// @throws std::invalid_argument If a column name is empty or duplicated.
dstruct::DataFrame copy_attributes(const datamunge_gis_DbfTable& table);
} // namespace datamunge::gis::shapefile_detail
