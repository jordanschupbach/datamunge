/** @file shapefile.h
 *  @brief ESRI shapefile readers: ".shp" geometry (Null, Point, PolyLine, Polygon, MultiPoint
 *         records) and ".dbf" attribute tables.
 *
 *  The readers keep the semantics of the C++ std::istream code they replace: a short read fails
 *  the stream (the missing bytes read as 0), and every later read of a failed stream reads 0;
 *  seeks past the end are allowed and the next read fails. Each file is read into memory once.
 *  Paths are NUL-terminated; a trailing ".shp" / ".dbf" (any case) is optional.
 *
 *  C++: datamunge/gis/shapefile.hpp (read_shp, read_dbf) wraps this API.
 */
#ifndef DATAMUNGE_GIS_SHAPEFILE_H
#define DATAMUNGE_GIS_SHAPEFILE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/bounding_box.h>
#include <datamunge/geometry/point2d.h>
#include <datamunge/gis/shape.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One non-null ".shp" record (C++ gis::Shape). */
typedef struct datamunge_gis_ShapefileShape {
  int type;                             /**< A datamunge_gis_ShapeType. */
  datamunge_geometry_Point2D* points;   /**< Point/MultiPoint coordinates (point_count). */
  size_t point_count;                   /**< Number of points. */
  datamunge_geometry_Point2D* part_points; /**< PolyLine/Polygon parts, concatenated. */
  size_t* part_sizes;                   /**< Points in each part (part_count). */
  size_t part_count;                    /**< Number of parts. */
  datamunge_geometry_BoundingBox bounds; /**< Box of all points and part points (zero when none). */
} datamunge_gis_ShapefileShape;

/** @brief The parsed contents of a ".shp" file (C++ ShapefileData). */
typedef struct datamunge_gis_ShapefileData {
  int shape_type;                        /**< Layer datamunge_gis_ShapeType from the header. */
  datamunge_gis_ShapefileShape* shapes;  /**< Non-null records in file order. */
  size_t shape_count;                    /**< Their number. */
  datamunge_geometry_BoundingBox bounds; /**< Header bounds (xmin, ymin, xmax, ymax). */
} datamunge_gis_ShapefileData;

/** @brief One ".dbf" column. */
typedef struct datamunge_gis_DbfColumn {
  char* name;           /**< Trimmed field name (NUL-terminated; may contain NUL bytes). */
  size_t name_size;     /**< Name length in bytes. */
  int numeric;          /**< Nonzero for 'N'/'F' fields (numbers), else text (strings). */
  double* numbers;      /**< Numeric values (rows), 0 where null. */
  unsigned char* valid; /**< Nonzero where the value is present (rows). */
  char** strings;       /**< Text values (rows), right- and left-trimmed, NULL where null. */
  size_t* string_sizes; /**< Text lengths (rows). */
} datamunge_gis_DbfColumn;

/** @brief A ".dbf" table: one row per record (deleted records included). */
typedef struct datamunge_gis_DbfTable {
  datamunge_gis_DbfColumn* columns; /**< Columns in descriptor order. */
  size_t column_count;              /**< Number of columns. */
  size_t rows;                      /**< Number of records read. */
} datamunge_gis_DbfTable;

/** @brief Releases @p data's arrays and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_gis_ShapefileData_free(datamunge_gis_ShapefileData* data);

/** @brief Releases @p table's arrays and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_gis_DbfTable_free(datamunge_gis_DbfTable* table);

/** @brief Reads the geometry of "<path without .shp>.shp"; Null records are skipped.
 *  @param path File path.  @param out Receives the data (release with _free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("read_shp: cannot open '<file>' for reading",
 *          "read_shp: not a shapefile (bad file code) in '<file>'", "read_shp: unexpected end of
 *          file in '<file>'", "read_shp: unsupported shape type code <n> in '<file>' (only
 *          Point/PolyLine/Polygon/MultiPoint are supported -- Z/M variants and MultiPatch are
 *          not)", "read_shp: unsupported shape type code <n> on a record in '<file>'", "read_shp:
 *          malformed part index"); DATAMUNGE_LENGTH_ERROR for a negative point count
 *          ("vector::reserve") or part count ("cannot create std::vector larger than
 *          max_size()"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_gis_read_shp(const char* path, datamunge_gis_ShapefileData* out);

/** @brief Reads the attribute table of "<path without .dbf>.dbf". Numeric fields parse with
 *         strtod (blank, unparsable or out-of-range values are null); other fields are text,
 *         empty after trimming means null.
 *  @param path File path.  @param out Receives the table (release with _free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR ("read_dbf: cannot open '<file>' for reading",
 *          "read_dbf: unexpected end of file in '<file>'"); DATAMUNGE_LENGTH_ERROR ("cannot create
 *          std::vector larger than max_size()" for a zero record size with records present);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_gis_read_dbf(const char* path, datamunge_gis_DbfTable* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GIS_SHAPEFILE_H */
