/** @file shapefile_test.c
 *  @brief C tests for datamunge/gis/shapefile.h: hand-built .shp/.dbf files and errors. */
#include "../check.h"

#include <datamunge/gis/gis.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/** @brief A writable temporary path stem for @p name (no extension). */
static void temp_path(char* out, size_t size, const char* name) {
  const char* dir = getenv("TMPDIR");
  if (!dir) dir = getenv("TEMP");
  if (!dir) dir = "/tmp";
  snprintf(out, size, "%s/datamunge_c_%lu_%s", dir, (unsigned long)time(NULL), name);
}

/** @brief A growable byte buffer. */
typedef struct Bytes {
  unsigned char data[4096]; /**< Contents. */
  size_t size;              /**< Used bytes. */
} Bytes;

static void put(Bytes* b, const void* p, size_t n) {
  memcpy(b->data + b->size, p, n);
  b->size += n;
}
static void be32(Bytes* b, int32_t v) {
  const uint32_t u = (uint32_t)v;
  const unsigned char c[4] = {(unsigned char)(u >> 24), (unsigned char)(u >> 16), (unsigned char)(u >> 8), (unsigned char)u};
  put(b, c, 4);
}
static void le32(Bytes* b, int32_t v) {
  const uint32_t u = (uint32_t)v;
  const unsigned char c[4] = {(unsigned char)u, (unsigned char)(u >> 8), (unsigned char)(u >> 16), (unsigned char)(u >> 24)};
  put(b, c, 4);
}
static void le16(Bytes* b, int v) {
  const unsigned char c[2] = {(unsigned char)v, (unsigned char)(v >> 8)};
  put(b, c, 2);
}
static void f64(Bytes* b, double d) {
  uint64_t u;
  unsigned char c[8];
  memcpy(&u, &d, 8);
  for (int i = 0; i < 8; ++i) c[i] = (unsigned char)(u >> (8 * i));
  put(b, c, 8);
}
static void save(const char* path, const Bytes* b) {
  FILE* f = fopen(path, "wb");
  if (f) {
    fwrite(b->data, 1, b->size, f);
    fclose(f);
  }
}

/** @brief A .shp with a point, a null record and a two-part polygon. */
static void build_shp(Bytes* out, int32_t layer, int32_t bad_part_start) {
  Bytes body = {{0}, 0}, rec;
  /* Point (1.5, -2). */
  rec.size = 0;
  le32(&rec, 1);
  f64(&rec, 1.5);
  f64(&rec, -2);
  be32(&body, 1);
  be32(&body, (int32_t)rec.size / 2);
  put(&body, rec.data, rec.size);
  /* Null record (skipped). */
  rec.size = 0;
  le32(&rec, 0);
  be32(&body, 2);
  be32(&body, (int32_t)rec.size / 2);
  put(&body, rec.data, rec.size);
  /* Polygon: parts [0, 2) and [2, 5). */
  rec.size = 0;
  le32(&rec, 5);
  for (int i = 0; i < 4; ++i) f64(&rec, 99);
  le32(&rec, 2);
  le32(&rec, 5);
  le32(&rec, 0);
  le32(&rec, bad_part_start);
  for (int i = 0; i < 5; ++i) {
    f64(&rec, i);
    f64(&rec, 10 - i);
  }
  be32(&body, 3);
  be32(&body, (int32_t)rec.size / 2);
  put(&body, rec.data, rec.size);

  out->size = 0;
  be32(out, 9994);
  for (int i = 0; i < 5; ++i) be32(out, 0);
  be32(out, (int32_t)(100 + body.size) / 2);
  le32(out, 1000);
  le32(out, layer);
  f64(out, -1);
  f64(out, -2);
  f64(out, 3);
  f64(out, 4);
  for (int i = 0; i < 4; ++i) f64(out, 0);
  put(out, body.data, body.size);
}

/** @brief A .dbf with a numeric and a character field and three records. */
static void build_dbf(Bytes* out) {
  static const char* const rows[3][2] = {{" 12.5", "abc   "}, {"     ", "      "}, {"zz   ", "  x y "}};
  char name[11];
  out->size = 0;
  put(out, "\x03\x7c\x01\x01", 4);
  le32(out, 3);
  le16(out, 32 + 2 * 32 + 1);
  le16(out, 1 + 5 + 6);
  for (int i = 0; i < 20; ++i) put(out, "", 1);
  memset(name, 0, sizeof name);
  memcpy(name, "VALUE", 5);
  put(out, name, 11);
  put(out, "N\0\0\0\0", 5);
  put(out, "\x05", 1);
  for (int i = 0; i < 15; ++i) put(out, "", 1);
  memset(name, 0, sizeof name);
  memcpy(name, " LABEL", 6);
  put(out, name, 11);
  put(out, "C\0\0\0\0", 5);
  put(out, "\x06", 1);
  for (int i = 0; i < 15; ++i) put(out, "", 1);
  put(out, "\x0d", 1);
  for (int r = 0; r < 3; ++r) {
    put(out, r == 1 ? "*" : " ", 1);
    put(out, rows[r][0], 5);
    put(out, rows[r][1], 6);
  }
}

/** @brief Exercise native pairing, suffix handling, schema validation and error precedence. */
static void check_layer(const char* shp, const char* dbf, const char* upper) {
  Bytes b;
  datamunge_gis_ShapeLayer layer = {0};
  build_shp(&b, 5, 2);
  save(shp, &b);
  build_dbf(&b);
  save(dbf, &b);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(upper), &layer), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "shape count (2) does not match attribute row count (3)");
  CHECK_CONTAINS(datamunge_last_error(), upper);
  CHECK(!layer.geometry.shapes && !layer.attributes.columns);

  b.size -= 12; /* Remove the last complete row. */
  save(dbf, &b);
  CHECK_OK(datamunge_gis_ShapeLayer_read(datamunge_text_of(dbf), &layer));
  CHECK(layer.geometry.shape_count == 2 && layer.attributes.rows == 2);
  if (layer.geometry.shapes && layer.attributes.columns) {
    CHECK(layer.geometry.shapes[1].part_count == 2);
    CHECK(layer.attributes.columns[0].numbers[0] == 12.5 && !layer.attributes.columns[0].valid[1]);
    CHECK_STR(layer.attributes.columns[1].strings[0], "abc");
    CHECK(!layer.attributes.columns[1].strings[1]);
  }
  datamunge_gis_ShapeLayer_free(&layer);
  CHECK(!layer.geometry.shapes && !layer.attributes.columns);

  build_dbf(&b);
  memcpy(b.data + 64, b.data + 32, 11); /* Duplicate field name precedes row-count mismatch. */
  save(dbf, &b);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(dbf), &layer), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DataFrame::add_column duplicate column: VALUE");
  memset(b.data + 64, 0, 11);
  save(dbf, &b);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(dbf), &layer), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DataFrame column names must be non-empty");

  b.data[4] = 1; /* One record with only its deletion marker, and no fields. */
  b.data[8] = 33;
  b.data[10] = 1;
  b.data[32] = 13;
  b.data[33] = ' ';
  b.size = 34;
  save(dbf, &b);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(dbf), &layer), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "attribute row count (0)");
  build_shp(&b, 5, 2);
  memset(b.data + 24, 0, 4);
  b.data[27] = 50; /* File length in 16-bit words. */
  b.size = 100; /* Geometry header without records. */
  save(shp, &b);
  CHECK_OK(datamunge_gis_ShapeLayer_read(datamunge_text_of(upper), &layer));
  CHECK(layer.geometry.shape_count == 0 && layer.attributes.rows == 0 &&
        layer.attributes.column_count == 0);
  datamunge_gis_ShapeLayer_free(&layer);
  remove(dbf);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(upper), &layer), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "read_dbf: cannot open");
  CHECK(!layer.geometry.shapes && !layer.attributes.columns);
  remove(shp);
  CHECK_STATUS(datamunge_gis_ShapeLayer_read(datamunge_text_of(dbf), &layer), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "read_shp: cannot open");
  datamunge_gis_ShapeLayer_free(&layer);
}

int main(void) {
  char stem[400], shp[420], dbf[420], upper[420], msg[700];
  Bytes b;
  datamunge_gis_ShapefileData data;
  datamunge_gis_DbfTable table;
  temp_path(stem, sizeof stem, "shapefile_test");
  snprintf(shp, sizeof shp, "%s.shp", stem);
  snprintf(dbf, sizeof dbf, "%s.dbf", stem);
  snprintf(upper, sizeof upper, "%s.SHP", stem);

  build_shp(&b, 5, 2);
  save(shp, &b);
  CHECK_OK(datamunge_gis_read_shp(stem, &data));
  CHECK(data.shape_type == DATAMUNGE_GIS_SHAPE_POLYGON);
  CHECK(data.bounds.min.x == -1 && data.bounds.min.y == -2 && data.bounds.max.x == 3 && data.bounds.max.y == 4);
  CHECK(data.shape_count == 2);
  CHECK(data.shapes[0].type == DATAMUNGE_GIS_SHAPE_POINT && data.shapes[0].point_count == 1);
  CHECK(data.shapes[0].points[0].x == 1.5 && data.shapes[0].points[0].y == -2);
  CHECK(data.shapes[0].bounds.min.x == 1.5 && data.shapes[0].bounds.max.y == -2);
  CHECK(data.shapes[1].type == DATAMUNGE_GIS_SHAPE_POLYGON && data.shapes[1].part_count == 2);
  CHECK(data.shapes[1].part_sizes[0] == 2 && data.shapes[1].part_sizes[1] == 3);
  CHECK(data.shapes[1].part_points[4].x == 4 && data.shapes[1].part_points[4].y == 6);
  CHECK(data.shapes[1].bounds.min.x == 0 && data.shapes[1].bounds.max.x == 4 && data.shapes[1].bounds.min.y == 6 &&
        data.shapes[1].bounds.max.y == 10);
  datamunge_gis_ShapefileData_free(&data);
  CHECK(data.shapes == NULL && data.shape_count == 0);
  datamunge_gis_ShapefileData_free(NULL);
  /* The extension is optional and matched case-insensitively. */
  CHECK_OK(datamunge_gis_read_shp(upper, &data));
  CHECK(data.shape_count == 2);
  datamunge_gis_ShapefileData_free(&data);

  /* Errors. */
  build_shp(&b, 5, 7);
  save(shp, &b);
  CHECK_STATUS(datamunge_gis_read_shp(shp, &data), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "read_shp: malformed part index");
  build_shp(&b, 5, -1);
  save(shp, &b);
  CHECK_STATUS(datamunge_gis_read_shp(shp, &data), DATAMUNGE_RUNTIME_ERROR);
  build_shp(&b, 15, 2);
  save(shp, &b);
  CHECK_STATUS(datamunge_gis_read_shp(shp, &data), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg,
           "read_shp: unsupported shape type code 15 in '%s' (only Point/PolyLine/Polygon/MultiPoint are supported -- "
           "Z/M variants and MultiPatch are not)",
           shp);
  CHECK_STR(datamunge_last_error(), msg);
  build_shp(&b, 5, 2);
  b.size = 150;
  save(shp, &b);
  CHECK_STATUS(datamunge_gis_read_shp(shp, &data), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_shp: unexpected end of file in '%s'", shp);
  CHECK_STR(datamunge_last_error(), msg);
  b.data[3] = 1;
  save(shp, &b);
  CHECK_STATUS(datamunge_gis_read_shp(shp, &data), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_shp: not a shapefile (bad file code) in '%s'", shp);
  CHECK_STR(datamunge_last_error(), msg);
  remove(shp);
  CHECK_STATUS(datamunge_gis_read_shp(stem, &data), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_shp: cannot open '%s' for reading", shp);
  CHECK_STR(datamunge_last_error(), msg);

  /* Attribute table. */
  build_dbf(&b);
  save(dbf, &b);
  CHECK_OK(datamunge_gis_read_dbf(dbf, &table));
  CHECK(table.rows == 3 && table.column_count == 2);
  CHECK_STR(table.columns[0].name, "VALUE");
  CHECK_STR(table.columns[1].name, "LABEL");
  CHECK(table.columns[0].numeric && !table.columns[1].numeric);
  CHECK(table.columns[0].valid[0] && table.columns[0].numbers[0] == 12.5);
  CHECK(!table.columns[0].valid[1] && !table.columns[0].valid[2]);
  CHECK_STR(table.columns[1].strings[0], "abc");
  CHECK(table.columns[1].strings[1] == NULL);
  CHECK_STR(table.columns[1].strings[2], "x y");
  CHECK(table.columns[1].string_sizes[2] == 3);
  datamunge_gis_DbfTable_free(&table);
  CHECK(table.columns == NULL && table.rows == 0);
  datamunge_gis_DbfTable_free(NULL);
  /* A truncated record fails; a missing record is tolerated. */
  b.size -= 6;
  save(dbf, &b);
  CHECK_STATUS(datamunge_gis_read_dbf(stem, &table), DATAMUNGE_RUNTIME_ERROR);
  snprintf(msg, sizeof msg, "read_dbf: unexpected end of file in '%s'", dbf);
  CHECK_STR(datamunge_last_error(), msg);
  b.size -= 6;
  save(dbf, &b);
  CHECK_OK(datamunge_gis_read_dbf(stem, &table));
  CHECK(table.rows == 2);
  datamunge_gis_DbfTable_free(&table);
  remove(dbf);
  CHECK_STATUS(datamunge_gis_read_dbf(stem, &table), DATAMUNGE_RUNTIME_ERROR);
  check_layer(shp, dbf, upper);
  return check_finish();
}
