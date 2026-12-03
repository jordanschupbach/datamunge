/** @file shapefile.c
 *  @brief ".shp" and ".dbf" readers (see shapefile.h).
 *
 *  A small in-memory stream reproduces the std::istream state machine of the C++ original:
 *  separate eof and fail flags, reads/peeks of a non-good stream fail, seekg clears eof and
 *  does nothing on a failed stream, tellg of a non-good stream is -1. */
#include <datamunge/gis/shapefile.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <ctype.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/** @brief In-memory input stream with std::istream flags. */
typedef struct ShpStream {
  unsigned char* data; /**< File contents. */
  int64_t size;        /**< Number of bytes. */
  int64_t pos;         /**< Read position (may be past the end after a seek). */
  int eof;             /**< eofbit. */
  int fail;            /**< failbit. */
} ShpStream;

/** @brief Whether the stream is good (neither eof nor fail). */
static int stream_good(const ShpStream* in) { return !in->eof && !in->fail; }

/** @brief Reads @p n bytes; on a short read the missing bytes are 0 and the stream fails. */
static void stream_read(ShpStream* in, unsigned char* b, size_t n) {
  int64_t avail;
  memset(b, 0, n);
  if (!stream_good(in)) {
    in->fail = 1;
    return;
  }
  avail = in->size - in->pos;
  if (avail < 0) avail = 0;
  if ((uint64_t)avail >= n) {
    if (n) memcpy(b, in->data + in->pos, n);
    in->pos += (int64_t)n;
    return;
  }
  if (avail) memcpy(b, in->data + in->pos, (size_t)avail);
  in->pos += avail;
  in->eof = 1;
  in->fail = 1;
}

/** @brief std::istream::peek: the next byte, or -1 (EOF). */
static int stream_peek(ShpStream* in) {
  if (!stream_good(in)) {
    in->fail = 1;
    return -1;
  }
  if (in->pos >= in->size) {
    in->eof = 1;
    return -1;
  }
  return in->data[in->pos];
}

/** @brief std::istream::tellg: the position, or -1 for a non-good stream (which then fails). */
static int64_t stream_tell(ShpStream* in) {
  if (!stream_good(in)) {
    in->fail = 1;
    return -1;
  }
  return in->pos;
}

/** @brief std::istream::seekg to an absolute position (clears eof first). */
static void stream_seek(ShpStream* in, int64_t target) {
  in->eof = 0;
  if (in->fail) return;
  if (target < 0) {
    in->fail = 1;
    return;
  }
  in->pos = target;
}

/** @brief Little-endian unsigned 32-bit word. */
static uint32_t read_u32le(ShpStream* in) {
  unsigned char b[4];
  stream_read(in, b, 4);
  return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

/** @brief Little-endian signed 32-bit word. */
static int32_t read_i32le(ShpStream* in) { return (int32_t)read_u32le(in); }

/** @brief Big-endian signed 32-bit word. */
static int32_t read_i32be(ShpStream* in) {
  unsigned char b[4];
  stream_read(in, b, 4);
  return (int32_t)(((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | (uint32_t)b[3]);
}

/** @brief Little-endian IEEE double. */
static double read_f64le(ShpStream* in) {
  unsigned char b[8];
  uint64_t bits = 0;
  double value;
  stream_read(in, b, 8);
  for (int i = 7; i >= 0; --i) bits = (bits << 8) | b[i];
  memcpy(&value, &bits, sizeof value);
  return value;
}

/** @brief "<path without extension><extension>" (extension matched case-insensitively). */
static char* full_path_of(const char* path, const char* extension) {
  const size_t n = strlen(path), e = strlen(extension);
  size_t base = n;
  char* out;
  if (n >= e) {
    int same = 1;
    for (size_t i = 0; i < e; ++i)
      if (tolower((unsigned char)path[n - e + i]) != (unsigned char)extension[i]) same = 0;
    if (same) base = n - e;
  }
  out = (char*)datamunge_alloc(base + e + 1);
  if (!out) return NULL;
  memcpy(out, path, base);
  memcpy(out + base, extension, e + 1);
  return out;
}

/** @brief Loads the whole file; 0 when it cannot be opened or read. */
static int load_file(const char* path, ShpStream* in) {
  FILE* f = fopen(path, "rb");
  size_t cap = 0, size = 0;
  unsigned char* data = NULL;
  memset(in, 0, sizeof *in);
  if (!f) return 0;
  for (;;) {
    size_t got;
    if (size == cap) {
      const size_t next = cap ? cap * 2 : 65536;
      unsigned char* grown = (unsigned char*)datamunge_realloc(data, next);
      if (!grown) {
        datamunge_free(data);
        fclose(f);
        return -1;
      }
      data = grown;
      cap = next;
    }
    got = fread(data + size, 1, cap - size, f);
    size += got;
    if (got == 0) break;
  }
  fclose(f);
  in->data = data;
  in->size = (int64_t)size;
  return 1;
}

/** @brief The trimmed range of (s, n) without leading/trailing ' ', '\t', '\r', '\n', '\0'. */
static void trim_range(const char* s, size_t n, size_t* begin, size_t* length) {
  size_t b = 0, e = n;
  while (b < n && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n' || s[b] == '\0')) ++b;
  while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n' || s[e - 1] == '\0'))
    --e;
  *begin = b;
  *length = e - b;
}

/** @brief Copies (s, n) into a new NUL-terminated string. */
static char* dup_bytes(const char* s, size_t n) {
  char* out = (char*)datamunge_alloc(n + 1);
  if (!out) return NULL;
  if (n) memcpy(out, s, n);
  out[n] = '\0';
  return out;
}

void datamunge_gis_ShapefileData_free(datamunge_gis_ShapefileData* data) {
  if (!data) return;
  for (size_t i = 0; i < data->shape_count; ++i) {
    datamunge_free(data->shapes[i].points);
    datamunge_free(data->shapes[i].part_points);
    datamunge_free(data->shapes[i].part_sizes);
  }
  datamunge_free(data->shapes);
  memset(data, 0, sizeof *data);
}

/** @brief Maps a record/header shape code to a supported type; 0 when unsupported. */
static int supported_type(int32_t code, int* type) {
  switch (code) {
    case 0: *type = DATAMUNGE_GIS_SHAPE_NULL; return 1;
    case 1: *type = DATAMUNGE_GIS_SHAPE_POINT; return 1;
    case 3: *type = DATAMUNGE_GIS_SHAPE_POLYLINE; return 1;
    case 5: *type = DATAMUNGE_GIS_SHAPE_POLYGON; return 1;
    case 8: *type = DATAMUNGE_GIS_SHAPE_MULTIPOINT; return 1;
    default: return 0;
  }
}

/** @brief The error of a failed stream. */
static datamunge_status end_of_file(const char* context, const char* path) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: unexpected end of file in '%s'", context, path);
}

/** @brief Reads @p count points. Points are stored only while the stream is good (the rest
 *         would read as zeros); *stored receives how many were kept. */
static datamunge_status read_points(ShpStream* in, int32_t count, datamunge_geometry_Point2D** points,
                                    size_t* stored) {
  size_t cap, kept = 0;
  *points = NULL;
  *stored = 0;
  if (count < 0) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  {
    /* Only points with 16 readable bytes are kept, so the allocation never exceeds the file. */
    const int64_t avail = stream_good(in) && in->size > in->pos ? (in->size - in->pos) / 16 : 0;
    cap = (size_t)((int64_t)count < avail ? (int64_t)count : avail);
  }
  *points = (datamunge_geometry_Point2D*)datamunge_alloc((cap ? cap : 1) * sizeof **points);
  if (!*points) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
  for (int32_t i = 0; i < count; ++i) {
    double x, y;
    if (!stream_good(in)) {
      in->fail = 1;
      break; /* every remaining read fails */
    }
    x = read_f64le(in);
    y = read_f64le(in);
    if (stream_good(in) && kept < cap) {
      (*points)[kept].x = x;
      (*points)[kept].y = y;
      ++kept;
    } else if (!stream_good(in)) {
      /* The point straddling the end keeps its partial bytes in the C++ vector; it is never
       * observable because the record then fails with an end-of-file error. */
      break;
    }
  }
  *stored = kept;
  return DATAMUNGE_OK;
}

/** @brief Reads PolyLine/Polygon parts into @p shape. */
static datamunge_status read_parts(ShpStream* in, int32_t num_parts, int32_t num_points,
                                   datamunge_gis_ShapefileShape* shape) {
  int32_t* starts = NULL;
  size_t starts_read = 0, stored = 0, total = 0, filled = 0;
  datamunge_geometry_Point2D* all = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (num_parts < 0) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  {
    const int64_t avail = stream_good(in) && in->size > in->pos ? (in->size - in->pos) / 4 : 0;
    const size_t cap = (size_t)((int64_t)num_parts < avail ? (int64_t)num_parts : avail);
    starts = (int32_t*)datamunge_alloc((cap + 1) * sizeof *starts); /* + a partial last word */
    if (!starts) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
    for (int32_t p = 0; p < num_parts; ++p) {
      int32_t v;
      if (!stream_good(in)) {
        in->fail = 1;
        break; /* the remaining starts read as 0 */
      }
      v = read_i32le(in);
      starts[starts_read++] = v; /* a partial word keeps its bytes, zero-padded */
      if (!stream_good(in)) break;
    }
  }
  st = read_points(in, num_points, &all, &stored);
  if (st != DATAMUNGE_OK) goto done;
  /* Part ranges; starts past starts_read are 0. all_points has num_points elements. */
  {
    const size_t size = (size_t)num_points;
    for (int32_t part = 0; part < num_parts; ++part) {
      const size_t i = (size_t)part;
      const int32_t s0 = i < starts_read ? starts[i] : 0;
      const size_t begin = (size_t)s0;
      size_t end;
      if (part + 1 < num_parts) {
        const int32_t s1 = i + 1 < starts_read ? starts[i + 1] : 0;
        end = (size_t)s1;
      } else {
        end = size;
      }
      if (begin > size || end > size || begin > end) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_shp: malformed part index");
        goto done;
      }
      total += end - begin;
      if (i > starts_read + 1 && part + 1 < num_parts) {
        /* All later parts are [0, 0) until the last one, [0, num_points): both valid. */
        total += size;
        break;
      }
    }
  }
  /* A failed stream ends the record with an error, so the parts are only built when good. */
  if (!stream_good(in)) goto done;
  shape->part_count = (size_t)num_parts;
  shape->part_sizes = (size_t*)datamunge_alloc(((size_t)num_parts ? (size_t)num_parts : 1) * sizeof(size_t));
  shape->part_points = (datamunge_geometry_Point2D*)datamunge_alloc((total ? total : 1) * sizeof *all);
  if (!shape->part_sizes || !shape->part_points) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
    goto done;
  }
  for (int32_t part = 0; part < num_parts; ++part) {
    const size_t i = (size_t)part;
    const size_t begin = (size_t)starts[i];
    const size_t end = part + 1 < num_parts ? (size_t)starts[i + 1] : (size_t)num_points;
    shape->part_sizes[i] = end - begin;
    if (end > begin) memcpy(shape->part_points + filled, all + begin, (end - begin) * sizeof *all);
    filled += end - begin;
  }
done:
  datamunge_free(starts);
  datamunge_free(all);
  return st;
}

/** @brief Box of a shape's points and part points (zero box when it has none). */
static datamunge_status shape_bounds(datamunge_gis_ShapefileShape* shape) {
  size_t total = shape->point_count;
  datamunge_geometry_Point2D* all;
  datamunge_status st;
  for (size_t i = 0; i < shape->part_count; ++i) total += shape->part_sizes[i];
  memset(&shape->bounds, 0, sizeof shape->bounds);
  if (total == 0) return DATAMUNGE_OK;
  all = (datamunge_geometry_Point2D*)datamunge_alloc(total * sizeof *all);
  if (!all) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
  if (shape->point_count) memcpy(all, shape->points, shape->point_count * sizeof *all);
  if (total > shape->point_count)
    memcpy(all + shape->point_count, shape->part_points, (total - shape->point_count) * sizeof *all);
  st = datamunge_geometry_bounding_box(all, total, &shape->bounds);
  datamunge_free(all);
  return st;
}

datamunge_status datamunge_gis_read_shp(const char* path, datamunge_gis_ShapefileData* out) {
  datamunge_gis_ShapefileData data;
  ShpStream in;
  char* full = full_path_of(path, ".shp");
  size_t cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  int loaded, layer_type = 0;
  int32_t file_code, file_length_words, header_shape_type;
  double xmin, ymin, xmax, ymax;
  int64_t file_length_bytes;
  memset(out, 0, sizeof *out);
  memset(&data, 0, sizeof data);
  if (!full) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
  loaded = load_file(full, &in);
  if (loaded < 0) {
    datamunge_free(full);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
  }
  if (!loaded) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_shp: cannot open '%s' for reading", full);
    datamunge_free(full);
    return st;
  }

  file_code = read_i32be(&in);
  if (file_code != 9994) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_shp: not a shapefile (bad file code) in '%s'", full);
    goto done;
  }
  for (int i = 0; i < 5; ++i) (void)read_i32be(&in); /* unused */
  file_length_words = read_i32be(&in);
  (void)read_i32le(&in); /* version, unused */
  header_shape_type = read_i32le(&in);
  xmin = read_f64le(&in);
  ymin = read_f64le(&in);
  xmax = read_f64le(&in);
  ymax = read_f64le(&in);
  for (int i = 0; i < 4; ++i) (void)read_f64le(&in); /* Z/M ranges, unused */
  if (in.fail) {
    st = end_of_file("read_shp", full);
    goto done;
  }
  if (!supported_type(header_shape_type, &layer_type)) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                         "read_shp: unsupported shape type code %d in '%s' (only Point/PolyLine/Polygon/MultiPoint "
                         "are supported -- Z/M variants and MultiPatch are not)",
                         (int)header_shape_type, full);
    goto done;
  }
  file_length_bytes = (int64_t)file_length_words * 2;
  data.shape_type = layer_type;
  data.bounds.min.x = xmin;
  data.bounds.min.y = ymin;
  data.bounds.max.x = xmax;
  data.bounds.max.y = ymax;

  while (stream_tell(&in) < file_length_bytes && stream_peek(&in) != -1) {
    int32_t content_words, record_type_code;
    int64_t record_end;
    int record_type = 0;
    datamunge_gis_ShapefileShape shape;
    (void)read_i32be(&in); /* record number, unused */
    content_words = read_i32be(&in);
    if (in.fail) {
      st = end_of_file("read_shp", full);
      goto done;
    }
    record_end = stream_tell(&in) + (int64_t)content_words * 2;
    record_type_code = read_i32le(&in);
    if (!supported_type(record_type_code, &record_type)) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_shp: unsupported shape type code %d on a record in '%s'",
                           (int)record_type_code, full);
      goto done;
    }
    memset(&shape, 0, sizeof shape);
    shape.type = record_type;
    switch (record_type) {
      case DATAMUNGE_GIS_SHAPE_POINT: {
        const double x = read_f64le(&in);
        const double y = read_f64le(&in);
        shape.points = (datamunge_geometry_Point2D*)datamunge_alloc(sizeof *shape.points);
        if (!shape.points) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
          break;
        }
        shape.points[0].x = x;
        shape.points[0].y = y;
        shape.point_count = 1;
        break;
      }
      case DATAMUNGE_GIS_SHAPE_MULTIPOINT: {
        int32_t num_points;
        for (int i = 0; i < 4; ++i) (void)read_f64le(&in); /* box, recomputed */
        num_points = read_i32le(&in);
        st = read_points(&in, num_points, &shape.points, &shape.point_count);
        break;
      }
      case DATAMUNGE_GIS_SHAPE_POLYLINE:
      case DATAMUNGE_GIS_SHAPE_POLYGON: {
        int32_t num_parts, num_points;
        for (int i = 0; i < 4; ++i) (void)read_f64le(&in); /* box, recomputed */
        num_parts = read_i32le(&in);
        num_points = read_i32le(&in);
        st = read_parts(&in, num_parts, num_points, &shape);
        break;
      }
      default: break;
    }
    if (st == DATAMUNGE_OK && in.fail) st = end_of_file("read_shp", full);
    if (st == DATAMUNGE_OK && record_type != DATAMUNGE_GIS_SHAPE_NULL) st = shape_bounds(&shape);
    if (st == DATAMUNGE_OK && record_type != DATAMUNGE_GIS_SHAPE_NULL) {
      if (data.shape_count == cap) {
        const size_t next = cap ? cap * 2 : 16;
        datamunge_gis_ShapefileShape* grown =
            (datamunge_gis_ShapefileShape*)datamunge_realloc(data.shapes, next * sizeof *grown);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_shp: out of memory");
        } else {
          data.shapes = grown;
          cap = next;
        }
      }
      if (st == DATAMUNGE_OK) {
        data.shapes[data.shape_count++] = shape;
        memset(&shape, 0, sizeof shape);
      }
    }
    datamunge_free(shape.points);
    datamunge_free(shape.part_points);
    datamunge_free(shape.part_sizes);
    if (st != DATAMUNGE_OK) goto done;
    stream_seek(&in, record_end);
  }
done:
  datamunge_free(in.data);
  datamunge_free(full);
  if (st != DATAMUNGE_OK) {
    datamunge_gis_ShapefileData_free(&data);
    return st;
  }
  *out = data;
  return DATAMUNGE_OK;
}

void datamunge_gis_DbfTable_free(datamunge_gis_DbfTable* table) {
  if (!table) return;
  for (size_t c = 0; c < table->column_count; ++c) {
    datamunge_gis_DbfColumn* col = &table->columns[c];
    datamunge_free(col->name);
    datamunge_free(col->numbers);
    datamunge_free(col->valid);
    if (col->strings)
      for (size_t r = 0; r < table->rows; ++r) datamunge_free(col->strings[r]);
    datamunge_free(col->strings);
    datamunge_free(col->string_sizes);
  }
  datamunge_free(table->columns);
  memset(table, 0, sizeof *table);
}

/** @brief One field descriptor. */
typedef struct DbfField {
  char* name;       /**< Trimmed name. */
  size_t name_size; /**< Its length. */
  char type;        /**< Field type character. */
  int length;       /**< Field width in bytes. */
} DbfField;

/** @brief std::stod semantics on a trimmed value: 0 when no conversion or out of range. */
static int parse_number(const char* s, double* out) {
  char* end = NULL;
  double v;
  errno = 0;
  v = datamunge_text_strtod(s, &end); /* '.' whatever the locale */
  if (end == s || errno == ERANGE) return 0;
  *out = v;
  return 1;
}

/** @brief Grows every column to hold @p rows rows. */
static int grow_columns(datamunge_gis_DbfTable* t, size_t rows) {
  for (size_t c = 0; c < t->column_count; ++c) {
    datamunge_gis_DbfColumn* col = &t->columns[c];
    if (col->numeric) {
      double* n = (double*)datamunge_realloc(col->numbers, rows * sizeof(double));
      if (!n) return 0;
      col->numbers = n;
      {
        unsigned char* v = (unsigned char*)datamunge_realloc(col->valid, rows);
        if (!v) return 0;
        col->valid = v;
      }
    } else {
      char** s = (char**)datamunge_realloc(col->strings, rows * sizeof(char*));
      if (!s) return 0;
      for (size_t r = t->rows; r < rows; ++r) s[r] = NULL;
      col->strings = s;
      {
        size_t* z = (size_t*)datamunge_realloc(col->string_sizes, rows * sizeof(size_t));
        if (!z) return 0;
        col->string_sizes = z;
      }
    }
  }
  return 1;
}

datamunge_status datamunge_gis_read_dbf(const char* path, datamunge_gis_DbfTable* out) {
  datamunge_gis_DbfTable table;
  ShpStream in;
  DbfField* fields = NULL;
  size_t field_count = 0, field_cap = 0, row_cap = 0, total_length = 0;
  char* full = full_path_of(path, ".dbf");
  char* row = NULL;
  char* value = NULL;
  datamunge_status st = DATAMUNGE_OK;
  int loaded, header_size, record_size;
  uint32_t num_records;
  unsigned char b[2];
  memset(out, 0, sizeof *out);
  memset(&table, 0, sizeof table);
  if (!full) return datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
  loaded = load_file(full, &in);
  if (loaded < 0) {
    datamunge_free(full);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
  }
  if (!loaded) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "read_dbf: cannot open '%s' for reading", full);
    datamunge_free(full);
    return st;
  }

  stream_read(&in, b, 1); /* version, unused */
  stream_seek(&in, in.pos + 3); /* last-update date, unused */
  num_records = read_u32le(&in);
  stream_read(&in, b, 2);
  header_size = b[0] | (b[1] << 8);
  stream_read(&in, b, 2);
  record_size = b[0] | (b[1] << 8);
  stream_seek(&in, in.pos + 20); /* reserved */
  if (in.fail) {
    st = end_of_file("read_dbf", full);
    goto done;
  }

  while (stream_tell(&in) < header_size - 1) {
    unsigned char first = 0, type = 0, length = 0;
    char name_buf[11];
    size_t begin, size;
    stream_read(&in, &first, 1);
    if (first == 0x0D) break;
    memset(name_buf, 0, sizeof name_buf);
    name_buf[0] = (char)first;
    stream_read(&in, (unsigned char*)name_buf + 1, 10);
    stream_read(&in, &type, 1);
    stream_seek(&in, in.pos + 4); /* field data address, unused */
    stream_read(&in, &length, 1);
    stream_seek(&in, in.pos + 15); /* decimal count + reserved */
    if (in.fail) {
      st = end_of_file("read_dbf", full);
      goto done;
    }
    if (field_count == field_cap) {
      const size_t next = field_cap ? field_cap * 2 : 16;
      DbfField* grown = (DbfField*)datamunge_realloc(fields, next * sizeof *grown);
      if (!grown) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
        goto done;
      }
      fields = grown;
      field_cap = next;
    }
    trim_range(name_buf, 11, &begin, &size);
    fields[field_count].name = dup_bytes(name_buf + begin, size);
    if (!fields[field_count].name) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
      goto done;
    }
    fields[field_count].name_size = size;
    fields[field_count].type = (char)type;
    fields[field_count].length = length;
    total_length += length;
    ++field_count;
  }

  table.columns = (datamunge_gis_DbfColumn*)datamunge_calloc(field_count ? field_count : 1, sizeof *table.columns);
  if (!table.columns) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
    goto done;
  }
  table.column_count = field_count;
  for (size_t i = 0; i < field_count; ++i) {
    table.columns[i].name = fields[i].name;
    table.columns[i].name_size = fields[i].name_size;
    table.columns[i].numeric = fields[i].type == 'N' || fields[i].type == 'F';
    fields[i].name = NULL;
  }

  stream_seek(&in, header_size);
  for (uint32_t record = 0; record < num_records; ++record) {
    unsigned char deletion = 0;
    size_t row_size, offset = 0;
    stream_read(&in, &deletion, 1);
    if (in.fail) break; /* fewer records than the header claims: tolerate a truncated file */
    if (record_size == 0) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
      goto done;
    }
    row_size = (size_t)(record_size - 1);
    if (!row) {
      /* Fields running past the record read NUL bytes (undefined in the C++ original). */
      const size_t room = row_size < total_length ? total_length : row_size;
      row = (char*)datamunge_calloc(room + 1, 1);
      value = (char*)datamunge_alloc(256 + 1);
      if (!row || !value) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
        goto done;
      }
    }
    stream_read(&in, (unsigned char*)row, row_size);
    if (in.fail) {
      st = end_of_file("read_dbf", full);
      goto done;
    }
    if (table.rows == row_cap) {
      const size_t next = row_cap ? row_cap * 2 : 64;
      if (!grow_columns(&table, next)) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
        goto done;
      }
      row_cap = next;
    }
    for (size_t f = 0; f < field_count; ++f) {
      datamunge_gis_DbfColumn* col = &table.columns[f];
      const size_t length = (size_t)fields[f].length;
      size_t begin, size;
      trim_range(row + offset, length, &begin, &size);
      offset += length;
      if (col->numeric) {
        double v = 0;
        int ok = 0;
        if (size) {
          memcpy(value, row + offset - length + begin, size);
          value[size] = '\0';
          ok = parse_number(value, &v);
        }
        col->numbers[table.rows] = ok ? v : 0;
        col->valid[table.rows] = (unsigned char)ok;
      } else {
        col->string_sizes[table.rows] = size;
        col->strings[table.rows] = NULL;
        if (size) {
          col->strings[table.rows] = dup_bytes(row + offset - length + begin, size);
          if (!col->strings[table.rows]) {
            st = datamunge_error(DATAMUNGE_NO_MEMORY, "read_dbf: out of memory");
            goto done;
          }
        }
      }
    }
    ++table.rows;
  }
done:
  for (size_t i = 0; i < field_count; ++i) datamunge_free(fields[i].name);
  datamunge_free(fields);
  datamunge_free(row);
  datamunge_free(value);
  datamunge_free(in.data);
  datamunge_free(full);
  if (st != DATAMUNGE_OK) {
    datamunge_gis_DbfTable_free(&table);
    return st;
  }
  *out = table;
  return DATAMUNGE_OK;
}
