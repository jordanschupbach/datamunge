/** @file model_obj.c
 *  @brief Wavefront OBJ geometry and diffuse material loading for CAD.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/model_obj.h"

#include <datamunge/base/alloc.h>
#include <float.h>
#include <limits.h>
#include <math.h>

#include "../base/platform/file.h"
#include "detail/image_codec.h"
#include "detail/model_read_util.h"

/** @brief Growable storage for independently indexed OBJ records. */
typedef struct obj_table {
  void*  data;     /**< Record allocation. */
  size_t count;    /**< Number of used records. */
  size_t capacity; /**< Allocated record count. */
} obj_table;

/** @brief Appends records without invalidating earlier contents on failure. */
static datamunge_status
append_records(obj_table* table, const void* data, size_t count, size_t stride) {
  const size_t limit = SIZE_MAX / stride < INT_MAX ? SIZE_MAX / stride : INT_MAX;
  if (count > limit - table->count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OBJ table is too large");
  const size_t need = table->count + count;
  if (need > table->capacity) {
    size_t next = table->capacity ? table->capacity : 16;
    while (next < need)
      next = next <= limit / 2 ? next * 2 : limit;
    void* resized = datamunge_realloc(table->data, next * stride);
    if (!resized)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate OBJ table");
    table->data     = resized;
    table->capacity = next;
  }
  memcpy((char*)table->data + table->count * stride, data, count * stride);
  table->count = need;
  return DATAMUNGE_OK;
}

/** @brief One face corner with one-based indices and zero for absent attributes. */
typedef struct obj_corner {
  int position; /**< Position index. */
  int uv;       /**< Texture coordinate index. */
  int normal;   /**< Normal index. */
} obj_corner;

/** @brief Parsed OBJ index tables and owned diffuse texture bytes. */
struct datamunge_cad_ObjModel {
  obj_table      positions; /**< Array of three-float positions. */
  obj_table      uv;        /**< Array of two-float texture coordinates. */
  obj_table      normals;   /**< Array of three-float normals. */
  obj_table      corners;   /**< Fan-triangulated face corners. */
  unsigned char  color[4];  /**< Material tint. */
  unsigned char* pixels;    /**< Owned diffuse texture. */
  int            width;     /**< Texture width. */
  int            height;    /**< Texture height. */
};

/** @brief Borrows the first mtllib and usemtl arguments while parsing the OBJ. */
typedef struct obj_material_ref {
  datamunge_text library; /**< Relative material library path. */
  datamunge_text name;    /**< Selected material name. */
} obj_material_ref;

/** @brief Returns whether a byte is OBJ line whitespace. */
static int blank(char byte) {
  return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\v' || byte == '\f';
}

/** @brief Consumes a byte span from the front of a view. */
static datamunge_text take(datamunge_text* input, size_t size) {
  const datamunge_text first = datamunge_text_n(input->data, size);
  if (size)
    input->data += size;
  input->size -= size;
  return first;
}

/** @brief Removes initial whitespace from a line view. */
static void skip_blank(datamunge_text* line) {
  size_t size = 0;
  while (size < line->size && blank(line->data[size]))
    ++size;
  take(line, size);
}

/** @brief Reads one whitespace-delimited token. */
static datamunge_text token(datamunge_text* line) {
  skip_blank(line);
  size_t size = 0;
  while (size < line->size && !blank(line->data[size]))
    ++size;
  return take(line, size);
}

/** @brief Reads one line without allocating or changing the input. */
static datamunge_text next_line(datamunge_text* file) {
  const char* newline = memchr(file->data, '\n', file->size);
  if (!newline)
    return take(file, file->size);
  datamunge_text line = take(file, (size_t)(newline - file->data));
  take(file, 1);
  return line;
}

/** @brief Compares two bounded tokens. */
static int equal(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Returns whether a byte is one of the ASCII decimal digits. */
static int digit(char byte) {
  return byte >= '0' && byte <= '9';
}

/** @brief Finds the length of a decimal float prefix, including a complete exponent. */
static size_t decimal_prefix(datamunge_text line) {
  size_t i = 0;
  if (line.size && (line.data[i] == '+' || line.data[i] == '-'))
    ++i;
  const size_t first = i;
  while (i < line.size && digit(line.data[i]))
    ++i;
  size_t digits = i - first;
  if (i < line.size && line.data[i] == '.') {
    const size_t fraction = ++i;
    while (i < line.size && digit(line.data[i]))
      ++i;
    digits += i - fraction;
  }
  if (!digits)
    return 0;
  if (i < line.size && (line.data[i] == 'e' || line.data[i] == 'E')) {
    ++i;
    if (i < line.size && (line.data[i] == '+' || line.data[i] == '-'))
      ++i;
    const size_t exponent = i;
    while (i < line.size && digit(line.data[i]))
      ++i;
    if (i == exponent)
      return 0;
  }
  return i;
}

/** @brief Reads consecutive decimal floats, retaining defaults for absent fields. */
static datamunge_status read_floats(datamunge_text line, float* values, unsigned count) {
  for (unsigned i = 0; i < count; ++i) {
    skip_blank(&line);
    if (!line.size)
      break;
    const size_t size = decimal_prefix(line);
    if (!size) {
      values[i] = 0;
      break;
    }
    const datamunge_text number = take(&line, size);
    char                 buffer[96];
    char*                text = buffer;
    if (size >= sizeof(buffer)) {
      DATAMUNGE_TRY(datamunge_text_dup(number, &text));
    } else {
      memcpy(buffer, number.data, size);
      buffer[size] = '\0';
    }
    const float value = datamunge_text_strtof(text, NULL);
    if (text != buffer)
      datamunge_free(text);
    if (isinf(value)) {
      values[i] = copysignf(FLT_MAX, value);
      break;
    }
    values[i] = value;
  }
  return DATAMUNGE_OK;
}

/** @brief Reads a signed integer prefix and maps out-of-range indices to the default. */
static int index_prefix(datamunge_text field) {
  size_t    pos      = 0;
  const int negative = field.size && field.data[0] == '-';
  if (field.size && (negative || field.data[0] == '+'))
    ++pos;
  const unsigned limit = negative ? (unsigned)INT_MAX + 1 : (unsigned)INT_MAX;
  unsigned       value = 0;
  for (; pos < field.size && digit(field.data[pos]); ++pos) {
    const unsigned next = (unsigned)(field.data[pos] - '0');
    if (value > (limit - next) / 10)
      return 0;
    value = value * 10 + next;
  }
  if (!negative)
    return (int)value;
  return value ? -1 - (int)(value - 1) : 0;
}

/** @brief Reads one slash-delimited field from an OBJ face-corner token. */
static int face_index(datamunge_text* corner) {
  if (!corner->size)
    return 0;
  const char*  slash = memchr(corner->data, '/', corner->size);
  const size_t size  = slash ? (size_t)(slash - corner->data) : corner->size;
  const int    value = index_prefix(take(corner, size));
  if (slash)
    take(corner, 1);
  return value;
}

/** @brief Resolves a negative index relative to the records present at the face line. */
static int resolve(int index, size_t count) {
  return index < 0 ? (int)count + index + 1 : index;
}

/** @brief Reads one independently indexed face corner. */
static obj_corner read_corner(const datamunge_cad_ObjModel* model, datamunge_text field) {
  const int position = resolve(face_index(&field), model->positions.count);
  const int uv       = resolve(face_index(&field), model->uv.count);
  const int normal   = resolve(face_index(&field), model->normals.count);
  return (obj_corner){position, uv, normal};
}

/** @brief Appends one polygon as a fan, preserving the OBJ occurrence order. */
static datamunge_status read_face(datamunge_cad_ObjModel* model, datamunge_text line) {
  const datamunge_text a = token(&line);
  const datamunge_text b = token(&line);
  if (!a.size || !b.size)
    return DATAMUNGE_OK;
  const obj_corner root     = read_corner(model, a);
  obj_corner       previous = read_corner(model, b);
  for (datamunge_text field = token(&line); field.size; field = token(&line)) {
    const obj_corner next       = read_corner(model, field);
    const obj_corner triangle[] = {root, previous, next};
    DATAMUNGE_TRY(append_records(&model->corners, triangle, 3, sizeof(obj_corner)));
    previous = next;
  }
  return DATAMUNGE_OK;
}

/** @brief Collects the geometry and first material references. */
static datamunge_status
parse_geometry(datamunge_cad_ObjModel* model, datamunge_text file, obj_material_ref* material) {
  while (file.size) {
    datamunge_text       line = next_line(&file);
    const datamunge_text tag  = token(&line);
    if (equal(tag, datamunge_text_of("v")) || equal(tag, datamunge_text_of("vn"))) {
      float point[3] = {0};
      DATAMUNGE_TRY(read_floats(line, point, 3));
      obj_table* table = tag.size == 1 ? &model->positions : &model->normals;
      DATAMUNGE_TRY(append_records(table, point, 1, sizeof(point)));
    } else if (equal(tag, datamunge_text_of("vt"))) {
      float uv[2] = {0};
      DATAMUNGE_TRY(read_floats(line, uv, 2));
      DATAMUNGE_TRY(append_records(&model->uv, uv, 1, sizeof(uv)));
    } else if (equal(tag, datamunge_text_of("f"))) {
      DATAMUNGE_TRY(read_face(model, line));
    } else if (equal(tag, datamunge_text_of("mtllib")) && !material->library.size) {
      material->library = token(&line);
    } else if (equal(tag, datamunge_text_of("usemtl")) && !material->name.size) {
      material->name = token(&line);
    }
  }
  if (!model->corners.count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "OBJ has no faces");
  if (model->corners.count > SIZE_MAX / 3 / sizeof(float))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "OBJ mesh is too large");
  return DATAMUNGE_OK;
}

/** @brief Concatenates a reference to the directory of its containing file. */
static datamunge_status joined_path(const char* parent, datamunge_text name, char** out) {
  const datamunge_text  dir  = datamunge_cad_model_directory(datamunge_text_of(parent));
  datamunge_text_buffer text = {0};
  datamunge_text_append(&text, dir);
  datamunge_text_append(&text, name);
  return datamunge_text_take(&text, out);
}

/** @brief Converts diffuse color to the legacy clamped eight-bit tint. */
static unsigned char tint(float value) {
  if (value <= 0)
    return 0;
  if (value >= 1)
    return 255;
  return (unsigned char)(value * 255.0f);
}

/** @brief Reads diffuse properties from the selected or first material block. */
static datamunge_status read_material(
    datamunge_cad_ObjModel* model,
    datamunge_text          file,
    datamunge_text          target,
    datamunge_text*         texture) {
  int            active  = target.size == 0;
  int            seen    = 0;
  datamunge_text current = {0};
  while (file.size) {
    datamunge_text       line = next_line(&file);
    const datamunge_text tag  = token(&line);
    if (equal(tag, datamunge_text_of("newmtl"))) {
      const datamunge_text name = token(&line);
      if (name.size)
        current = name;
      active = target.size ? equal(current, target) : !seen;
      if (active)
        seen = 1;
    } else if (active && equal(tag, datamunge_text_of("Kd"))) {
      float rgb[] = {1, 1, 1};
      DATAMUNGE_TRY(read_floats(line, rgb, 3));
      for (size_t i = 0; i < 3; ++i)
        model->color[i] = tint(rgb[i]);
    } else if (active && equal(tag, datamunge_text_of("map_Kd"))) {
      const datamunge_text path = token(&line);
      if (path.size)
        *texture = path;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Applies a material library and its optional diffuse texture. */
static datamunge_status
load_material(datamunge_cad_ObjModel* model, const char* path, obj_material_ref material) {
  if (!material.library.size)
    return DATAMUNGE_OK;
  /* An absent companion is a successful fallback. Preserve the caller's last error. */
  char        previous[4096];
  const char* message = datamunge_last_error();
  memcpy(previous, message, strlen(message) + 1);
  char* mtl_path;
  DATAMUNGE_TRY(joined_path(path, material.library, &mtl_path));
  unsigned char*   data;
  size_t           size;
  datamunge_status status = datamunge_file_read_all(mtl_path, "OBJ material", &data, &size);
  if (status == DATAMUNGE_OK) {
    datamunge_text texture = {0};
    status =
        read_material(model, datamunge_text_n((const char*)data, size), material.name, &texture);
    if (status == DATAMUNGE_OK && texture.size) {
      char* texture_path;
      status = joined_path(mtl_path, texture, &texture_path);
      if (status == DATAMUNGE_OK) {
        status = datamunge_cad_image_decode_file(
            texture_path, &model->width, &model->height, &model->pixels, NULL);
        datamunge_free(texture_path);
      }
    }
    datamunge_free(data);
  }
  datamunge_free(mtl_path);
  if (status != DATAMUNGE_OK && status != DATAMUNGE_NO_MEMORY && status != DATAMUNGE_LENGTH_ERROR) {
    if (previous[0])
      datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", previous);
    else
      datamunge_clear_error();
    return DATAMUNGE_OK;
  }
  return status;
}

/** @brief Allocates a model, parses its geometry, and optionally resolves file-backed materials. */
static datamunge_status
parse_model(const char* data, size_t size, const char* path, datamunge_cad_ObjModel** out) {
  datamunge_cad_ObjModel* model = datamunge_calloc(1, sizeof(*model));
  if (!model)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate OBJ handle");
  memset(model->color, 255, sizeof(model->color));
  obj_material_ref material = {0};
  datamunge_status status   = parse_geometry(model, datamunge_text_n(data, size), &material);
  if (status == DATAMUNGE_OK && path)
    status = load_material(model, path, material);
  if (status == DATAMUNGE_OK)
    *out = model;
  else
    datamunge_cad_obj_free(model);
  return status;
}

datamunge_status
datamunge_cad_obj_parse(const char* data, size_t size, datamunge_cad_ObjModel** out) {
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing OBJ input or output storage");
  return parse_model(data, size, NULL, out);
}

datamunge_status datamunge_cad_obj_load(const char* path, datamunge_cad_ObjModel** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing OBJ path or output");
  unsigned char* data;
  size_t         size;
  DATAMUNGE_TRY(datamunge_file_read_all(path, "OBJ import", &data, &size));
  const datamunge_status status = parse_model((const char*)data, size, path, out);
  datamunge_free(data);
  return status;
}

void datamunge_cad_obj_free(datamunge_cad_ObjModel* model) {
  if (!model)
    return;
  datamunge_free(model->positions.data);
  datamunge_free(model->uv.data);
  datamunge_free(model->normals.data);
  datamunge_free(model->corners.data);
  datamunge_free(model->pixels);
  datamunge_free(model);
}

size_t datamunge_cad_obj_vertices(const datamunge_cad_ObjModel* model) {
  return model->corners.count;
}

datamunge_cad_ObjMaterial datamunge_cad_obj_material(const datamunge_cad_ObjModel* model) {
  datamunge_cad_ObjMaterial material = {{0}, model->pixels, model->width, model->height};
  memcpy(material.color, model->color, sizeof(material.color));
  return material;
}

/** @brief Retrieves a float record or its attribute-specific default. */
static const float* attribute(obj_table table, int index, size_t stride, const float* fallback) {
  if (index <= 0 || (size_t)index > table.count)
    return fallback;
  return (const float*)table.data + (size_t)(index - 1) * stride;
}

datamunge_status datamunge_cad_obj_fill(
    const datamunge_cad_ObjModel* model,
    float*                        positions,
    float*                        uv,
    float*                        normals) {
  if (!model || !positions || !uv || !normals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing OBJ mesh output storage");
  const float       zero[]  = {0.0f, 0.0f, 0.0f};
  const float       up[]    = {0.0f, 1.0f, 0.0f};
  const obj_corner* corners = model->corners.data;
  for (size_t i = 0; i < model->corners.count; ++i) {
    const obj_corner c = corners[i];
    memcpy(positions + i * 3, attribute(model->positions, c.position, 3, zero), 3 * sizeof(float));
    memcpy(uv + i * 2, attribute(model->uv, c.uv, 2, zero), 2 * sizeof(float));
    memcpy(normals + i * 3, attribute(model->normals, c.normal, 3, up), 3 * sizeof(float));
  }
  return DATAMUNGE_OK;
}
