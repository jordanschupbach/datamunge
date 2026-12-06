/** @file model_m3d.c
 *  @brief Raw and compressed Model 3D import for static CAD triangles.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/model_m3d.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "../base/platform/file.h"
#include "detail/deflate.h"
#include "detail/model_read_util.h"

/** @brief Decoded positions and the color active when each VRTS record was read. */
typedef struct m3d_vertex {
  float         xyz[3];  /**< Unscaled position or normal coordinates. */
  unsigned char rgba[4]; /**< Packed color, or the default opaque white. */
} m3d_vertex;

/** @brief One vertex texture coordinate pair. */
typedef struct m3d_uv {
  float u; /**< Horizontal coordinate. */
  float v; /**< Vertical coordinate before the CAD flip. */
} m3d_uv;

/** @brief Optional indices at one corner of a Model 3D triangle. */
typedef struct m3d_corner {
  uint32_t vertex; /**< Position index. */
  uint32_t uv;     /**< UV index, or UINT32_MAX. */
  uint32_t normal; /**< Normal index, or UINT32_MAX. */
} m3d_corner;

/** @brief Storage widths from the HEAD type word. */
typedef struct m3d_widths {
  size_t coordinate; /**< Width of a vertex or UV coordinate. */
  size_t vertex;     /**< Width of a vertex or normal index. */
  size_t string;     /**< Width of a material or parameter string offset. */
  size_t color;      /**< Width of a color value or palette index. */
  size_t uv;         /**< Width of a texture coordinate index. */
  size_t skin;       /**< Width of an unused skin index. */
} m3d_widths;

/** @brief Resolved geometry and storage required to revisit the MESH chunks. */
struct datamunge_cad_M3dModel {
  const unsigned char* body;            /**< Input body starting at HEAD. */
  size_t               size;            /**< Available body bytes. */
  size_t               first;           /**< First chunk after HEAD. */
  unsigned char*       owned;           /**< Owned source or inflated body, if present. */
  m3d_widths           widths;          /**< Variable field widths. */
  float                scale;           /**< Positive position scale, or the legacy default. */
  m3d_vertex*          vertices;        /**< Decoded position, normal and color records. */
  size_t               vertex_count;    /**< Number of stored vertex records. */
  size_t               vertex_capacity; /**< Number of allocated vertex records. */
  m3d_uv*              uv;              /**< Decoded UV records. */
  size_t               uv_count;        /**< Number of stored UV records. */
  size_t               uv_capacity;     /**< Number of allocated UV records. */
  size_t               triangles;       /**< Number of triangles with usable positions. */
};

/** @brief One validated chunk from the body. */
typedef struct m3d_chunk {
  const unsigned char* tag;  /**< Four-byte chunk name. */
  const unsigned char* data; /**< First payload byte. */
  size_t               size; /**< Number of payload bytes. */
} m3d_chunk;

/** @brief Cursor over the triangle records of successive MESH chunks. */
typedef struct m3d_cursor {
  size_t               chunk;     /**< Start of the next chunk. */
  const unsigned char* data;      /**< Next record in the current chunk, if any. */
  size_t               remaining; /**< Unread bytes in the current MESH chunk. */
} m3d_cursor;

/** @brief Reads one little-endian binary64 coordinate. */
static double read_f64(const unsigned char* data) {
  const uint64_t bits =
      datamunge_cad_model_u32(data) | ((uint64_t)datamunge_cad_model_u32(data + 4) << 32);
  double value;
  memcpy(&value, &bits, sizeof(bits));
  return value;
}

/** @brief Reads a vertex, normal or texture index, mapping reserved short forms to undefined. */
static uint32_t read_index(const unsigned char* data, size_t width) {
  if (width == 4)
    return datamunge_cad_model_u32(data);
  if (width == 2) {
    const uint16_t index = datamunge_cad_model_u16(data);
    return index >= UINT16_MAX - 1 ? UINT32_MAX : index;
  }
  return width == 1 && data[0] < 254 ? data[0] : UINT32_MAX;
}

/** @brief Reads a fixed-point or floating-point coordinate at its declared width. */
static float read_coordinate(const unsigned char* data, size_t width, int is_signed) {
  if (width == 8)
    return (float)read_f64(data);
  if (width == 4)
    return datamunge_cad_model_f32(data);
  const int value = width == 1 ? data[0] : datamunge_cad_model_u16(data);
  if (!is_signed)
    return (float)value / (width == 1 ? 255.0f : 65535.0f);
  const int range   = width == 1 ? 256 : 65536;
  const int decoded = value < range / 2 ? value : value - range;
  return (float)decoded / (float)(range / 2 - 1);
}

/** @brief Reads the next well-formed chunk, ignoring incomplete tails. */
static int next_chunk(const datamunge_cad_M3dModel* model, size_t* pos, m3d_chunk* chunk) {
  if (model->size - *pos < 8)
    return 0;
  const unsigned char* bytes = model->body + *pos;
  if (memcmp(bytes, "OMD3", 4) == 0)
    return 0;
  const size_t length = datamunge_cad_model_u32(bytes + 4);
  if (length < 8 || length > model->size - *pos)
    return 0;
  *chunk = (m3d_chunk){bytes, bytes + 8, length - 8};
  *pos += length;
  return 1;
}

/** @brief Resolves the body following the wrapper and optional preview chunk. */
static datamunge_status
read_body(const unsigned char* data, size_t size, datamunge_cad_M3dModel* model) {
  if (size < 8 || memcmp(data, "3DMO", 4) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a valid M3D file");
  const uint32_t declared = datamunge_cad_model_u32(data + 4);
  const size_t   limit    = declared < size ? declared : size;
  size_t         pos      = 8;
  if (size - pos >= 4 && memcmp(data + pos, "PRVW", 4) == 0) {
    if (size - pos < 8)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "malformed preview chunk");
    const uint32_t preview = datamunge_cad_model_u32(data + pos + 4);
    const size_t   length  = preview < 8 ? 8 : preview;
    if (length > size - pos)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "malformed preview chunk");
    pos += length;
  }
  if (pos > limit)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "malformed preview chunk");

  if (size - pos >= 4 && memcmp(data + pos, "HEAD", 4) == 0) {
    model->body = data + pos;
    model->size = size - pos;
  } else {
    datamunge_cad_DeflateBuffer inflated = {0};
    const datamunge_status      status =
        datamunge_cad_inflate_zlib(data + pos, limit - pos, PTRDIFF_MAX, &inflated);
    model->owned = inflated.data;
    if (status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_INVALID_ARGUMENT)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "body isn't valid HEAD or zlib data");
    if (status != DATAMUNGE_OK)
      return status;
    if (inflated.size < 4 || memcmp(inflated.data, "HEAD", 4) != 0)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "decompressed body has no HEAD chunk");
    model->body = inflated.data;
    model->size = inflated.size;
  }
  return DATAMUNGE_OK;
}

/** @brief Decodes an optional index width, with eight meaning absent. */
static size_t optional_width(uint32_t types, unsigned shift) {
  const unsigned bits = (types >> shift) & 3;
  return bits == 3 ? 0 : 1u << bits;
}

/** @brief Reads scale and field sizes from HEAD. */
static datamunge_status read_head(datamunge_cad_M3dModel* model) {
  if (model->size < 16)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "HEAD chunk is truncated");
  const size_t length = datamunge_cad_model_u32(model->body + 4);
  if (length < 16 || length > model->size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid HEAD chunk length");
  const uint32_t types = datamunge_cad_model_u32(model->body + 12);
  model->widths        = (m3d_widths){(size_t)1 << (types & 3),
                                      (size_t)1 << ((types >> 2) & 3),
                                      (size_t)1 << ((types >> 4) & 3),
                                      optional_width(types, 6),
                                      optional_width(types, 8),
                                      optional_width(types, 14)};
  if (model->widths.vertex > 4 || model->widths.string > 4)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported M3D index width");
  model->scale = datamunge_cad_model_f32(model->body + 8);
  if (model->scale <= 0.0f)
    model->scale = 1.0f;
  model->first = length;
  return DATAMUNGE_OK;
}

/** @brief Reserves typed record storage for a chunk without dropping prior records. */
static datamunge_status
reserve_records(void** data, size_t* capacity, size_t used, size_t count, size_t stride) {
  const size_t limit = SIZE_MAX / stride;
  if (count > limit - used)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "M3D attribute table is too large");
  if (used + count <= *capacity)
    return DATAMUNGE_OK;
  const size_t geometric = *capacity <= limit / 2 ? *capacity * 2 : limit;
  const size_t next      = geometric > used + count ? geometric : used + count;
  void*        resized   = datamunge_realloc(*data, next * stride);
  if (!resized)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate M3D attributes");
  *capacity = next;
  *data     = resized;
  return DATAMUNGE_OK;
}

/** @brief Appends the UVs from one TMAP chunk. */
static datamunge_status read_uv(datamunge_cad_M3dModel* model, const m3d_chunk* chunk) {
  const size_t width = model->widths.coordinate;
  if (width > 4)
    return DATAMUNGE_OK;
  const size_t count   = chunk->size / (width * 2);
  void*        records = model->uv;
  DATAMUNGE_TRY(
      reserve_records(&records, &model->uv_capacity, model->uv_count, count, sizeof(m3d_uv)));
  model->uv = records;
  for (size_t i = 0; i < count; ++i) {
    const unsigned char* data = chunk->data + i * width * 2;
    model->uv[model->uv_count++] =
        (m3d_uv){read_coordinate(data, width, 0), read_coordinate(data + width, width, 0)};
  }
  return DATAMUNGE_OK;
}

/** @brief Decodes an optional packed or palette-indexed color. */
static void read_color(
    unsigned char        rgba[4],
    const unsigned char* data,
    size_t               width,
    const unsigned char* palette,
    size_t               colors) {
  memset(rgba, 255, 4);
  if (width == 4 && data[3]) {
    memcpy(rgba, data, 4);
  } else if ((width == 1 || width == 2) && colors) {
    const size_t         index = width == 1 ? data[0] : datamunge_cad_model_u16(data);
    const unsigned char* entry = palette + (index % colors) * 4;
    if (entry[3])
      memcpy(rgba, entry, 4);
  }
}

/** @brief Appends VRTS coordinates and resolves their colors using the current CMAP. */
static datamunge_status read_vertices(
    datamunge_cad_M3dModel* model,
    const m3d_chunk*        chunk,
    const unsigned char*    palette,
    size_t                  colors) {
  const size_t width   = model->widths.coordinate;
  const size_t stride  = 4 * width + model->widths.color + model->widths.skin;
  const size_t count   = chunk->size / stride;
  void*        records = model->vertices;
  DATAMUNGE_TRY(reserve_records(
      &records, &model->vertex_capacity, model->vertex_count, count, sizeof(m3d_vertex)));
  model->vertices = records;
  for (size_t i = 0; i < count; ++i) {
    const unsigned char* data   = chunk->data + i * stride;
    m3d_vertex*          vertex = &model->vertices[model->vertex_count++];
    for (size_t axis = 0; axis < 3; ++axis)
      vertex->xyz[axis] = read_coordinate(data + axis * width, width, 1);
    read_color(vertex->rgba, data + 4 * width, model->widths.color, palette, colors);
  }
  return DATAMUNGE_OK;
}

/** @brief Reads the attribute chunks in order so each VRTS sees the preceding palette. */
static datamunge_status read_attributes(datamunge_cad_M3dModel* model) {
  const unsigned char* palette = NULL;
  size_t               colors  = 0;
  size_t               pos     = model->first;
  m3d_chunk            chunk;
  while (next_chunk(model, &pos, &chunk)) {
    if (memcmp(chunk.tag, "CMAP", 4) == 0) {
      palette = chunk.data;
      colors  = chunk.size / 4;
    } else if (memcmp(chunk.tag, "TMAP", 4) == 0) {
      DATAMUNGE_TRY(read_uv(model, &chunk));
    } else if (memcmp(chunk.tag, "VRTS", 4) == 0) {
      DATAMUNGE_TRY(read_vertices(model, &chunk, palette, colors));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Finds the next complete triangle whose vertex indices lie in the model. */
static int
next_triangle(const datamunge_cad_M3dModel* model, m3d_cursor* cursor, m3d_corner out[3]) {
  while (1) {
    if (!cursor->remaining) {
      m3d_chunk chunk;
      if (!next_chunk(model, &cursor->chunk, &chunk))
        return 0;
      if (memcmp(chunk.tag, "MESH", 4) != 0 || !chunk.size)
        continue;
      cursor->data      = chunk.data;
      cursor->remaining = chunk.size;
    }
    const unsigned control = *cursor->data++;
    --cursor->remaining;
    const unsigned corners = control >> 4;
    if (corners == 0) {
      if (model->widths.string > cursor->remaining) {
        cursor->remaining = 0;
      } else {
        cursor->data += model->widths.string;
        cursor->remaining -= model->widths.string;
      }
      continue;
    }
    if (corners != 3) {
      cursor->remaining = 0;
      continue;
    }

    const size_t vertex = model->widths.vertex;
    const size_t uv     = control & 1 ? model->widths.uv : 0;
    const size_t normal = control & 2 ? vertex : 0;
    const size_t stride = vertex + uv + normal + (control & 4 ? vertex : 0);
    if (cursor->remaining < 3 * stride) {
      cursor->remaining = 0;
      continue;
    }
    int valid = 1;
    for (size_t j = 0; j < 3; ++j) {
      const unsigned char* data = cursor->data + j * stride;
      out[j]                    = (m3d_corner){read_index(data, vertex),
                                               read_index(data + vertex, uv),
                                               read_index(data + vertex + uv, normal)};
      if (out[j].vertex == UINT32_MAX || out[j].vertex >= model->vertex_count)
        valid = 0;
    }
    cursor->data += 3 * stride;
    cursor->remaining -= 3 * stride;
    if (valid)
      return 1;
  }
}

/** @brief Counts usable triangles before the caller allocates its vertex arrays. */
static datamunge_status count_triangles(datamunge_cad_M3dModel* model) {
  if (!model->vertex_count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no triangle mesh data");
  m3d_cursor cursor = {.chunk = model->first};
  m3d_corner face[3];
  while (next_triangle(model, &cursor, face))
    ++model->triangles;
  if (!model->triangles)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no usable triangles");
  if (model->triangles > INT_MAX / 3 || model->triangles > SIZE_MAX / 9 / sizeof(float))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "M3D mesh is too large");
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_cad_m3d_parse(const unsigned char* data, size_t size, datamunge_cad_M3dModel** out) {
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing M3D input or output storage");
  datamunge_cad_M3dModel* model = datamunge_calloc(1, sizeof(*model));
  if (!model)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate M3D handle");
  datamunge_status status = read_body(data, size, model);
  if (status == DATAMUNGE_OK)
    status = read_head(model);
  if (status == DATAMUNGE_OK)
    status = read_attributes(model);
  if (status == DATAMUNGE_OK)
    status = count_triangles(model);
  if (status == DATAMUNGE_OK)
    *out = model;
  else
    datamunge_cad_m3d_free(model);
  return status;
}

datamunge_status datamunge_cad_m3d_load(const char* path, datamunge_cad_M3dModel** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing M3D path or output");
  unsigned char* bytes;
  size_t         size;
  DATAMUNGE_TRY(datamunge_file_read_all(path, "M3D import", &bytes, &size));
  const datamunge_status status = datamunge_cad_m3d_parse(bytes, size, out);
  if (status == DATAMUNGE_OK && !(*out)->owned)
    (*out)->owned = bytes;
  else
    datamunge_free(bytes);
  return status;
}

void datamunge_cad_m3d_free(datamunge_cad_M3dModel* model) {
  if (!model)
    return;
  datamunge_free(model->owned);
  datamunge_free(model->vertices);
  datamunge_free(model->uv);
  datamunge_free(model);
}

size_t datamunge_cad_m3d_vertices(const datamunge_cad_M3dModel* model) {
  return model->triangles * 3;
}

/** @brief Uses the legacy normalized winding cross product for a face normal. */
static void flat_normal(const float* positions, float out[3]) {
  const float ax     = positions[3] - positions[0];
  const float ay     = positions[4] - positions[1];
  const float az     = positions[5] - positions[2];
  const float bx     = positions[6] - positions[0];
  const float by     = positions[7] - positions[1];
  const float bz     = positions[8] - positions[2];
  out[0]             = ay * bz - az * by;
  out[1]             = az * bx - ax * bz;
  out[2]             = ax * by - ay * bx;
  const float length = sqrtf(out[0] * out[0] + out[1] * out[1] + out[2] * out[2]);
  if (length != 0.0f) {
    const float scale = 1.0f / length;
    for (int axis = 0; axis < 3; ++axis)
      out[axis] *= scale;
  }
}

datamunge_status datamunge_cad_m3d_fill(
    const datamunge_cad_M3dModel* model,
    float*                        positions,
    float*                        uv,
    float*                        normals,
    unsigned char*                colors) {
  if (!model || !positions || !uv || !normals || !colors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing M3D mesh output storage");

  m3d_cursor cursor = {.chunk = model->first};
  m3d_corner face[3];
  while (next_triangle(model, &cursor, face)) {
    for (size_t j = 0; j < 3; ++j) {
      const m3d_vertex* vertex = &model->vertices[face[j].vertex];
      for (size_t axis = 0; axis < 3; ++axis)
        positions[j * 3 + axis] = vertex->xyz[axis] * model->scale;
      memcpy(colors + j * 4, vertex->rgba, 4);
      const uint32_t ti = face[j].uv;
      if (ti != UINT32_MAX && ti < model->uv_count) {
        uv[j * 2]     = model->uv[ti].u;
        uv[j * 2 + 1] = 1.0f - model->uv[ti].v;
      } else {
        uv[j * 2] = uv[j * 2 + 1] = 0.0f;
      }
    }
    float flat[3];
    flat_normal(positions, flat);
    for (size_t j = 0; j < 3; ++j) {
      const uint32_t ni = face[j].normal;
      const float*   direction =
          ni != UINT32_MAX && ni < model->vertex_count ? model->vertices[ni].xyz : flat;
      memcpy(normals + j * 3, direction, sizeof(flat));
    }
    positions += 9;
    uv += 6;
    normals += 9;
    colors += 12;
  }
  return DATAMUNGE_OK;
}
