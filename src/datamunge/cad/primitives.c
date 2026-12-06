// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file primitives.c
 *  @brief Indexed triangle generation for CAD primitives in caller-owned arrays.
 */
#include "detail/primitives.h"

#include <limits.h>
#include <stdint.h>

/* Keep the individually rounded operations of the CAD C++ entry points. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__) && !defined(__TINYC__)
#pragma GCC optimize ("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "detail/vecmath.h"

/** @brief Tracks the next vertex and triangle within validated mesh storage. */
typedef struct PrimitiveWriter {
  const datamunge_cad_PrimitiveBuffers* buffers; /**< Caller-owned arrays. */
  int vertex;   /**< Next vertex tuple. */
  int triangle; /**< Next index triple. */
} PrimitiveWriter;

/** @brief Reports sizes that cannot fit the mesh representation. */
static datamunge_status size_error(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD primitive mesh too large");
}

/** @brief Verifies both output capacities before publishing counts or writing any geometry. */
static datamunge_status prepare(size_t vertices, size_t triangles,
                                const datamunge_cad_PrimitiveBuffers* buffers,
                                datamunge_cad_PrimitiveCounts* counts) {
  if (vertices > INT_MAX || triangles > INT_MAX || vertices > SIZE_MAX / 3 / sizeof(float) ||
      triangles > SIZE_MAX / 3 / sizeof(unsigned int)) {
    return size_error();
  }
  if (!counts || (buffers && (!buffers->positions || !buffers->normals || !buffers->uv ||
      !buffers->indices || buffers->capacity.vertices < vertices || buffers->capacity.triangles < triangles))) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing or short CAD primitive output");
  }
  *counts = (datamunge_cad_PrimitiveCounts){vertices, triangles};
  return DATAMUNGE_OK;
}

/** @brief Computes, checks, and publishes the counts for a rectangular grid. */
static datamunge_status prepare_grid(int rows, int columns, const datamunge_cad_PrimitiveBuffers* buffers,
                                     datamunge_cad_PrimitiveCounts* counts) {
  const size_t r = (size_t)rows;
  const size_t c = (size_t)columns;
  if (r + 1 > (size_t)INT_MAX / (c + 1) || r > (size_t)INT_MAX / 2 / c) return size_error();
  return prepare((r + 1) * (c + 1), r * c * 2, buffers, counts);
}

/** @brief Computes, checks, and publishes counts for one capped radial primitive. */
static datamunge_status prepare_radial(int slices, int extra_vertices, int triangles_per_slice,
                                       const datamunge_cad_PrimitiveBuffers* buffers,
                                       datamunge_cad_PrimitiveCounts* counts) {
  if (slices > (INT_MAX - extra_vertices) / 4) return size_error();
  return prepare((size_t)slices * 4 + (size_t)extra_vertices,
                 (size_t)slices * (size_t)triangles_per_slice, buffers, counts);
}

/** @brief Stores one position, normal and UV at the next vertex. */
static inline void vertex(PrimitiveWriter* writer, datamunge_cad_Vector3 p, datamunge_cad_Vector3 n, float u, float v) {
  const size_t i = (size_t)writer->vertex++;
  float* position = writer->buffers->positions + i * 3;
  float* normal = writer->buffers->normals + i * 3;
  float* uv = writer->buffers->uv + i * 2;
  position[0] = p.x;
  position[1] = p.y;
  position[2] = p.z;
  normal[0] = n.x;
  normal[1] = n.y;
  normal[2] = n.z;
  uv[0] = u;
  uv[1] = v;
}

/** @brief Appends a triangle with the requested winding and cyclic index order. */
static inline void triangle(PrimitiveWriter* writer, int a, int b, int c) {
  unsigned int* indices = writer->buffers->indices + (size_t)writer->triangle++ * 3;
  indices[0] = (unsigned int)a;
  indices[1] = (unsigned int)b;
  indices[2] = (unsigned int)c;
}

/** @brief Emits the indexed triangles of a rectangular vertex grid. */
static void grid_triangles(PrimitiveWriter* writer, int rows, int columns, int reverse) {
  const int stride = columns + 1;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < columns; ++col) {
      const int i0 = row * stride + col;
      const int i1 = i0 + 1;
      const int i2 = i0 + stride;
      const int i3 = i2 + 1;
      if (reverse) {
        triangle(writer, i0, i1, i2);
        triangle(writer, i1, i3, i2);
      } else {
        triangle(writer, i0, i2, i1);
        triangle(writer, i1, i2, i3);
      }
    }
  }
}

/** @brief Returns the angle of a circular segment in radians. */
static inline float angle(int segment, int slices) {
  return 2.0f * DATAMUNGE_CAD_PI * (float)segment / (float)slices;
}

/** @brief Emits a disk with a center vertex followed by a seam-duplicated rim. */
static void cap(PrimitiveWriter* writer, float radius, float y, int slices, int top) {
  const datamunge_cad_Vector3 normal = {0, top ? 1.0f : -1.0f, 0};
  const int center = writer->vertex;
  const int start = center + 1;
  vertex(writer, (datamunge_cad_Vector3){0, y, 0}, normal, 0.5f, 0.5f);
  for (int s = 0; s <= slices; ++s) {
    const float a = angle(s, slices);
    const float x = cosf(a);
    const float z = sinf(a);
    vertex(writer, (datamunge_cad_Vector3){x * radius, y, z * radius}, normal, x * 0.5f + 0.5f, z * 0.5f + 0.5f);
  }
  for (int s = 0; s < slices; ++s) {
    if (top) triangle(writer, center, start + s, start + s + 1);
    else triangle(writer, center, start + s + 1, start + s);
  }
}

/** @brief Basis for one face of the box. */
typedef struct BoxFace {
  datamunge_cad_Vector3 normal; /**< Outward unit normal. */
  datamunge_cad_Vector3 u_dir;  /**< U texture direction. */
  datamunge_cad_Vector3 v_dir;  /**< V texture direction. */
} BoxFace;

/** @brief Scales the three axis-aligned face basis components independently. */
static datamunge_cad_Vector3 scale_by_half(datamunge_cad_Vector3 v, datamunge_cad_Vector3 half) {
  const datamunge_cad_Vector3 result = {v.x * half.x, v.y * half.y, v.z * half.z};
  return result;
}

datamunge_status datamunge_cad_primitive_cube(float width, float height, float length,
                                              const datamunge_cad_PrimitiveBuffers* buffers,
                                              datamunge_cad_PrimitiveCounts* counts) {
  DATAMUNGE_TRY(prepare(24, 12, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  const BoxFace faces[] = {
      {{ 0, 0, 1}, { 1, 0, 0}, {0, 1, 0}},
      {{ 0, 0,-1}, {-1, 0, 0}, {0, 1, 0}},
      {{ 1, 0, 0}, { 0, 0,-1}, {0, 1, 0}},
      {{-1, 0, 0}, { 0, 0, 1}, {0, 1, 0}},
      {{ 0, 1, 0}, { 1, 0, 0}, {0, 0,-1}},
      {{ 0,-1, 0}, { 1, 0, 0}, {0, 0, 1}},
  };
  const datamunge_cad_Vector3 half = {width * 0.5f, height * 0.5f, length * 0.5f};
  PrimitiveWriter out = {buffers, 0, 0};
  for (size_t i = 0; i < sizeof(faces) / sizeof(faces[0]); ++i) {
    const BoxFace* face = &faces[i];
    const datamunge_cad_Vector3 center = scale_by_half(face->normal, half);
    const datamunge_cad_Vector3 u = scale_by_half(face->u_dir, half);
    const datamunge_cad_Vector3 v = scale_by_half(face->v_dir, half);
    const datamunge_cad_Vector3 left = datamunge_cad_Vector3Subtract(center, u);
    const datamunge_cad_Vector3 right = datamunge_cad_Vector3Add(center, u);
    const int base = out.vertex;
    vertex(&out, datamunge_cad_Vector3Subtract(left, v), face->normal, 0, 0);
    vertex(&out, datamunge_cad_Vector3Subtract(right, v), face->normal, 1, 0);
    vertex(&out, datamunge_cad_Vector3Add(right, v), face->normal, 1, 1);
    vertex(&out, datamunge_cad_Vector3Add(left, v), face->normal, 0, 1);
    triangle(&out, base, base + 1, base + 2);
    triangle(&out, base, base + 2, base + 3);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_primitive_sphere(float radius, int rings, int slices,
                                                const datamunge_cad_PrimitiveBuffers* buffers,
                                                datamunge_cad_PrimitiveCounts* counts) {
  if (rings < 2) rings = 2;
  if (slices < 3) slices = 3;
  DATAMUNGE_TRY(prepare_grid(rings, slices, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  PrimitiveWriter out = {buffers, 0, 0};
  for (int r = 0; r <= rings; ++r) {
    const float v = (float)r / (float)rings;
    const float lat = DATAMUNGE_CAD_PI * (-0.5f + v);
    const float cos_lat = cosf(lat);
    const float sin_lat = sinf(lat);
    for (int s = 0; s <= slices; ++s) {
      const float lon = angle(s, slices);
      const datamunge_cad_Vector3 n = {cos_lat * cosf(lon), sin_lat, cos_lat * sinf(lon)};
      vertex(&out, datamunge_cad_Vector3Scale(n, radius), n, (float)s / (float)slices, v);
    }
  }
  grid_triangles(&out, rings, slices, 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_primitive_cylinder(float radius, float height, int slices,
                                                  const datamunge_cad_PrimitiveBuffers* buffers,
                                                  datamunge_cad_PrimitiveCounts* counts) {
  if (slices < 3) slices = 3;
  DATAMUNGE_TRY(prepare_radial(slices, 6, 4, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  PrimitiveWriter out = {buffers, 0, 0};
  for (int s = 0; s <= slices; ++s) {
    const float a = angle(s, slices);
    const datamunge_cad_Vector3 n = {cosf(a), 0, sinf(a)};
    const float u = (float)s / (float)slices;
    vertex(&out, (datamunge_cad_Vector3){n.x * radius, 0, n.z * radius}, n, u, 1);
    vertex(&out, (datamunge_cad_Vector3){n.x * radius, height, n.z * radius}, n, u, 0);
  }
  for (int s = 0; s < slices; ++s) {
    const int i = s * 2;
    triangle(&out, i, i + 2, i + 1);
    triangle(&out, i + 1, i + 2, i + 3);
  }
  cap(&out, radius, 0, slices, 0);
  cap(&out, radius, height, slices, 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_primitive_cone(float radius, float height, int slices,
                                              const datamunge_cad_PrimitiveBuffers* buffers,
                                              datamunge_cad_PrimitiveCounts* counts) {
  if (slices < 3) slices = 3;
  DATAMUNGE_TRY(prepare_radial(slices, 2, 2, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  PrimitiveWriter out = {buffers, 0, 0};
  const datamunge_cad_Vector3 apex = {0, height, 0};
  for (int s = 0; s < slices; ++s) {
    const float a0 = angle(s, slices);
    const float a1 = angle(s + 1, slices);
    const datamunge_cad_Vector3 p0 = {cosf(a0) * radius, 0, sinf(a0) * radius};
    const datamunge_cad_Vector3 p1 = {cosf(a1) * radius, 0, sinf(a1) * radius};
    const datamunge_cad_Vector3 edge = datamunge_cad_Vector3Subtract(p1, p0);
    const datamunge_cad_Vector3 slope = datamunge_cad_Vector3Subtract(apex, p0);
    const datamunge_cad_Vector3 n = datamunge_cad_Vector3Normalize(datamunge_cad_Vector3CrossProduct(edge, slope));
    const int base = out.vertex;
    vertex(&out, p0, n, (float)s / (float)slices, 1);
    vertex(&out, p1, n, (float)(s + 1) / (float)slices, 1);
    vertex(&out, apex, n, ((float)s + 0.5f) / (float)slices, 0);
    triangle(&out, base, base + 1, base + 2);
  }
  cap(&out, radius, 0, slices, 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_primitive_plane(float width, float length, int res_x, int res_z,
                                               const datamunge_cad_PrimitiveBuffers* buffers,
                                               datamunge_cad_PrimitiveCounts* counts) {
  if (res_x < 1) res_x = 1;
  if (res_z < 1) res_z = 1;
  DATAMUNGE_TRY(prepare_grid(res_z, res_x, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  const datamunge_cad_Vector3 normal = {0, 1, 0};
  PrimitiveWriter out = {buffers, 0, 0};
  for (int z = 0; z <= res_z; ++z) {
    const float v = (float)z / (float)res_z;
    const float pz = (v - 0.5f) * length;
    for (int x = 0; x <= res_x; ++x) {
      const float u = (float)x / (float)res_x;
      const float px = (u - 0.5f) * width;
      vertex(&out, (datamunge_cad_Vector3){px, 0, pz}, normal, u, v);
    }
  }
  grid_triangles(&out, res_z, res_x, 0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_primitive_torus(float radius, float size, int rad_seg, int sides,
                                               const datamunge_cad_PrimitiveBuffers* buffers,
                                               datamunge_cad_PrimitiveCounts* counts) {
  if (rad_seg < 3) rad_seg = 3;
  if (sides < 3) sides = 3;
  DATAMUNGE_TRY(prepare_grid(rad_seg, sides, buffers, counts));
  if (!buffers) return DATAMUNGE_OK;

  PrimitiveWriter out = {buffers, 0, 0};
  for (int i = 0; i <= rad_seg; ++i) {
    const float u = angle(i, rad_seg);
    const float cos_u = cosf(u);
    const float sin_u = sinf(u);
    const datamunge_cad_Vector3 center = {cos_u * radius, 0, sin_u * radius};
    const float tex_u = (float)i / (float)rad_seg;
    for (int j = 0; j <= sides; ++j) {
      const float v = angle(j, sides);
      const float cos_v = cosf(v);
      const datamunge_cad_Vector3 direction = {cos_u * cos_v, sinf(v), sin_u * cos_v};
      const datamunge_cad_Vector3 p = datamunge_cad_Vector3Add(center, datamunge_cad_Vector3Scale(direction, size));
      vertex(&out, p, direction, tex_u, (float)j / (float)sides);
    }
  }
  grid_triangles(&out, rad_seg, sides, 1);
  return DATAMUNGE_OK;
}
