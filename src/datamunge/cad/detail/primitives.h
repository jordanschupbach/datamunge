/** @file primitives.h
 *  @brief Private C mesh generators for indexed CAD triangle primitives.
 */
#ifndef DATAMUNGE_CAD_DETAIL_PRIMITIVES_H
#define DATAMUNGE_CAD_DETAIL_PRIMITIVES_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Array sizes in vertices and triangles. */
typedef struct datamunge_cad_PrimitiveCounts {
  size_t vertices;  /**< Number of position, normal, and UV tuples. */
  size_t triangles; /**< Number of index triples. */
} datamunge_cad_PrimitiveCounts;

/** @brief Caller-owned mesh storage. The arrays must be writable and disjoint. */
typedef struct datamunge_cad_PrimitiveBuffers {
  float* positions;               /**< Three floats per available vertex. */
  float* normals;                 /**< Three floats per available vertex. */
  float* uv;                      /**< Two floats per available vertex. */
  unsigned int* indices;          /**< Three zero-based indices per available triangle. */
  datamunge_cad_PrimitiveCounts capacity; /**< Available vertices and triangles in the arrays. */
} datamunge_cad_PrimitiveBuffers;

/** @brief Generates a box centered at the origin with independent face vertices.
 *  @param width X-axis extent.
 *  @param height Y-axis extent.
 *  @param length Z-axis extent.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_cube(
    float width, float height, float length, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

/** @brief Generates a latitude/longitude sphere centered at the origin.
 *  @param radius Sphere radius.
 *  @param rings Latitude segments, clamped to at least two.
 *  @param slices Longitude segments, clamped to at least three.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays,
 *          or DATAMUNGE_LENGTH_ERROR if the sizes cannot be represented.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_sphere(
    float radius, int rings, int slices, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

/** @brief Generates a Y-axis cylinder with independent side and cap vertices.
 *  @param radius Cylinder radius.
 *  @param height Distance from the base at Y=0 to the top cap.
 *  @param slices Circular segments, clamped to at least three.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays,
 *          or DATAMUNGE_LENGTH_ERROR if the sizes cannot be represented.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_cylinder(
    float radius, float height, int slices, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

/** @brief Generates a capped Y-axis cone with one flat normal per side triangle.
 *  @param radius Base radius.
 *  @param height Distance from the base at Y=0 to the apex.
 *  @param slices Circular segments, clamped to at least three.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays,
 *          or DATAMUNGE_LENGTH_ERROR if the sizes cannot be represented.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_cone(
    float radius, float height, int slices, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

/** @brief Generates a triangulated, upward-facing XZ plane centered at the origin.
 *  @param width X-axis extent.
 *  @param length Z-axis extent.
 *  @param res_x X-axis segments, clamped to at least one.
 *  @param res_z Z-axis segments, clamped to at least one.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays,
 *          or DATAMUNGE_LENGTH_ERROR if the sizes cannot be represented.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_plane(
    float width, float length, int res_x, int res_z, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

/** @brief Generates an XZ-plane torus from a rectangular grid with duplicated seams.
 *  @param radius Distance from the center to the tube axis.
 *  @param size Tube radius.
 *  @param rad_seg Segments of the outer circle, clamped to at least three.
 *  @param sides Segments of the tube, clamped to at least three.
 *  @param buffers Output arrays, or NULL to query sizes alone.
 *  @param counts Receives the required sizes on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing counts or short or missing arrays,
 *          or DATAMUNGE_LENGTH_ERROR if the sizes cannot be represented.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_primitive_torus(
    float radius, float size, int rad_seg, int sides, const datamunge_cad_PrimitiveBuffers* buffers,
    datamunge_cad_PrimitiveCounts* counts);

DATAMUNGE_C_END
#endif
