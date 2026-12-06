/** @file model_iqm.h
 *  @brief Private IQM version-2 static mesh importer.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_IQM_H
#define DATAMUNGE_CAD_DETAIL_MODEL_IQM_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Validated IQM file and its mesh tables. */
typedef struct datamunge_cad_IqmModel datamunge_cad_IqmModel;

/** @brief Geometry counts and available attributes of one mesh. */
typedef struct datamunge_cad_IqmMeshInfo {
  size_t vertices;    /**< Number of vertices in the mesh. */
  size_t triangles;   /**< Number of indexed triangles. */
  int    has_uv;      /**< Whether float texture coordinates are present. */
  int    has_normals; /**< Whether float vertex normals are present. */
} datamunge_cad_IqmMeshInfo;

/** @brief Validates an IQM model and borrows its bytes.
 *  @param data Bytes to validate. Keep them unchanged until the returned handle is freed.
 *  @param size Number of bytes.
 *  @param out Receives a handle on success, released with datamunge_cad_iqm_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR on
 *          malformed or unsupported input, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_iqm_parse(const unsigned char* data, size_t size, datamunge_cad_IqmModel** out);

/** @brief Reads and validates an IQM file. The returned handle owns the file bytes.
 *  @param path NUL-terminated native narrow path.
 *  @param out Receives a handle on success, released with datamunge_cad_iqm_free().
 *  @return A parse status, or DATAMUNGE_IO_ERROR on read failure.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_iqm_load(const char* path, datamunge_cad_IqmModel** out);

/** @brief Releases a handle and its owned file bytes, if any. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_iqm_free(datamunge_cad_IqmModel* model);

/** @brief Returns the number of meshes in a validated model. */
DATAMUNGE_C_API size_t datamunge_cad_iqm_mesh_count(const datamunge_cad_IqmModel* model);

/** @brief Describes a mesh without expanding its arrays.
 *  @param model Validated IQM handle.
 *  @param index Zero-based mesh index.
 *  @param info Receives the geometry counts and flags on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OUT_OF_RANGE.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_iqm_mesh_info(
    const datamunge_cad_IqmModel* model,
    size_t                        index,
    datamunge_cad_IqmMeshInfo*    info);

/** @brief Copies the mesh geometry into caller-provided, nonoverlapping arrays.
 *  @param model Validated IQM handle.
 *  @param index Zero-based mesh index.
 *  @param positions Writable storage for three floats per vertex.
 *  @param uv Optional storage for two floats per vertex when UVs are present.
 *  @param normals Optional storage for three floats per vertex when normals are present.
 *  @param indices Writable storage for three local indices per triangle.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OUT_OF_RANGE.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_iqm_mesh_fill(
    const datamunge_cad_IqmModel* model,
    size_t                        index,
    float*                        positions,
    float*                        uv,
    float*                        normals,
    uint32_t*                     indices);

DATAMUNGE_C_END

#endif
