/** @file model_vox.h
 *  @brief Private MagicaVoxel mesh extraction for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_VOX_H
#define DATAMUNGE_CAD_DETAIL_MODEL_VOX_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validated VOX model data and its nonempty mesh descriptors. */
typedef struct datamunge_cad_VoxModel datamunge_cad_VoxModel;

/** @brief Reads the legacy flat VOX model and palette chunks.
 *  @param data Borrowed file contents. Keep them unchanged until the handle is freed.
 *  @param size Number of available bytes.
 *  @param out Receives a handle on success, released with datamunge_cad_vox_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR on malformed
 *          or empty models, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_vox_parse(const unsigned char* data, size_t size, datamunge_cad_VoxModel** out);

/** @brief Reads and parses a VOX file, transferring ownership of its input to the handle.
 *  @param path NUL-terminated native narrow file path.
 *  @param out Receives a handle on success, released with datamunge_cad_vox_free().
 *  @return A parse status, or DATAMUNGE_IO_ERROR if reading fails.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_vox_load(const char* path, datamunge_cad_VoxModel** out);

/** @brief Releases a model and its owned bytes, if any. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_vox_free(datamunge_cad_VoxModel* model);

/** @brief Returns the number of nonempty triangle meshes in the model. */
DATAMUNGE_C_API size_t datamunge_cad_vox_mesh_count(const datamunge_cad_VoxModel* model);

/** @brief Returns the vertex count for an unindexed triangle mesh.
 *  @param model Validated VOX handle.
 *  @param index Zero-based mesh index.
 *  @param count Receives the vertex count on success. It is three times the triangle count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_OUT_OF_RANGE.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_vox_mesh_vertices(const datamunge_cad_VoxModel* model, size_t index, size_t* count);

/** @brief Writes faces touching empty space into caller-owned arrays, in CAD Y-up coordinates.
 *  @param model Validated VOX handle.
 *  @param index Zero-based mesh index.
 *  @param positions Writable storage for three floats per vertex.
 *  @param normals Writable storage for three floats per vertex.
 *  @param colors Writable storage for four RGBA bytes per vertex.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OUT_OF_RANGE, or
 * DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_vox_mesh_fill(
    const datamunge_cad_VoxModel* model,
    size_t                        index,
    float*                        positions,
    float*                        normals,
    unsigned char*                colors);

DATAMUNGE_C_END

#endif
