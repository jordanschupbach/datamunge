/** @file model_m3d.h
 *  @brief Private Model 3D static triangle importer for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_M3D_H
#define DATAMUNGE_CAD_DETAIL_MODEL_M3D_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Validated M3D triangle model and its vertex attributes. */
typedef struct datamunge_cad_M3dModel datamunge_cad_M3dModel;

/** @brief Parses a raw or zlib-compressed M3D body.
 *  @param data Borrowed file bytes. Keep them unchanged until the handle is freed.
 *  @param size Number of bytes.
 *  @param out Receives the model on success. Release it with datamunge_cad_m3d_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for invalid
 *          or unsupported input, DATAMUNGE_NO_MEMORY, or DATAMUNGE_LENGTH_ERROR.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_m3d_parse(const unsigned char* data, size_t size, datamunge_cad_M3dModel** out);

/** @brief Reads and parses a complete M3D file.
 *  @param path NUL-terminated native narrow path.
 *  @param out Receives a model that owns any retained file storage.
 *  @return A parse status or DATAMUNGE_IO_ERROR on a read failure.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_m3d_load(const char* path, datamunge_cad_M3dModel** out);

/** @brief Releases model storage. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_m3d_free(datamunge_cad_M3dModel* model);

/** @brief Returns the number of vertices in the flattened triangle mesh. */
DATAMUNGE_C_API size_t datamunge_cad_m3d_vertices(const datamunge_cad_M3dModel* model);

/** @brief Writes triangles into caller-owned arrays with the CAD importer's attribute defaults.
 *  @param model Validated model.
 *  @param positions Writable storage for three floats per vertex.
 *  @param uv Writable storage for two floats per vertex.
 *  @param normals Writable storage for three floats per vertex.
 *  @param colors Writable storage for four RGBA bytes per vertex.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing storage.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_m3d_fill(
    const datamunge_cad_M3dModel* model,
    float*                        positions,
    float*                        uv,
    float*                        normals,
    unsigned char*                colors);

DATAMUNGE_C_END

#endif
