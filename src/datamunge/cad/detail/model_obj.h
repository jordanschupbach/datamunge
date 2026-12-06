/** @file model_obj.h
 *  @brief Private Wavefront OBJ geometry and diffuse material importing for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_OBJ_H
#define DATAMUNGE_CAD_DETAIL_MODEL_OBJ_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Parsed geometry and the optional diffuse material for one OBJ mesh. */
typedef struct datamunge_cad_ObjModel datamunge_cad_ObjModel;

/** @brief Borrowed material properties owned by an OBJ model. */
typedef struct datamunge_cad_ObjMaterial {
  unsigned char        color[4]; /**< Diffuse RGBA tint, opaque white by default. */
  const unsigned char* pixels;   /**< Tightly packed RGBA8 diffuse texture, or NULL. */
  int                  width;    /**< Texture width, or zero without a texture. */
  int                  height;   /**< Texture height, or zero without a texture. */
} datamunge_cad_ObjMaterial;

/** @brief Parses OBJ geometry from bytes, using the default material.
 *  @param data Borrowed OBJ text, needed only until the call returns.
 *  @param size Number of readable bytes.
 *  @param out Receives a handle on success. Release it with datamunge_cad_obj_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR for no faces,
 *          DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_obj_parse(const char* data, size_t size, datamunge_cad_ObjModel** out);

/** @brief Reads an OBJ and resolves its first material's diffuse properties.
 *  @param path NUL-terminated native narrow path. Companion paths resolve relative to their files.
 *  @param out Receives the model on success. Missing materials or textures use the legacy fallback.
 *  @return The parse status, a file-read error, or an allocation or size status.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_obj_load(const char* path, datamunge_cad_ObjModel** out);

/** @brief Releases model storage. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_obj_free(datamunge_cad_ObjModel* model);

/** @brief Returns the number of vertices in the flattened triangle mesh. */
DATAMUNGE_C_API size_t datamunge_cad_obj_vertices(const datamunge_cad_ObjModel* model);

/** @brief Returns the tint and texture view, valid while the model is alive. */
DATAMUNGE_C_API datamunge_cad_ObjMaterial
datamunge_cad_obj_material(const datamunge_cad_ObjModel* model);

/** @brief Expands fan-triangulated faces into caller-owned arrays.
 *  @param model Parsed model.
 *  @param positions Writable storage for three floats per vertex.
 *  @param uv Writable storage for two floats per vertex.
 *  @param normals Writable storage for three floats per vertex.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for missing storage.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_obj_fill(
    const datamunge_cad_ObjModel* model,
    float*                        positions,
    float*                        uv,
    float*                        normals);

DATAMUNGE_C_END

#endif
