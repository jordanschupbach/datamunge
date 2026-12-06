/** @file model_gltf.h
 *  @brief Private glTF 2.0 geometry and material importer for CAD.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_GLTF_H
#define DATAMUNGE_CAD_DETAIL_MODEL_GLTF_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Decoded glTF mesh instances and their resolved materials. */
typedef struct datamunge_cad_GltfModel datamunge_cad_GltfModel;

/** @brief A borrowed triangle list with the scene node's transform applied. */
typedef struct datamunge_cad_GltfMesh {
  size_t vertices;        /**< Flattened vertex count, a multiple of three. */
  const float* positions; /**< Three consecutive floats per vertex. */
  const float* normals;   /**< Three floats per vertex, defaulting to (0, 1, 0). */
  const float* uv;        /**< Two floats per vertex, defaulting to (0, 0). */
  size_t material;        /**< Index in the model's resolved material array. */
} datamunge_cad_GltfMesh;

/** @brief An optional borrowed, tightly packed RGBA8 texture. */
typedef struct datamunge_cad_GltfTexture {
  const unsigned char* pixels; /**< Row-major RGBA8 bytes, or NULL if absent. */
  int width;                    /**< Width in pixels. */
  int height;                   /**< Height in pixels. */
} datamunge_cad_GltfTexture;

/** @brief One resolved glTF material. */
typedef struct datamunge_cad_GltfMaterial {
  unsigned char color[4];           /**< RGBA tint, opaque white by default. */
  float roughness;                 /**< Scalar roughness, 1 by default. */
  float metalness;                 /**< Scalar metalness, 1 by default. */
  datamunge_cad_GltfTexture albedo; /**< Optional base-color texture. */
  datamunge_cad_GltfTexture normal; /**< Optional normal map. */
} datamunge_cad_GltfMaterial;

/** @brief Parses glTF JSON or GLB bytes and loads referenced buffers and images.
 *  @param source Borrowed bytes, needed only until the call returns.
 *  @param path Document path used to resolve relative URIs and report errors.
 *  @param out Receives the owned model on success. Release with datamunge_cad_gltf_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed JSON,
 *          DATAMUNGE_RUNTIME_ERROR for missing triangles, or an allocation or size error.
 *  @see https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_gltf_parse(
    datamunge_text source, const char* path, datamunge_cad_GltfModel** out);

/** @brief Detects and parses a glTF document from a native narrow file path.
 *  @param path NUL-terminated path.
 *  @param out Receives the model on success. Release with datamunge_cad_gltf_free().
 *  @return The parse status or DATAMUNGE_IO_ERROR if the file cannot be read.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_gltf_load(const char* path, datamunge_cad_GltfModel** out);

/** @brief Releases a native model. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_gltf_free(datamunge_cad_GltfModel* model);

/** @brief Returns the number of triangle lists in the imported scene. */
DATAMUNGE_C_API size_t datamunge_cad_gltf_mesh_count(const datamunge_cad_GltfModel* model);

/** @brief Borrows a mesh view valid until the model is released.
 *  @param model Imported model.
 *  @param index Mesh index.
 *  @return View, or NULL when the index is outside the model.
 */
DATAMUNGE_C_API const datamunge_cad_GltfMesh* datamunge_cad_gltf_mesh(
    const datamunge_cad_GltfModel* model, size_t index);

/** @brief Returns the number of distinct resolved material slots. */
DATAMUNGE_C_API size_t datamunge_cad_gltf_material_count(const datamunge_cad_GltfModel* model);

/** @brief Borrows a material valid until the model is released.
 *  @param model Imported model.
 *  @param index Material slot.
 *  @return View, or NULL when the index is outside the model.
 */
DATAMUNGE_C_API const datamunge_cad_GltfMaterial* datamunge_cad_gltf_material(
    const datamunge_cad_GltfModel* model, size_t index);

DATAMUNGE_C_END
#endif
