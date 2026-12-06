/** @file blend_scene.h
 *  @brief Native operations used to extract Blender scene objects and materials.
 */
#ifndef DATAMUNGE_CAD_DETAIL_BLEND_SCENE_H
#define DATAMUNGE_CAD_DETAIL_BLEND_SCENE_H

#include "blend_file.h"

DATAMUNGE_C_BEGIN

/** @brief Cached world matrices for one parsed scene. */
typedef struct datamunge_cad_BlendTransforms datamunge_cad_BlendTransforms;

/** @brief Column-major object and normal transforms in Blender coordinates. */
typedef struct datamunge_cad_BlendTransform {
  double world[4][4];     /**< Position transform, indexed by column then row. */
  double normal[3][3];    /**< Cofactor transform, indexed by column then row. */
  int    reversed;        /**< Nonzero when a negative determinant reverses winding. */
  int unsupported_parent; /**< Nonzero when this traversal approximated a bone or vertex parent. */
} datamunge_cad_BlendTransform;

/** @brief Creates a matrix cache for the lifetime of a parsed scene.
 *  @param out Receives the owned cache on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_blend_transforms_create(datamunge_cad_BlendTransforms** out);

/** @brief Releases a transform cache. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_blend_transforms_free(datamunge_cad_BlendTransforms* cache);

/** @brief Resolves an object's saved transforms and parent chain.
 *  @param cache Matrix cache, used with a single parsed file.
 *  @param object Typed view of the saved Object.
 *  @param out Receives the transform on success.
 *  @return DATAMUNGE_OK or an argument, allocation, or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_transform(
    datamunge_cad_BlendTransforms* cache,
    datamunge_cad_BlendView        object,
    datamunge_cad_BlendTransform*  out);

/** @brief Saved material and its first supported base-color texture. */
typedef struct datamunge_cad_BlendMaterial {
  datamunge_text name;         /**< Display name borrowed from the parsed file. */
  float          color[4];     /**< Base color in RGBA order. */
  float          roughness;    /**< Surface roughness. */
  float          metallic;     /**< Metallic factor. */
  datamunge_text image_name;   /**< Image display name borrowed from the file. */
  char*          image_path;   /**< Resolved path, released with datamunge_free(). */
  datamunge_text image_packed; /**< Packed binary image borrowed from the file. */
} datamunge_cad_BlendMaterial;

/** @brief Reads material parameters from Blender Internal or supported shader nodes.
 *  @param material View of a Material, or empty for a linked external material.
 *  @param base_dir Directory used to resolve Blender's "//" image paths.
 *  @param out Receives the result on success. The caller frees its image path.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_material(
    datamunge_cad_BlendView      material,
    datamunge_text               base_dir,
    datamunge_cad_BlendMaterial* out);

/** @brief A parsed scene and the storage backing all of its views. */
typedef struct datamunge_cad_BlendScene datamunge_cad_BlendScene;

/** @brief An indexed triangle mesh for one object material slot. */
typedef struct datamunge_cad_BlendPart {
  const char*     name;         /**< Object name, with a slot suffix when split. */
  const float*    positions;    /**< Three Y-up world coordinates per vertex. */
  const float*    normals;      /**< Three Y-up normal coordinates per vertex. */
  const float*    texcoords;    /**< Two UV coordinates per vertex, or NULL. */
  const uint32_t* indices;      /**< Three indices per triangle. */
  size_t          vertex_count; /**< Number of vertices. */
  size_t          index_count;  /**< Number of triangle indices. */
  int             material;     /**< Index into the scene materials, or -1. */
} datamunge_cad_BlendPart;

/** @brief Borrowed arrays and metadata valid until the scene is destroyed. */
typedef struct datamunge_cad_BlendSceneData {
  int                            version;       /**< Blender file version. */
  const char*                    compression;   /**< Compression name, or an empty string. */
  int                            missing_types; /**< The file omits Object or Mesh from its SDNA. */
  const datamunge_cad_BlendPart* parts;         /**< Parts in object and material slot order. */
  size_t                         part_count;    /**< Number of parts. */
  const datamunge_cad_BlendMaterial* materials; /**< Materials in discovery order. */
  size_t                             material_count; /**< Number of materials. */
  const char* const*                 warnings;       /**< Distinct warnings in discovery order. */
  size_t                             warning_count;  /**< Number of warnings. */
} datamunge_cad_BlendSceneData;

/** @brief Parses a Blender container and extracts its scene.
 *  @param source Borrowed file bytes.
 *  @param base_dir Directory for resolving Blender relative image paths. Empty means ".".
 *  @param out Receives an owned scene on success, possibly with zero parts.
 *  @return DATAMUNGE_OK or a container, allocation, or size error; failure leaves the output
 * untouched.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_scene_parse(
    datamunge_text             source,
    datamunge_text             base_dir,
    datamunge_cad_BlendScene** out);

/** @brief Loads a Blender file and resolves its textures relative to its directory.
 *  @param path NUL-terminated file path.
 *  @param out Receives an owned scene on success, possibly with zero parts.
 *  @return The read, parse, or extraction status. Failure leaves @p out untouched.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_blend_scene_load(const char* path, datamunge_cad_BlendScene** out);

/** @brief Borrows the completed scene arrays. An empty scene can still have materials and warnings.
 *  @param scene Owned scene or NULL.
 *  @return Views valid until the scene is freed, or empty views for a NULL scene.
 */
DATAMUNGE_C_API datamunge_cad_BlendSceneData
datamunge_cad_blend_scene_data(const datamunge_cad_BlendScene* scene);

/** @brief Releases the scene and its backing file.
 *  @param scene Owned scene or NULL.
 */
DATAMUNGE_C_API void datamunge_cad_blend_scene_free(datamunge_cad_BlendScene* scene);

DATAMUNGE_C_END

#endif
