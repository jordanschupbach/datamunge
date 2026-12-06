/** @file blend.h
 *  @brief Blender mesh and texture import, plus the optional Blender CLI converter.
 */
#ifndef DATAMUNGE_CAD_BLEND_H
#define DATAMUNGE_CAD_BLEND_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Importer selection shared by callers that dispatch Blender imports. */
typedef enum datamunge_cad_BlendImporter {
  DATAMUNGE_CAD_BLEND_BUILTIN, /**< Read the file with the native importer. */
  DATAMUNGE_CAD_BLEND_AUTO,    /**< Try the native importer first, then the Blender CLI. */
  DATAMUNGE_CAD_BLEND_BLENDER  /**< Use the Blender CLI for conversion. */
} datamunge_cad_BlendImporter;

/** @brief Returns whether the final filename extension is ".blend", ignoring ASCII case. */
DATAMUNGE_C_API int datamunge_cad_is_blend_path(datamunge_text path);

/** @brief Sets the process-wide importer mode atomically. The initial mode is Builtin. */
DATAMUNGE_C_API void datamunge_cad_set_blend_importer(datamunge_cad_BlendImporter mode);

/** @brief Returns the process-wide importer mode. */
DATAMUNGE_C_API datamunge_cad_BlendImporter datamunge_cad_get_blend_importer(void);

/** @brief Parses "builtin" (or empty), "auto", or "blender".
 *  @param name Borrowed mode name.
 *  @param out Receives the corresponding mode. Left untouched for other names.
 *  @return Nonzero for a recognized name.
 */
DATAMUNGE_C_API int datamunge_cad_parse_blend_importer(
    datamunge_text               name,
    datamunge_cad_BlendImporter* out);

/** @brief Returns the static lowercase name of a mode, with "builtin" as the fallback. */
DATAMUNGE_C_API const char* datamunge_cad_blend_importer_name(datamunge_cad_BlendImporter mode);

/** @brief Owns decoded Blender objects, meshes, textures, and warnings. */
typedef struct datamunge_cad_BlendImport datamunge_cad_BlendImport;

/** @brief One imported mesh and the material applied to it. All pointers borrow from the import. */
typedef struct datamunge_cad_BlendMesh {
  const char*     name;          /**< NUL-terminated object and mesh name. */
  const float*    positions;     /**< Three world-space Y-up coordinates per vertex. */
  const float*    normals;       /**< Three Y-up normal components per vertex. */
  const float*    texcoords;     /**< Two UV coordinates per vertex or NULL when absent. */
  const uint32_t* indices;       /**< Three vertex indices per triangle. */
  size_t          vertex_count;  /**< Vertex count. */
  size_t          index_count;   /**< Triangle index count. */
  float           color[4];      /**< Base color in RGBA order. */
  float           roughness;     /**< Surface roughness. */
  float           metallic;      /**< Metallic factor. */
  int             texture_index; /**< Index into the imported textures, or -1. */
} datamunge_cad_BlendMesh;

/** @brief One texture. The strings and pixels borrow from the import. */
typedef struct datamunge_cad_BlendTexture {
  const char*          name;   /**< NUL-terminated image name. */
  int                  width;  /**< Image width in pixels. */
  int                  height; /**< Image height in pixels. */
  const unsigned char* pixels; /**< Row-major RGBA8 pixel data. */
} datamunge_cad_BlendTexture;

/** @brief Imports a Blender file using the built-in reader and image decoders.
 *  @param path NUL-terminated local filename.
 *  @param out Receives the owned import on success. Failure leaves it untouched.
 *  @return DATAMUNGE_OK, a read or parse error, DATAMUNGE_RUNTIME_ERROR for no geometry,
 *          or an allocation or size error. Unreadable images yield warnings and flat color.
 *  @par Example
 *  @code
 *  datamunge_cad_BlendImport* model = NULL;
 *  if (datamunge_cad_blend_import_load("chair.blend", &model) == DATAMUNGE_OK) {
 *    const size_t meshes = datamunge_cad_blend_import_mesh_count(model);
 *    (void)meshes;
 *    datamunge_cad_blend_import_free(model);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_blend_import_load(const char* path, datamunge_cad_BlendImport** out);

/** @brief Releases an import and all its borrowed views. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_blend_import_free(datamunge_cad_BlendImport* imported);

/** @brief Returns the number of imported meshes, or zero for NULL. */
DATAMUNGE_C_API size_t
datamunge_cad_blend_import_mesh_count(const datamunge_cad_BlendImport* imported);

/** @brief Borrows one indexed mesh or returns an empty view with no texture for an invalid index.
 */
DATAMUNGE_C_API datamunge_cad_BlendMesh
datamunge_cad_blend_import_mesh(const datamunge_cad_BlendImport* imported, size_t index);

/** @brief Returns the number of decoded textures, or zero for NULL. */
DATAMUNGE_C_API size_t
datamunge_cad_blend_import_texture_count(const datamunge_cad_BlendImport* imported);

/** @brief Borrows one texture or returns an empty view for an invalid index. */
DATAMUNGE_C_API datamunge_cad_BlendTexture
datamunge_cad_blend_import_texture(const datamunge_cad_BlendImport* imported, size_t index);

/** @brief Returns the number of geometry and texture warnings, or zero for NULL. */
DATAMUNGE_C_API size_t
datamunge_cad_blend_import_warning_count(const datamunge_cad_BlendImport* imported);

/** @brief Borrows one warning or returns NULL for an invalid index. */
DATAMUNGE_C_API const char* datamunge_cad_blend_import_warning(
    const datamunge_cad_BlendImport* imported,
    size_t                           index);

/** @brief Returns nonzero if an executable named blender is present on the supported platform's
 * PATH. */
DATAMUNGE_C_API int datamunge_cad_blender_available(void);

/** @brief Owns the argument strings and file paths for a prepared CLI conversion. */
typedef struct datamunge_cad_BlendConversion datamunge_cad_BlendConversion;

/** @brief Checks for Blender and prepares its script and output files without starting a process.
 *  @param path NUL-terminated Blender filename to convert.
 *  @param out Receives the owned conversion metadata. Failure leaves it untouched.
 *  @return DATAMUNGE_OK or an unsupported-platform, I/O, argument, or allocation error.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_blend_prepare_conversion(const char* path, datamunge_cad_BlendConversion** out);

/** @brief Borrows the NULL-terminated argument list to pass directly to a process runner. */
DATAMUNGE_C_API const char* const* datamunge_cad_blend_conversion_argv(
    const datamunge_cad_BlendConversion* job);

/** @brief Borrows the path of the temporary Blender script. */
DATAMUNGE_C_API const char* datamunge_cad_blend_conversion_script(
    const datamunge_cad_BlendConversion* job);

/** @brief Borrows the path of the temporary GLB output file. */
DATAMUNGE_C_API const char* datamunge_cad_blend_conversion_glb(
    const datamunge_cad_BlendConversion* job);

/** @brief Releases conversion metadata. Remove an abandoned job's files before releasing it. */
DATAMUNGE_C_API void datamunge_cad_blend_conversion_free(datamunge_cad_BlendConversion* job);

/** @brief Deletes the script and validates the converter exit code and nonempty output file.
 *  @param script_path NUL-terminated path of the prepared script.
 *  @param glb_path NUL-terminated output path. The file is removed on conversion failure.
 *  @param exit_code Exit code from the process runner.
 *  @param child_output Captured output, optionally empty.
 *  @param diagnostic Optional initialized text buffer to which the counted error message is
 * appended.
 *  @return DATAMUNGE_OK for a successful conversion or an error status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_finish_conversion(
    const char*            script_path,
    const char*            glb_path,
    int                    exit_code,
    datamunge_text         child_output,
    datamunge_text_buffer* diagnostic);

/** @brief Runs Blender synchronously without invoking a shell and finishes the conversion.
 *  @param path NUL-terminated filename to convert.
 *  @param out_glb_path Receives the allocated temporary output filename on success. Free the string
 *                     with datamunge_free() and remove the file when done.
 *  @param diagnostic Optional initialized text buffer to which the counted error message is
 * appended.
 *  @return DATAMUNGE_OK or an unsupported-platform, process, I/O, argument, or allocation error.
 *  @see datamunge_cad_blend_prepare_conversion(), datamunge_cad_blend_finish_conversion()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_convert(
    const char*            path,
    char**                 out_glb_path,
    datamunge_text_buffer* diagnostic);

DATAMUNGE_C_END

#endif
