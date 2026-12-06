// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file blend.c
 *  @brief Native Blender mesh import and CLI conversion.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/cad/blend.h>
#include <limits.h>
#include <stdio.h>

#include "../base/platform/atomic.h"
#include "../base/platform/process.h"
#include "detail/blend_scene.h"
#include "detail/image_codec.h"

/** @brief Process-wide importer preference shared by native and C++ clients. */
static atomic_int importer = DATAMUNGE_CAD_BLEND_BUILTIN;

/** @brief Compares a counted name with a NUL-terminated literal. */
static int text_is(datamunge_text name, const char* expected) {
  const size_t size = strlen(expected);
  return name.size == size && (size == 0 || memcmp(name.data, expected, size) == 0);
}

int datamunge_cad_is_blend_path(datamunge_text path) {
  static const char extension[] = ".blend";
  const size_t      length      = sizeof(extension) - 1;
  if (!path.data || path.size < length)
    return 0;
  const char* suffix = path.data + path.size - length;
  for (size_t i = 0; i < length; ++i) {
    char c = suffix[i];
    if (c >= 'A' && c <= 'Z')
      c = (char)(c - 'A' + 'a');
    if (c != extension[i])
      return 0;
  }
  return 1;
}

void datamunge_cad_set_blend_importer(datamunge_cad_BlendImporter mode) {
  atomic_store(&importer, (int)mode);
}

datamunge_cad_BlendImporter datamunge_cad_get_blend_importer(void) {
  return (datamunge_cad_BlendImporter)atomic_load(&importer);
}

int datamunge_cad_parse_blend_importer(datamunge_text name, datamunge_cad_BlendImporter* out) {
  if (!out || (name.size && !name.data))
    return 0;
  if (!name.size || text_is(name, "builtin"))
    *out = DATAMUNGE_CAD_BLEND_BUILTIN;
  else if (text_is(name, "auto"))
    *out = DATAMUNGE_CAD_BLEND_AUTO;
  else if (text_is(name, "blender"))
    *out = DATAMUNGE_CAD_BLEND_BLENDER;
  else
    return 0;
  return 1;
}

const char* datamunge_cad_blend_importer_name(datamunge_cad_BlendImporter mode) {
  switch (mode) {
    case DATAMUNGE_CAD_BLEND_AUTO:
      return "auto";
    case DATAMUNGE_CAD_BLEND_BLENDER:
      return "blender";
    default:
      return "builtin";
  }
}

/** @brief Native geometry and its resolved material textures. */
struct datamunge_cad_BlendImport {
  datamunge_cad_BlendScene*    scene; /**< Owner of mesh geometry, materials, and warnings. */
  datamunge_cad_BlendSceneData data;  /**< Borrowed views of the scene. */
  int*                         material_textures; /**< Texture index per material, or -1. */
  datamunge_cad_BlendTexture*  textures;          /**< Owned decoded pixel buffers and names. */
  size_t                       texture_count;     /**< Number of initialized texture entries. */
  char**                       warnings;          /**< Owned texture warnings. */
  size_t                       warning_count;     /**< Number of texture warnings. */
};

void datamunge_cad_blend_import_free(datamunge_cad_BlendImport* imported) {
  if (!imported)
    return;
  for (size_t i = 0; i < imported->texture_count; ++i) {
    datamunge_free((void*)imported->textures[i].name);
    datamunge_free((void*)imported->textures[i].pixels);
  }
  for (size_t i = 0; i < imported->warning_count; ++i)
    datamunge_free(imported->warnings[i]);
  datamunge_free(imported->textures);
  datamunge_free(imported->warnings);
  datamunge_free(imported->material_textures);
  datamunge_cad_blend_scene_free(imported->scene);
  datamunge_free(imported);
}

/** @brief Preserves the legacy warning when a material's image cannot be decoded. */
static datamunge_status warn_texture(
    datamunge_cad_BlendImport*         imported,
    const datamunge_cad_BlendMaterial* material,
    datamunge_text                     path) {
  const datamunge_text  error  = datamunge_text_of(datamunge_last_error());
  datamunge_text_buffer buffer = {0};
  datamunge_text_append(&buffer, datamunge_text_of("material "));
  datamunge_text_append(&buffer, material->name);
  datamunge_text_append(&buffer, datamunge_text_of(": texture "));
  datamunge_text_append(&buffer, path.size ? path : material->image_name);
  datamunge_text_append(&buffer, datamunge_text_of(" not loaded ("));
  datamunge_text_append(&buffer, error);
  datamunge_text_append(&buffer, datamunge_text_of(")"));
  char* warning = NULL;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &warning));
  imported->warnings[imported->warning_count++] = warning;
  return DATAMUNGE_OK;
}

/** @brief Decodes the packed image first, then tries the saved path if required. */
static datamunge_status import_texture(datamunge_cad_BlendImport* imported, size_t material_index) {
  const datamunge_cad_BlendMaterial* material = &imported->data.materials[material_index];
  const datamunge_text               path     = datamunge_text_of(material->image_path);
  imported->material_textures[material_index] = -1;
  if (!path.size && !material->image_packed.size)
    return DATAMUNGE_OK;

  unsigned char*   pixels = NULL;
  int              width = 0, height = 0;
  datamunge_status status = DATAMUNGE_RUNTIME_ERROR;
  if (material->image_packed.size) {
    const unsigned char* bytes = (const unsigned char*)material->image_packed.data;
    status                     = datamunge_cad_image_decode(
        bytes, material->image_packed.size, &width, &height, &pixels, NULL);
    if (status == DATAMUNGE_LENGTH_ERROR)
      return status;
  }
  if (status != DATAMUNGE_OK && path.size) {
    status = datamunge_cad_image_decode_file(path.data, &width, &height, &pixels, NULL);
    if (status == DATAMUNGE_LENGTH_ERROR)
      return status;
  }
  if (status != DATAMUNGE_OK)
    return warn_texture(imported, material, path);

  char* name = NULL;
  if (material->image_name.size) {
    status = datamunge_text_dup(material->image_name, &name);
  } else {
    datamunge_text_buffer buffer = {0};
    datamunge_text_append(&buffer, material->name);
    datamunge_text_append(&buffer, datamunge_text_of("_tex"));
    status = datamunge_text_take(&buffer, &name);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_free(pixels);
    return status;
  }
  const size_t index        = imported->texture_count++;
  imported->textures[index] = (datamunge_cad_BlendTexture){name, width, height, pixels};
  imported->material_textures[material_index] = (int)index;
  return DATAMUNGE_OK;
}

/** @brief Imports each referenced texture once, in first-use order. */
static datamunge_status resolve_textures(datamunge_cad_BlendImport* imported) {
  const size_t count = imported->data.material_count;
  if (!count)
    return DATAMUNGE_OK;
  if (count > INT_MAX || count > SIZE_MAX / sizeof(*imported->textures) ||
      count > SIZE_MAX / sizeof(*imported->warnings) ||
      count > SIZE_MAX / sizeof(*imported->material_textures)) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many Blender material textures");
  }
  imported->material_textures = datamunge_alloc(count * sizeof(*imported->material_textures));
  imported->textures          = datamunge_alloc(count * sizeof(*imported->textures));
  imported->warnings          = datamunge_alloc(count * sizeof(*imported->warnings));
  if (!imported->material_textures || !imported->textures || !imported->warnings) {
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender material textures");
  }
  for (size_t i = 0; i < count; ++i)
    imported->material_textures[i] = -2;
  for (size_t i = 0; i < imported->data.part_count; ++i) {
    const int material = imported->data.parts[i].material;
    if (material >= 0 && imported->material_textures[material] == -2) {
      DATAMUNGE_TRY(import_texture(imported, (size_t)material));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_blend_import_load(
    const char*                 path,
    datamunge_cad_BlendImport** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender import path or output");
  datamunge_cad_BlendScene* scene = NULL;
  DATAMUNGE_TRY(datamunge_cad_blend_scene_load(path, &scene));
  const datamunge_cad_BlendSceneData data = datamunge_cad_blend_scene_data(scene);
  if (!data.part_count) {
    datamunge_status status;
    if (data.missing_types) {
      status = datamunge_error(
          DATAMUNGE_RUNTIME_ERROR, ".blend file has no Object/Mesh types in its SDNA");
    } else if (data.warning_count) {
      status = datamunge_error(
          DATAMUNGE_RUNTIME_ERROR, "no mesh geometry found in .blend file (%s)", data.warnings[0]);
    } else {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no mesh geometry found in .blend file");
    }
    datamunge_cad_blend_scene_free(scene);
    return status;
  }
  datamunge_cad_BlendImport* imported = datamunge_calloc(1, sizeof(*imported));
  if (!imported) {
    datamunge_cad_blend_scene_free(scene);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender import");
  }
  imported->scene               = scene;
  imported->data                = data;
  const datamunge_status status = resolve_textures(imported);
  if (status == DATAMUNGE_OK)
    *out = imported;
  else
    datamunge_cad_blend_import_free(imported);
  return status;
}

size_t datamunge_cad_blend_import_mesh_count(const datamunge_cad_BlendImport* imported) {
  return imported ? imported->data.part_count : 0;
}

datamunge_cad_BlendMesh datamunge_cad_blend_import_mesh(
    const datamunge_cad_BlendImport* imported,
    size_t                           index) {
  datamunge_cad_BlendMesh mesh = {
      .color = {0.8f, 0.8f, 0.8f, 1.0f}, .roughness = 0.5f, .texture_index = -1};
  if (!imported || index >= imported->data.part_count)
    return mesh;
  const datamunge_cad_BlendPart* part = &imported->data.parts[index];
  mesh.name                           = part->name;
  mesh.positions                      = part->positions;
  mesh.normals                        = part->normals;
  mesh.texcoords                      = part->texcoords;
  mesh.indices                        = part->indices;
  mesh.vertex_count                   = part->vertex_count;
  mesh.index_count                    = part->index_count;
  if (part->material >= 0) {
    const datamunge_cad_BlendMaterial* material = &imported->data.materials[part->material];
    memcpy(mesh.color, material->color, sizeof(mesh.color));
    mesh.roughness     = material->roughness;
    mesh.metallic      = material->metallic;
    mesh.texture_index = imported->material_textures[part->material];
  }
  return mesh;
}

size_t datamunge_cad_blend_import_texture_count(const datamunge_cad_BlendImport* imported) {
  return imported ? imported->texture_count : 0;
}

datamunge_cad_BlendTexture datamunge_cad_blend_import_texture(
    const datamunge_cad_BlendImport* imported,
    size_t                           index) {
  return imported && index < imported->texture_count ? imported->textures[index]
                                                     : (datamunge_cad_BlendTexture){0};
}

size_t datamunge_cad_blend_import_warning_count(const datamunge_cad_BlendImport* imported) {
  return imported ? imported->data.warning_count + imported->warning_count : 0;
}

const char* datamunge_cad_blend_import_warning(
    const datamunge_cad_BlendImport* imported,
    size_t                           index) {
  if (!imported)
    return NULL;
  if (index < imported->data.warning_count)
    return imported->data.warnings[index];
  index -= imported->data.warning_count;
  return index < imported->warning_count ? imported->warnings[index] : NULL;
}

/** @brief Limits on accumulated converter diagnostics. */
enum {
  BLENDER_OUTPUT_TAIL = 2000 /**< Maximum number of bytes retained from combined child output. */
};

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
/** @brief Script invoked by Blender to convert an input file to a binary glTF. */
static const char export_script[] =
    "\nimport bpy\n"
    "import sys\n\n"
    "argv = sys.argv[sys.argv.index(\"--\") + 1:]\n"
    "in_path, out_path = argv[0], argv[1]\n\n"
    "bpy.ops.wm.open_mainfile(filepath=in_path)\n"
    "bpy.ops.export_scene.gltf(filepath=out_path, export_format='GLB')\n";
#endif

/** @brief A prepared command plus the backing storage for its arguments. */
struct datamunge_cad_BlendConversion {
  char*       input; /**< Owned input path passed as one argument. */
  char*       glb;   /**< Owned temporary output path. */
  char        script[sizeof("/tmp/mep-model3d-XXXXXX.py")]; /**< Temporary script path. */
  const char* argv[8]; /**< Fixed argument list with a final NULL. */
};

int datamunge_cad_blender_available(void) {
  return datamunge_process_on_path("blender");
}

void datamunge_cad_blend_conversion_free(datamunge_cad_BlendConversion* job) {
  if (!job)
    return;
  datamunge_free(job->input);
  datamunge_free(job->glb);
  datamunge_free(job);
}

datamunge_status datamunge_cad_blend_prepare_conversion(
    const char*                     path,
    datamunge_cad_BlendConversion** out) {
#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender conversion path or output");
  if (!datamunge_cad_blender_available()) {
    return datamunge_error(
        DATAMUNGE_IO_ERROR,
        "Blender not found on PATH -- install Blender, or export to .gltf/.obj from Blender first");
  }
  datamunge_cad_BlendConversion* job = datamunge_calloc(1, sizeof(*job));
  if (!job)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender conversion job");
  datamunge_status status = datamunge_text_dup(datamunge_text_of(path), &job->input);
  if (status == DATAMUNGE_OK) {
    status = datamunge_text_dup(datamunge_text_of("/tmp/mep-model3d-XXXXXX.glb"), &job->glb);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_cad_blend_conversion_free(job);
    return status;
  }
  memcpy(job->script, "/tmp/mep-model3d-XXXXXX.py", sizeof(job->script));
  status = datamunge_process_temp_file(job->script, 3, datamunge_text_of(export_script));
  if (status == DATAMUNGE_OK) {
    status = datamunge_process_temp_file(job->glb, 4, (datamunge_text){0});
    if (status != DATAMUNGE_OK)
      remove(job->script);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_cad_blend_conversion_free(job);
    return datamunge_error(status, "could not create a temp file for Blender conversion");
  }
  const char* const argv[] = {
      "blender", "--background", "--python", job->script, "--", job->input, job->glb, NULL};
  memcpy(job->argv, argv, sizeof(argv));
  *out = job;
  return DATAMUNGE_OK;
#else
  (void)path;
  (void)out;
  return datamunge_error(DATAMUNGE_UNSUPPORTED, "Blender import is not supported on this build");
#endif
}

const char* const* datamunge_cad_blend_conversion_argv(const datamunge_cad_BlendConversion* job) {
  return job ? job->argv : NULL;
}

const char* datamunge_cad_blend_conversion_script(const datamunge_cad_BlendConversion* job) {
  return job ? job->script : NULL;
}

const char* datamunge_cad_blend_conversion_glb(const datamunge_cad_BlendConversion* job) {
  return job ? job->glb : NULL;
}

/** @brief Reports a conversion failure, keeping the exact bytes in the optional counted diagnostic.
 */
static datamunge_status conversion_error(datamunge_text output, datamunge_text_buffer* diagnostic) {
  static const char prefix[] = "Blender conversion failed";
  if (output.size > BLENDER_OUTPUT_TAIL) {
    output.data += output.size - BLENDER_OUTPUT_TAIL;
    output.size = BLENDER_OUTPUT_TAIL;
  }
  if (diagnostic) {
    datamunge_text_append(diagnostic, datamunge_text_of(prefix));
    if (output.size) {
      datamunge_text_append(diagnostic, datamunge_text_of(": "));
      datamunge_text_append(diagnostic, output);
    }
    if (diagnostic->failed)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender conversion diagnostic");
  }
  if (!output.size)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", prefix);
  return datamunge_error(
      DATAMUNGE_RUNTIME_ERROR, "%s: %.*s", prefix, (int)output.size, output.data);
}

datamunge_status datamunge_cad_blend_finish_conversion(
    const char*            script_path,
    const char*            glb_path,
    int                    exit_code,
    datamunge_text         child_output,
    datamunge_text_buffer* diagnostic) {
  if (!script_path || !glb_path || (child_output.size && !child_output.data)) {
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing Blender conversion paths or child output");
  }
  remove(script_path);
  if (exit_code == 0) {
    FILE* file = fopen(glb_path, "rb");
    if (file) {
      const int has_data = fgetc(file) != EOF;
      fclose(file);
      if (has_data)
        return DATAMUNGE_OK;
    }
  }
  remove(glb_path);
  return conversion_error(child_output, diagnostic);
}

datamunge_status datamunge_cad_blend_convert(
    const char*            path,
    char**                 out_glb_path,
    datamunge_text_buffer* diagnostic) {
  if (!out_glb_path)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender conversion output");
  datamunge_cad_BlendConversion* job = NULL;
  DATAMUNGE_TRY(datamunge_cad_blend_prepare_conversion(path, &job));

  char* argv[8];
  for (size_t i = 0; i < sizeof(argv) / sizeof(*argv); ++i)
    argv[i] = (char*)job->argv[i];
  char             output[BLENDER_OUTPUT_TAIL];
  size_t           size = 0;
  int              code = 1;
  datamunge_status status =
      datamunge_process_capture_tail(argv, output, sizeof(output), &size, &code);
  if (status == DATAMUNGE_OK) {
    status = datamunge_cad_blend_finish_conversion(
        job->script, job->glb, code, datamunge_text_n(output, size), diagnostic);
  } else {
    remove(job->script);
    remove(job->glb);
  }
  if (status == DATAMUNGE_OK) {
    *out_glb_path = job->glb;
    job->glb      = NULL;
  }
  datamunge_cad_blend_conversion_free(job);
  return status;
}
