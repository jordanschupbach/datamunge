#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <datamunge/base/alloc.h>
#include <datamunge/cad/blend.h>
#include <stdlib.h>

#include "../check.h"

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
#include <sys/stat.h>
#include <unistd.h>
#endif

static void check_modes(void) {
  const datamunge_cad_BlendImporter saved = datamunge_cad_get_blend_importer();
  CHECK(datamunge_cad_is_blend_path(datamunge_text_of("some.dir/cube.bLeNd")));
  CHECK(datamunge_cad_is_blend_path(datamunge_text_of(".blend")));
  CHECK(!datamunge_cad_is_blend_path(datamunge_text_of("cube.blend.glb")));
  CHECK(!datamunge_cad_is_blend_path(datamunge_text_of("cube")));
  datamunge_cad_BlendImporter mode = DATAMUNGE_CAD_BLEND_BLENDER;
  CHECK(!datamunge_cad_parse_blend_importer(datamunge_text_of("Auto"), &mode));
  CHECK(mode == DATAMUNGE_CAD_BLEND_BLENDER);
  CHECK(datamunge_cad_parse_blend_importer(datamunge_text_of("auto"), &mode));
  datamunge_cad_set_blend_importer(mode);
  CHECK_STR(datamunge_cad_blend_importer_name(datamunge_cad_get_blend_importer()), "auto");
  CHECK(datamunge_cad_parse_blend_importer(datamunge_text_of(""), &mode));
  CHECK(mode == DATAMUNGE_CAD_BLEND_BUILTIN);
  datamunge_cad_set_blend_importer(saved);
}

static void check_import(void) {
  datamunge_cad_BlendImport* imported = NULL;
  CHECK_OK(datamunge_cad_blend_import_load(
      DATAMUNGE_TEST_BLEND_DIR "/mesh_instances_v303_zstd.blend", &imported));
  if (!imported)
    return;
  const size_t count = datamunge_cad_blend_import_mesh_count(imported);
  CHECK(count == 8);
  int green = 0, blue = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_BlendMesh mesh = datamunge_cad_blend_import_mesh(imported, i);
    CHECK(mesh.name && mesh.positions && mesh.normals && mesh.texcoords && mesh.indices);
    CHECK(mesh.vertex_count && mesh.index_count && mesh.index_count % 3 == 0);
    if (!mesh.name)
      continue;
    if (strcmp(mesh.name, "with_object_material") == 0) {
      CHECK(mesh.color[1] > 0.7f && mesh.color[0] < 0.1f);
      green = 1;
    }
    if (strcmp(mesh.name, "with_object_material_other") == 0) {
      CHECK(mesh.color[2] > 0.7f && mesh.color[0] < 0.1f);
      blue = 1;
    }
  }
  CHECK(green && blue);
  int warned = 0;
  for (size_t i = 0; i < datamunge_cad_blend_import_warning_count(imported); ++i) {
    const char* warning = datamunge_cad_blend_import_warning(imported, i);
    if (warning && strstr(warning, "modifier_1: modifiers not applied (Subdivision)"))
      warned = 1;
  }
  CHECK(warned);
  CHECK(!datamunge_cad_blend_import_mesh(imported, count).name);
  datamunge_cad_BlendImport* kept = imported;
  CHECK_STATUS(
      datamunge_cad_blend_import_load(DATAMUNGE_TEST_BLEND_DIR "/does_not_exist.blend", &imported),
      DATAMUNGE_IO_ERROR);
  CHECK(imported == kept);
  datamunge_cad_blend_import_free(imported);
}

#if !defined(_WIN32) && !defined(__EMSCRIPTEN__)
static void check_conversion(void) {
  const char* original = getenv("PATH");
  char*       saved    = NULL;
  if (original) {
    CHECK_OK(datamunge_text_dup(datamunge_text_of(original), &saved));
    if (!saved)
      return;
  }
  char directory[] = "/tmp/datamunge-blender-test-XXXXXX";
  if (!mkdtemp(directory)) {
    CHECK(0);
    datamunge_free(saved);
    return;
  }
  char program[sizeof(directory) + sizeof("/blender")];
  snprintf(program, sizeof(program), "%s/blender", directory);
  FILE* script = fopen(program, "wb");
  CHECK(script != NULL);
  if (script) {
    const char mock[] =
        "#!/bin/sh\n"
        "[ \"$1\" = --background ] && [ \"$2\" = --python ] && [ -s \"$3\" ] && [ \"$4\" = -- ] || "
        "exit 8\n"
        "case \"$5\" in\n"
        "  'literal ; name.blend') printf 'glTF' > \"$6\";;\n"
        "  fail.blend) i=0; while [ \"$i\" -lt 300 ]; do printf '0123456789'; i=$((i+1)); done; "
        "printf 'failure at end' >&2; exit 2;;\n"
        "  empty.blend) exit 0;;\n"
        "  *) exit 9;;\n"
        "esac\n";
    CHECK(fwrite(mock, 1, sizeof(mock) - 1, script) == sizeof(mock) - 1);
    CHECK(fclose(script) == 0);
    CHECK(chmod(program, 0700) == 0);
    if (setenv("PATH", directory, 1) != 0) {
      CHECK(0);
      remove(program);
      rmdir(directory);
      datamunge_free(saved);
      return;
    }
    CHECK(datamunge_cad_blender_available());

    datamunge_cad_BlendConversion* job = NULL;
    CHECK_OK(datamunge_cad_blend_prepare_conversion("literal ; name.blend", &job));
    if (job) {
      const char* const* argv     = datamunge_cad_blend_conversion_argv(job);
      const char*        py_path  = datamunge_cad_blend_conversion_script(job);
      const char*        glb_path = datamunge_cad_blend_conversion_glb(job);
      CHECK_STR(argv[0], "blender");
      CHECK_STR(argv[3], py_path);
      CHECK_STR(argv[5], "literal ; name.blend");
      CHECK_STR(argv[6], glb_path);
      CHECK(argv[7] == NULL);
      datamunge_text_buffer diagnostic = {0};
      const char            bytes[]    = {'x', '\0', 'y'};
      CHECK_STATUS(
          datamunge_cad_blend_finish_conversion(
              py_path, glb_path, 1, datamunge_text_n(bytes, sizeof(bytes)), &diagnostic),
          DATAMUNGE_RUNTIME_ERROR);
      const char   prefix[] = "Blender conversion failed: ";
      const size_t size     = sizeof(prefix) - 1;
      CHECK(diagnostic.size == size + sizeof(bytes));
      if (diagnostic.size == size + sizeof(bytes)) {
        CHECK(memcmp(diagnostic.data, prefix, size) == 0);
        CHECK(memcmp(diagnostic.data + size, bytes, sizeof(bytes)) == 0);
      }
      CHECK(access(py_path, F_OK) != 0 && access(glb_path, F_OK) != 0);
      datamunge_text_buffer_free(&diagnostic);
      datamunge_cad_blend_conversion_free(job);
    }
    char* glb = NULL;
    CHECK_OK(datamunge_cad_blend_convert("literal ; name.blend", &glb, NULL));
    if (glb) {
      FILE* output = fopen(glb, "rb");
      CHECK(output != NULL);
      if (output) {
        char tag[5] = {0};
        CHECK(fread(tag, 1, 4, output) == 4);
        CHECK_STR(tag, "glTF");
        fclose(output);
      }
      remove(glb);
      datamunge_free(glb);
    }
    glb                              = NULL;
    datamunge_text_buffer diagnostic = {0};
    CHECK_STATUS(
        datamunge_cad_blend_convert("fail.blend", &glb, &diagnostic), DATAMUNGE_RUNTIME_ERROR);
    CHECK(glb == NULL);
    CHECK(diagnostic.size == 2000 + strlen("Blender conversion failed: "));
    CHECK_CONTAINS(diagnostic.data, "failure at end");
    datamunge_text_buffer_free(&diagnostic);
    CHECK_STATUS(datamunge_cad_blend_convert("empty.blend", &glb, NULL), DATAMUNGE_RUNTIME_ERROR);
    CHECK(glb == NULL);
    CHECK_STR(datamunge_last_error(), "Blender conversion failed");
    CHECK(remove(program) == 0);
    CHECK(!datamunge_cad_blender_available());
    CHECK_STATUS(datamunge_cad_blend_convert("empty.blend", &glb, NULL), DATAMUNGE_IO_ERROR);
    CHECK_CONTAINS(datamunge_last_error(), "Blender not found on PATH");
  }
  if (saved)
    CHECK(setenv("PATH", saved, 1) == 0);
  else
    CHECK(unsetenv("PATH") == 0);
  datamunge_free(saved);
  CHECK(rmdir(directory) == 0);
}
#else
static void check_conversion(void) {
  CHECK(!datamunge_cad_blender_available());
  char* glb = NULL;
  CHECK_STATUS(datamunge_cad_blend_convert("example.blend", &glb, NULL), DATAMUNGE_UNSUPPORTED);
  CHECK(glb == NULL);
}
#endif

int main(void) {
  check_modes();
  check_import();
  check_conversion();
  return check_finish();
}
