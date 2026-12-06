/** @file cad_obj_test.c
 *  @brief Tests native OBJ geometry, material selection, and texture fallbacks.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/model_obj.h"
#include "../../../src/datamunge/cad/detail/png_codec.h"

#include <datamunge/base/alloc.h>

static const char geometry[] =
    "# OBJ example\r\n"
    "v 1e0 0 0\r\n"
    "v 0 .5 0\n"
    "v 0 0 1\n"
    "vt .25 .75\n"
    "vn 0 0 1\n"
    "f -3/1/1 -2//1 -1 4\n"
    "v 2 3 4\n";

static void check_mesh(const datamunge_cad_ObjModel* model) {
  CHECK(model != NULL);
  if (!model) return;
  const size_t count = datamunge_cad_obj_vertices(model);
  CHECK(count == 6);
  if (count != 6) return;
  float positions[18], uv[12], normals[18];
  CHECK_OK(datamunge_cad_obj_fill(model, positions, uv, normals));
  const float expected[] = {1, 0, 0, 0, .5f, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 2, 3, 4};
  const float expected_uv[] = {.25f, .75f, 0, 0, 0, 0, .25f, .75f, 0, 0, 0, 0};
  const float expected_normals[] = {0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0};
  CHECK(memcmp(positions, expected, sizeof(positions)) == 0);
  CHECK(memcmp(uv, expected_uv, sizeof(uv)) == 0);
  CHECK(memcmp(normals, expected_normals, sizeof(normals)) == 0);
}

static int write_file(const char* path, const void* data, size_t size) {
  FILE* stream = fopen(path, "wb");
  if (!stream) return 0;
  const int written = fwrite(data, 1, size, stream) == size;
  return fclose(stream) == 0 && written;
}

int main(void) {
  datamunge_cad_ObjModel* model = NULL;
  CHECK_OK(datamunge_cad_obj_parse(geometry, sizeof(geometry) - 1, &model));
  check_mesh(model);
  if (model) {
    const datamunge_cad_ObjMaterial diffuse = datamunge_cad_obj_material(model);
    CHECK(diffuse.color[0] == 255 && diffuse.color[1] == 255 && diffuse.color[2] == 255 && diffuse.color[3] == 255);
    CHECK(diffuse.pixels == NULL);
  }
  datamunge_cad_obj_free(model);
  model = NULL;
  CHECK_STATUS(datamunge_cad_obj_parse("f 1 2\n", 6, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "OBJ has no faces");

  const char* obj_path = "datamunge-cad-obj-test.obj";
  const char* mtl_path = "datamunge-cad-obj-test.mtl";
  const char* png_path = "datamunge-cad-obj-test.png";
  const char directives[] =
      "mtllib datamunge-cad-obj-test.mtl\n"
      "mtllib unused.mtl\n"
      "usemtl second\r\n"
      "usemtl first\n";
  FILE* file = fopen(obj_path, "wb");
  CHECK(file != NULL);
  if (!file) return check_finish();
  CHECK(fwrite(directives, 1, sizeof(directives) - 1, file) == sizeof(directives) - 1);
  CHECK(fwrite(geometry, 1, sizeof(geometry) - 1, file) == sizeof(geometry) - 1);
  CHECK(fclose(file) == 0);
  const char mtl[] =
      "newmtl first\nKd 1 0 0\n"
      "newmtl second\nKd 0.25 0.5 2\nmap_Kd datamunge-cad-obj-test.png\n"
      "newmtl third\nKd 0 0 0\n";
  CHECK(write_file(mtl_path, mtl, sizeof(mtl) - 1));
  const unsigned char pixel[] = {12, 23, 34, 180};
  datamunge_cad_PngBuffer png = {0};
  CHECK_OK(datamunge_cad_png_encode(1, 1, 4, pixel, 4, &png));
  CHECK(png.data && write_file(png_path, png.data, png.size));
  datamunge_free(png.data);

  CHECK_OK(datamunge_cad_obj_load(obj_path, &model));
  check_mesh(model);
  if (model) {
    const datamunge_cad_ObjMaterial diffuse = datamunge_cad_obj_material(model);
    CHECK(diffuse.color[0] == 63 && diffuse.color[1] == 127 && diffuse.color[2] == 255);
    CHECK(diffuse.width == 1 && diffuse.height == 1);
    CHECK(diffuse.pixels && memcmp(diffuse.pixels, pixel, sizeof(pixel)) == 0);
  }
  datamunge_cad_obj_free(model);
  model = NULL;

  CHECK(remove(png_path) == 0);
  datamunge_error(DATAMUNGE_RUNTIME_ERROR, "prior error");
  CHECK_OK(datamunge_cad_obj_load(obj_path, &model));
  CHECK_STR(datamunge_last_error(), "prior error");
  if (model) {
    const datamunge_cad_ObjMaterial diffuse = datamunge_cad_obj_material(model);
    CHECK(diffuse.pixels == NULL && diffuse.color[0] == 63);
  }
  datamunge_cad_obj_free(model);
  CHECK(remove(mtl_path) == 0);
  CHECK(remove(obj_path) == 0);
  return check_finish();
}
