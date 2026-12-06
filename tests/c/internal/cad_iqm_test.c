/** @file cad_iqm_test.c
 *  @brief Exercises native IQM mesh extraction and the shared model readers.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/model_iqm.h"
#include "../../../src/datamunge/cad/detail/model_read_util.h"

enum {
  MESHES = 124, ARRAYS = 172, TRIANGLES = 232,
  POSITIONS = 256, UVS = 352, NORMALS = 400, FILE_SIZE = 472
};

static void put_u32(unsigned char* bytes, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) bytes[i] = (unsigned char)(value >> (8 * i));
}

static void put_f32(unsigned char* bytes, float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  put_u32(bytes, bits);
}

static void make_model(unsigned char* bytes) {
  memset(bytes, 0, FILE_SIZE);
  memcpy(bytes, "INTERQUAKEMODEL\0", 16);
  put_u32(bytes + 16, 2);
  put_u32(bytes + 20, FILE_SIZE);
  put_u32(bytes + 36, 2);
  put_u32(bytes + 40, MESHES);
  put_u32(bytes + 44, 3);
  put_u32(bytes + 48, 6);
  put_u32(bytes + 52, ARRAYS);
  put_u32(bytes + 56, 2);
  put_u32(bytes + 60, TRIANGLES);

  put_u32(bytes + MESHES + 8, 3);
  put_u32(bytes + MESHES + 12, 3);
  put_u32(bytes + MESHES + 16, 1);
  put_u32(bytes + MESHES + 20, 1);
  put_u32(bytes + MESHES + 24 + 12, 3);
  put_u32(bytes + MESHES + 24 + 20, 1);

  const unsigned offsets[] = {POSITIONS, UVS, NORMALS};
  const unsigned widths[] = {4, 2, 3};
  for (unsigned a = 0; a < 3; ++a) {
    unsigned char* desc = bytes + ARRAYS + a * 20;
    put_u32(desc, a);
    put_u32(desc + 8, 7);
    put_u32(desc + 12, widths[a]);
    put_u32(desc + 16, offsets[a]);
    for (unsigned v = 0; v < 6; ++v) {
      for (unsigned c = 0; c < widths[a]; ++c)
        put_f32(bytes + offsets[a] + (v * widths[a] + c) * 4, (float)(100 * a + 10 * v + c));
    }
  }
  const unsigned indices[] = {0, 1, 2, 5, 3, 4};
  for (unsigned i = 0; i < 6; ++i) put_u32(bytes + TRIANGLES + i * 4, indices[i]);
}

static void check_model(datamunge_cad_IqmModel* model) {
  CHECK(model != NULL);
  if (!model) return;
  CHECK(datamunge_cad_iqm_mesh_count(model) == 2);
  datamunge_cad_IqmMeshInfo info;
  CHECK_OK(datamunge_cad_iqm_mesh_info(model, 0, &info));
  CHECK(info.vertices == 3 && info.triangles == 1);
  CHECK(info.has_uv && info.has_normals);
  float vertices[9], uv[6], normals[9];
  uint32_t indices[3];
  CHECK_OK(datamunge_cad_iqm_mesh_fill(model, 0, vertices, uv, normals, indices));
  const float expected[] = {30, 31, 32, 40, 41, 42, 50, 51, 52};
  const float expected_uv[] = {130, 131, 140, 141, 150, 151};
  CHECK(memcmp(vertices, expected, sizeof(vertices)) == 0);
  CHECK(memcmp(uv, expected_uv, sizeof(uv)) == 0);
  for (size_t i = 0; i < 9; ++i) CHECK(normals[i] == expected[i] + 200.0f);
  CHECK(indices[0] == 2 && indices[1] == 0 && indices[2] == 1);
  CHECK_OK(datamunge_cad_iqm_mesh_fill(model, 1, vertices, NULL, NULL, indices));
  CHECK(vertices[0] == 0 && vertices[8] == 22);
  CHECK(indices[0] == 0 && indices[1] == 1 && indices[2] == 2);
  CHECK_STATUS(datamunge_cad_iqm_mesh_info(model, 2, &info), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_cad_iqm_mesh_fill(model, 0, NULL, uv, normals, indices), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_cad_iqm_free(model);
}

int main(void) {
  unsigned char storage[FILE_SIZE + 1];
  unsigned char* bytes = storage + 1; /* The parser must tolerate unaligned inputs. */
  make_model(bytes);
  datamunge_cad_IqmModel* model = NULL;
  CHECK_OK(datamunge_cad_iqm_parse(bytes, FILE_SIZE, &model));
  check_model(model);
  model = NULL;
  CHECK_STATUS(datamunge_cad_iqm_parse(bytes, FILE_SIZE - 1, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "truncated vertex array");
  put_u32(bytes + TRIANGLES + 12, 2);
  CHECK_STATUS(datamunge_cad_iqm_parse(bytes, FILE_SIZE, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "triangle index is outside its mesh");
  CHECK(model == NULL);

  make_model(bytes);
  const char* path = "datamunge-cad-iqm-test.iqm";
  FILE* file = fopen(path, "wb");
  CHECK(file != NULL);
  if (file) {
    CHECK(fwrite(bytes, 1, FILE_SIZE, file) == FILE_SIZE);
    CHECK(fclose(file) == 0);
    CHECK_OK(datamunge_cad_iqm_load(path, &model));
    CHECK(remove(path) == 0);
    check_model(model);
  }

  const unsigned char little[] = {0xcd, 0xab, 0x34, 0x12};
  CHECK(datamunge_cad_model_u16(little) == 0xabcd);
  CHECK(datamunge_cad_model_u32(little) == 0x1234abcd);
  const datamunge_text path_parts = datamunge_text_n("a/b\\c\0d", 7);
  const datamunge_text dir = datamunge_cad_model_directory(path_parts);
  CHECK(dir.data == path_parts.data && dir.size == 4);
  CHECK(datamunge_cad_model_directory(datamunge_text_of("model")).size == 0);
  CHECK(datamunge_cad_model_directory(datamunge_text_of("")).size == 0);
  return check_finish();
}
