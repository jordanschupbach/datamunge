/** @file cad_vox_test.c
 *  @brief Tests native VOX parsing, palette lookup and visible-face extraction.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/model_vox.h"

#include <stdint.h>

static void put_u32(unsigned char* bytes, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) bytes[i] = (unsigned char)(value >> (8 * i));
}

static unsigned char* chunk(unsigned char* out, const char* tag, const unsigned char* payload, size_t size) {
  memcpy(out, tag, 4);
  put_u32(out + 4, (uint32_t)size);
  put_u32(out + 8, 0);
  memcpy(out + 12, payload, size);
  return out + 12 + size;
}

static size_t fixture(unsigned char* data) {
  memcpy(data, "VOX ", 4);
  put_u32(data + 4, 150);
  memcpy(data + 8, "MAIN", 4);
  put_u32(data + 12, 0);
  const unsigned char dimensions[12] = {2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0};
  const unsigned char pair[] = {2, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 2};
  const unsigned char edge[] = {3, 0, 0, 0, 255, 0, 255, 2, 0, 0, 0, 0};
  unsigned char palette[1024] = {120, 50, 30, 170, 15, 20, 240, 255};
  unsigned char* next = chunk(data + 20, "SIZE", dimensions, sizeof(dimensions));
  next = chunk(next, "XYZI", pair, sizeof(pair));
  next = chunk(next, "SIZE", dimensions, sizeof(dimensions)); /* no XYZI */
  next = chunk(next, "SIZE", dimensions, sizeof(dimensions));
  next = chunk(next, "XYZI", edge, sizeof(edge)); /* one complete visible record */
  next = chunk(next, "RGBA", palette, sizeof(palette));
  put_u32(data + 16, (uint32_t)(next - data - 20));
  return (size_t)(next - data);
}

static void check_model(datamunge_cad_VoxModel* model) {
  CHECK(model != NULL);
  if (!model) return;
  CHECK(datamunge_cad_vox_mesh_count(model) == 2);

  float positions[180] = {0}, normals[180] = {0};
  unsigned char colors[240] = {0};
  size_t count = 0;
  CHECK_OK(datamunge_cad_vox_mesh_vertices(model, 0, &count));
  CHECK(count == 60);
  if (count == 60) {
    CHECK_OK(datamunge_cad_vox_mesh_fill(model, 0, positions, normals, colors));
    CHECK(positions[0] == 0 && positions[1] == 1 && positions[2] == 0);
    CHECK(normals[0] == -1 && normals[1] == 0 && normals[2] == 0);
    const unsigned char first[] = {120, 50, 30, 170};
    const unsigned char second[] = {15, 20, 240, 255};
    for (size_t i = 0; i < count; ++i) CHECK(memcmp(colors + i * 4, i < 30 ? first : second, 4) == 0);
  }
  CHECK_OK(datamunge_cad_vox_mesh_vertices(model, 1, &count));
  CHECK(count == 36);
  if (count == 36) {
    CHECK_OK(datamunge_cad_vox_mesh_fill(model, 1, positions, normals, colors));
    CHECK(positions[0] == 256 && positions[1] == 255 && positions[2] == 0);
    CHECK(normals[0] == 1 && normals[1] == 0 && normals[2] == 0);
  }
  CHECK_STATUS(datamunge_cad_vox_mesh_vertices(model, 2, &count), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_cad_vox_mesh_fill(model, 0, NULL, normals, colors), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_cad_vox_free(model);
}

int main(void) {
  unsigned char data[1300];
  const size_t size = fixture(data);
  datamunge_cad_VoxModel* model = NULL;
  CHECK_OK(datamunge_cad_vox_parse(data, size, &model));
  check_model(model);
  model = NULL;
  CHECK_STATUS(datamunge_cad_vox_parse(data, 19, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "no MAIN chunk");
  CHECK_STATUS(datamunge_cad_vox_parse(data, 20, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "no SIZE/XYZI model data");
  CHECK(model == NULL);

  const char* file = "datamunge-cad-vox-test.vox";
  FILE* output = fopen(file, "wb");
  CHECK(output != NULL);
  if (output) {
    CHECK(fwrite(data, 1, size, output) == size);
    CHECK(fclose(output) == 0);
    CHECK_OK(datamunge_cad_vox_load(file, &model));
    CHECK(remove(file) == 0);
    check_model(model);
  }
  return check_finish();
}
