/** @file cad_m3d_test.c
 *  @brief Tests raw and compressed Model 3D triangle extraction.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/deflate.h"
#include "../../../src/datamunge/cad/detail/model_m3d.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>

static void put_u32(unsigned char* bytes, uint32_t value) {
  for (unsigned i = 0; i < 4; ++i) bytes[i] = (unsigned char)(value >> (8 * i));
}

static void put_f32(unsigned char* bytes, float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  put_u32(bytes, bits);
}

static unsigned char* chunk(unsigned char* out, const char* tag, const unsigned char* data,
                            size_t count) {
  memcpy(out, tag, 4);
  put_u32(out + 4, (uint32_t)(count + 8));
  if (count) memcpy(out + 8, data, count);
  return out + count + 8;
}

static size_t make_body(unsigned char* out, size_t* mesh_offset) {
  unsigned char head[8];
  put_f32(head, 2.0f);
  put_u32(head + 4, 2u | (3u << 14)); /* float coordinates, byte indices, no skin */
  unsigned char* next = chunk(out, "HEAD", head, sizeof(head));
  const unsigned char palette[] = {12, 34, 56, 200, 20, 40, 60, 0};
  next = chunk(next, "CMAP", palette, sizeof(palette));
  unsigned char uv[8];
  put_f32(uv, 0.25f);
  put_f32(uv + 4, 0.5f);
  next = chunk(next, "TMAP", uv, sizeof(uv));
  unsigned char vertices[4 * 17] = {0};
  put_f32(vertices + 17, 1.0f);
  put_f32(vertices + 2 * 17 + 4, 1.0f);
  put_f32(vertices + 3 * 17 + 4, 1.0f); /* explicit normal */
  vertices[17 + 16] = 1;
  vertices[2 * 17 + 16] = 2;
  next = chunk(next, "VRTS", vertices, sizeof(vertices));
  const unsigned char mesh[] = {
      0, 12, /* material record */
      0x37, 0, 0, 3, 7, 1, 255, 255, 7, 2, 255, 255, 7,
      0x30, 0, 9, 1}; /* unusable vertex index */
  *mesh_offset = (size_t)(next - out);
  next = chunk(next, "MESH", mesh, sizeof(mesh));
  return (size_t)(chunk(next, "OMD3", NULL, 0) - out);
}

static void check_model(datamunge_cad_M3dModel* model) {
  CHECK(model != NULL);
  if (!model) return;
  const size_t count = datamunge_cad_m3d_vertices(model);
  CHECK(count == 3);
  if (count == 3) {
    float points[9], normals[9], uv[6];
    unsigned char colors[12];
    CHECK_OK(datamunge_cad_m3d_fill(model, points, uv, normals, colors));
    const float expected_points[] = {0, 0, 0, 2, 0, 0, 0, 2, 0};
    const float expected_normals[] = {0, 1, 0, 0, 0, 1, 0, 0, 1};
    const float expected_uv[] = {0.25f, 0.5f, 0, 0, 0, 0};
    const unsigned char expected_colors[] = {12, 34, 56, 200, 255, 255, 255, 255, 12, 34, 56, 200};
    CHECK(memcmp(points, expected_points, sizeof(points)) == 0);
    CHECK(memcmp(normals, expected_normals, sizeof(normals)) == 0);
    CHECK(memcmp(uv, expected_uv, sizeof(uv)) == 0);
    CHECK(memcmp(colors, expected_colors, sizeof(colors)) == 0);
  }
  datamunge_cad_m3d_free(model);
}

int main(void) {
  unsigned char raw[512];
  memcpy(raw, "3DMO", 4);
  size_t mesh_offset = 0;
  const size_t size = make_body(raw + 8, &mesh_offset) + 8;
  put_u32(raw + 4, (uint32_t)size);
  datamunge_cad_M3dModel* model = NULL;
  CHECK_OK(datamunge_cad_m3d_parse(raw, size, &model));
  check_model(model);
  model = NULL;

  datamunge_cad_DeflateBuffer compressed = {0};
  CHECK_OK(datamunge_cad_deflate_zlib(raw + 8, size - 8, &compressed));
  unsigned char file_bytes[512];
  const unsigned char preview[] = {0, 1, 2};
  const size_t head = (size_t)(chunk(file_bytes + 8, "PRVW", preview, sizeof(preview)) - file_bytes);
  memcpy(file_bytes, "3DMO", 4);
  CHECK(compressed.size <= sizeof(file_bytes) - head);
  if (compressed.data && compressed.size <= sizeof(file_bytes) - head) {
    const size_t length = head + compressed.size;
    put_u32(file_bytes + 4, (uint32_t)length);
    memcpy(file_bytes + head, compressed.data, compressed.size);
    CHECK_OK(datamunge_cad_m3d_parse(file_bytes, length, &model));
    check_model(model);
    model = NULL;
    const char* path = "datamunge-cad-m3d-test.m3d";
    FILE* file = fopen(path, "wb");
    CHECK(file != NULL);
    if (file) {
      CHECK(fwrite(file_bytes, 1, length, file) == length);
      CHECK(fclose(file) == 0);
      CHECK_OK(datamunge_cad_m3d_load(path, &model));
      CHECK(remove(path) == 0);
      check_model(model);
      model = NULL;
    }
  }
  datamunge_free(compressed.data);

  put_u32(raw + 8 + mesh_offset + 4, 15);
  CHECK_STATUS(datamunge_cad_m3d_parse(raw, size, &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "no usable triangles");
  const unsigned char bad_preview[] = {'3', 'D', 'M', 'O', 12, 0, 0, 0, 'P', 'R', 'V', 'W'};
  CHECK_STATUS(datamunge_cad_m3d_parse(bad_preview, sizeof(bad_preview), &model), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "malformed preview chunk");
  CHECK(model == NULL);
  return check_finish();
}
