#include "../check.h"
#include "../../../src/datamunge/cad/detail/model_gltf.h"

#include <datamunge/base/alloc.h>
#include <stdlib.h>

#define GEOMETRY(position_fields) \
    "\"buffers\":[{\"uri\":\"data:application/octet-stream;base64," \
    "AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAAAAAP//AAAAgP//AgAAAAEA\"}]," \
    "\"bufferViews\":[{\"buffer\":0},{\"buffer\":0,\"byteOffset\":36},{\"buffer\":0,\"byteOffset\":48}]," \
    "\"accessors\":[{" position_fields "\"bufferView\":0,\"count\":3,\"componentType\":5126,\"type\":\"VEC3\"}," \
    "{\"bufferView\":1,\"count\":3,\"componentType\":5123,\"normalized\":true,\"type\":\"VEC2\"}," \
    "{\"bufferView\":2,\"count\":3,\"componentType\":5123,\"type\":\"SCALAR\"}]," \
    "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"TEXCOORD_0\":1},\"indices\":2,\"material\":0}]}],"

#define MATERIAL \
    "\"materials\":[{\"pbrMetallicRoughness\":{\"baseColorFactor\":[1,0.5,-1,2]," \
    "\"roughnessFactor\":0.25,\"metallicFactor\":0.75,\"baseColorTexture\":{\"index\":0}}," \
    "\"normalTexture\":{\"index\":1}}]," \
    "\"textures\":[{\"source\":0},{\"source\":1}]," \
    "\"images\":[{\"uri\":\"data:image/png;base64," \
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGPIZfi4EgAERAIIymmhWgAAAABJRU5ErkJggg==\"}," \
    "{\"uri\":\"no-such-gltf-embedded-test-texture.png\"}]"

static const char document[] = "{" GEOMETRY("")
    "\"nodes\":[{\"translation\":[2,3,4],\"children\":[1,2]},"
    "{\"matrix\":[1,0,0,0,0,1,0,0,0,0,1,0,4,0,0,1],\"mesh\":0,\"children\":[0]},"
    "{\"mesh\":0}],\"scenes\":[{\"nodes\":[0]}]," MATERIAL "}";

typedef struct memory_limit {
  size_t remaining;
  size_t live;
} memory_limit;

static void* capped_alloc(size_t size, void* context) {
  memory_limit* limit = context;
  if (!limit->remaining) return NULL;
  --limit->remaining;
  void* memory = malloc(size);
  if (memory) ++limit->live;
  return memory;
}

static void* capped_realloc(void* memory, size_t size, void* context) {
  if (!memory) return capped_alloc(size, context);
  memory_limit* limit = context;
  if (!limit->remaining) return NULL;
  --limit->remaining;
  return realloc(memory, size);
}

static void capped_free(void* memory, void* context) {
  memory_limit* limit = context;
  --limit->live;
  free(memory);
}

static void write_u32(unsigned char* out, unsigned value) {
  out[0] = (unsigned char)value;
  out[1] = (unsigned char)(value >> 8);
  out[2] = (unsigned char)(value >> 16);
  out[3] = (unsigned char)(value >> 24);
}

int main(void) {
  datamunge_cad_GltfModel* model = NULL;
  datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prior error");
  CHECK_OK(datamunge_cad_gltf_parse(datamunge_text_of(document), "fixture.gltf", &model));
  CHECK_STR(datamunge_last_error(), "prior error");
  if (!model) return check_finish();
  CHECK(datamunge_cad_gltf_mesh_count(model) == 2);
  CHECK(datamunge_cad_gltf_material_count(model) == 1);
  const datamunge_cad_GltfMesh* first = datamunge_cad_gltf_mesh(model, 0);
  const datamunge_cad_GltfMesh* second = datamunge_cad_gltf_mesh(model, 1);
  CHECK(first != NULL && second != NULL);
  if (first && second) {
    const float expected[] = {6,4,4, 6,3,4, 7,3,4};
    CHECK(first->vertices == 3);
    CHECK(first->material == 0 && second->material == 0);
    for (size_t i = 0; i < 9; ++i) CHECK(first->positions[i] == expected[i]);
    CHECK(second->positions[0] == 2 && second->positions[1] == 4 && second->positions[2] == 4);
    CHECK(first->normals[0] == 0 && first->normals[1] == 1 && first->normals[2] == 0);
    CHECK(first->uv[0] == 32768.0f / 65535.0f && first->uv[1] == 1);
    CHECK(first->uv[2] == 0 && first->uv[3] == 0 && first->uv[4] == 1 && first->uv[5] == 0);
  }
  CHECK(datamunge_cad_gltf_mesh(model, 2) == NULL);
  CHECK(datamunge_cad_gltf_material(model, 1) == NULL);
  const datamunge_cad_GltfMaterial* material = datamunge_cad_gltf_material(model, 0);
  CHECK(material != NULL);
  if (material) {
    CHECK(material->color[0] == 255 && material->color[1] == 127 && material->color[2] == 0 && material->color[3] == 255);
    CHECK(material->roughness == 0.25f && material->metalness == 0.75f);
    CHECK(material->albedo.width == 1 && material->albedo.height == 1);
    const unsigned char pixel[] = {0x6d, 0, 0xf1, 0xa9};
    CHECK(material->albedo.pixels && memcmp(material->albedo.pixels, pixel, sizeof(pixel)) == 0);
    CHECK(material->normal.pixels == NULL);
  }

  datamunge_cad_GltfModel* untouched = model;
  CHECK_STATUS(datamunge_cad_gltf_parse(datamunge_text_of("[]"), "fixture.gltf", &untouched), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_gltf_parse(datamunge_text_of("{}"), "fixture.gltf", &untouched), DATAMUNGE_RUNTIME_ERROR);
  const char bad_offset[] = "{" GEOMETRY("\"byteOffset\":2147483648,") MATERIAL "}";
  CHECK_STATUS(datamunge_cad_gltf_parse(datamunge_text_of(bad_offset), "fixture.gltf", &untouched), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STATUS(datamunge_cad_gltf_load("no-such-datamunge-cad-gltf-test-file.glb", &untouched), DATAMUNGE_IO_ERROR);
  CHECK(untouched == model);
  datamunge_cad_gltf_free(model);

  /* The same document works inside a GLB JSON chunk without a BIN chunk. */
  unsigned char glb[20 + sizeof(document) + 3] = {0};
  const unsigned json_size = ((unsigned)sizeof(document) + 2u) & ~3u;
  memcpy(glb, "glTF", 4);
  write_u32(glb + 4, 2);
  write_u32(glb + 8, 20 + json_size);
  write_u32(glb + 12, json_size);
  memcpy(glb + 16, "JSON", 4);
  memset(glb + 20, ' ', json_size);
  memcpy(glb + 20, document, sizeof(document) - 1);
  model = NULL;
  CHECK_OK(datamunge_cad_gltf_parse(datamunge_text_n((const char*)glb, 20 + json_size), "fixture.glb", &model));
  CHECK(model && datamunge_cad_gltf_mesh_count(model) == 2);
  datamunge_cad_gltf_free(model);
  model = NULL;
  CHECK_STATUS(datamunge_cad_gltf_parse(datamunge_text_n((const char*)glb, 20), "fixture.glb", &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(model == NULL);

  memory_limit limit = {0};
  const datamunge_allocator allocator = {capped_alloc, capped_realloc, capped_free, &limit};
  datamunge_set_allocator(&allocator);
  int completed = 0;
  for (size_t budget = 0; budget < 512; ++budget) {
    limit.remaining = budget;
    const datamunge_status status = datamunge_cad_gltf_parse(datamunge_text_of(document), "fixture.gltf", &model);
    if (status == DATAMUNGE_OK) {
      if (limit.remaining) completed = 1;
      datamunge_cad_gltf_free(model);
      model = NULL;
    } else {
      CHECK(status == DATAMUNGE_NO_MEMORY);
    }
    CHECK(limit.live == 0);
    if (completed) break;
  }
  datamunge_set_allocator(NULL);
  CHECK(completed);
  return check_finish();
}
