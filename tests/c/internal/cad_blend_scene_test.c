#include <datamunge/base/alloc.h>
#include <stdlib.h>

#include "../../../src/datamunge/cad/detail/blend_scene.h"
#include "../check.h"

static datamunge_cad_BlendView
find_id(const datamunge_cad_BlendFile* file, const char* type, const char* full_name) {
  const size_t type_index = datamunge_cad_blend_find_struct(file, datamunge_text_of(type));
  const size_t count      = datamunge_cad_blend_info(file).block_count;
  const size_t length     = strlen(full_name);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_BlendView view = datamunge_cad_blend_view_block(file, i);
    if (!view.file || view.type != type_index)
      continue;
    const datamunge_cad_BlendView id = datamunge_cad_blend_view_sub(view, datamunge_text_of("id"));
    const datamunge_text name = datamunge_cad_blend_view_string(id, datamunge_text_of("name"));
    if (name.size == length && memcmp(name.data, full_name, length) == 0)
      return view;
  }
  return (datamunge_cad_BlendView){0};
}

static void check_world(void) {
  datamunge_cad_BlendFile* file = NULL;
  CHECK_OK(
      datamunge_cad_blend_load(DATAMUNGE_TEST_BLEND_DIR "/parent_inverse_v279_gzip.blend", &file));
  if (!file)
    return;
  datamunge_cad_BlendTransforms* cache = NULL;
  CHECK_OK(datamunge_cad_blend_transforms_create(&cache));
  const struct {
    const char* name;
    double      position[3];
  } cases[] = {
      {"OBChildLocation", {-8, 0, 4}},
      {"OBChildQuaternion", {4, 0, 4}},
      {"OBChildAxisAngle", {8, 0, 4}},
      {"OBChildScale", {-4, 0, 4}},
      {"OBParentQuaternion", {4, 0, 0}},
  };
  for (size_t i = 0; cache && i < sizeof(cases) / sizeof(cases[0]); ++i) {
    const datamunge_cad_BlendView object = find_id(file, "Object", cases[i].name);
    datamunge_cad_BlendTransform  transform, repeated;
    CHECK(object.file != NULL);
    if (!object.file)
      continue;
    CHECK_OK(datamunge_cad_blend_transform(cache, object, &transform));
    CHECK_OK(datamunge_cad_blend_transform(cache, object, &repeated));
    for (size_t k = 0; k < 3; ++k)
      CHECK_NEAR(transform.world[3][k], cases[i].position[k], 0.001);
    for (size_t col = 0; col < 4; ++col) {
      for (size_t row = 0; row < 4; ++row) {
        const double saved =
            datamunge_cad_blend_view_real(object, datamunge_text_of("obmat"), NAN, 4 * col + row);
        CHECK_NEAR(transform.world[col][row], saved, 0.001);
      }
    }
    CHECK(memcmp(transform.world, repeated.world, sizeof(transform.world)) == 0);
    CHECK(memcmp(transform.normal, repeated.normal, sizeof(transform.normal)) == 0);
    CHECK(!transform.reversed && !transform.unsupported_parent);
  }
  datamunge_cad_blend_transforms_free(cache);
  datamunge_cad_blend_free(file);
}

static void check_material(void) {
  datamunge_cad_BlendMaterial result = {0};
  CHECK_OK(
      datamunge_cad_blend_material((datamunge_cad_BlendView){0}, datamunge_text_of("."), &result));
  CHECK(result.name.size == 8 && memcmp(result.name.data, "Material", 8) == 0);
  CHECK_NEAR(result.color[0], 0.8, 0.0001);
  CHECK_NEAR(result.roughness, 0.5, 0.0001);
  CHECK(result.image_path == NULL && !result.image_packed.size);

  datamunge_cad_BlendFile* file = NULL;
  CHECK_OK(
      datamunge_cad_blend_load(DATAMUNGE_TEST_BLEND_DIR "/custom_normals_v400_zstd.blend", &file));
  if (!file)
    return;
  const datamunge_cad_BlendView shiny = find_id(file, "Material", "MAShiny");
  CHECK(shiny.file != NULL);
  if (shiny.file) {
    CHECK_OK(datamunge_cad_blend_material(shiny, datamunge_text_of("."), &result));
    CHECK(result.name.size == 5 && memcmp(result.name.data, "Shiny", 5) == 0);
    CHECK_NEAR(result.roughness, 0, 0.0001);
    CHECK_NEAR(result.metallic, 1, 0.0001);
    datamunge_free(result.image_path);
  }
  datamunge_cad_blend_free(file);
}

static void check_scene_geometry(void) {
  const struct {
    const char* file;
    size_t      parts;
    int         version;
    const char* compression;
  } cases[] = {
      {"cube_v502_zstd.blend", 1, 502, "zstd"},
      {"hierarchy_v502_zstd.blend", 9, 502, "zstd"},
      {"custom_normals_v400_zstd.blend", 1, 400, "zstd"},
      {"mesh_instances_v303_zstd.blend", 8, 303, "zstd"},
      {"parent_inverse_v279_gzip.blend", 10, 279, "gzip"},
      {"cube_hierarchy_v248_ptr4.blend", 11, 248, ""},
      {"four_materials_v248_ptr4_zstd.blend", 4, 248, "zstd"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    char filename[1024];
    int  length =
        snprintf(filename, sizeof(filename), "%s/%s", DATAMUNGE_TEST_BLEND_DIR, cases[i].file);
    CHECK(length > 0 && (size_t)length < sizeof(filename));
    if (length <= 0 || (size_t)length >= sizeof(filename))
      continue;
    datamunge_cad_BlendScene* scene = NULL;
    CHECK_OK(datamunge_cad_blend_scene_load(filename, &scene));
    if (!scene)
      continue;
    const datamunge_cad_BlendSceneData data = datamunge_cad_blend_scene_data(scene);
    CHECK(data.version == cases[i].version);
    CHECK_STR(data.compression, cases[i].compression);
    CHECK(!data.missing_types && data.part_count == cases[i].parts);
    for (size_t j = 0; j < data.part_count; ++j) {
      const datamunge_cad_BlendPart* part = &data.parts[j];
      CHECK(part->name && *part->name);
      CHECK(part->vertex_count && part->index_count && part->index_count % 3 == 0);
      CHECK(part->material < 0 || (size_t)part->material < data.material_count);
      for (size_t k = 0; k < part->index_count; ++k)
        CHECK(part->indices[k] < part->vertex_count);
      for (size_t k = 0; k < part->vertex_count; ++k) {
        const float* n = part->normals + 3 * k;
        CHECK_NEAR(n[0] * n[0] + n[1] * n[1] + n[2] * n[2], 1.0, 0.0001);
      }
      if (i == 3)
        CHECK(part->texcoords != NULL);
    }
    if (i == 0) {
      CHECK(data.warning_count > 0);
      if (data.warning_count > 0)
        CHECK_CONTAINS(data.warnings[0], "Armature");
    }
    if (i == 6)
      CHECK(data.material_count == 4);
    datamunge_cad_BlendScene* kept = scene;
    CHECK_STATUS(
        datamunge_cad_blend_scene_parse(
            datamunge_text_of("garbage"), datamunge_text_of("."), &scene),
        DATAMUNGE_RUNTIME_ERROR);
    CHECK(scene == kept);
    datamunge_cad_blend_scene_free(scene);
  }
}

typedef struct SceneAllocationBudget {
  size_t remaining;
  size_t live;
} SceneAllocationBudget;

static void* budget_allocate(size_t size, void* context) {
  SceneAllocationBudget* budget = context;
  if (!budget->remaining)
    return NULL;
  --budget->remaining;
  void* result = malloc(size);
  if (result)
    ++budget->live;
  return result;
}

static void* budget_reallocate(void* previous, size_t size, void* context) {
  if (!previous)
    return budget_allocate(size, context);
  SceneAllocationBudget* budget = context;
  if (!budget->remaining)
    return NULL;
  --budget->remaining;
  return realloc(previous, size);
}

static void budget_release(void* pointer, void* context) {
  SceneAllocationBudget* budget = context;
  --budget->live;
  free(pointer);
}

static void check_scene_allocation_failures(void) {
  const char*               path      = DATAMUNGE_TEST_BLEND_DIR "/cube_v502_zstd.blend";
  SceneAllocationBudget     budget    = {SIZE_MAX, 0};
  const datamunge_allocator allocator = {
      budget_allocate, budget_reallocate, budget_release, &budget};
  datamunge_set_allocator(&allocator);

  datamunge_cad_BlendFile* file        = NULL;
  const datamunge_status   file_status = datamunge_cad_blend_load(path, &file);
  CHECK(file_status == DATAMUNGE_OK && file != NULL);
  datamunge_cad_blend_free(file);
  const size_t container_allocations = SIZE_MAX - budget.remaining;
  CHECK(budget.live == 0);

  budget.remaining                       = SIZE_MAX;
  datamunge_cad_BlendScene* scene        = NULL;
  const datamunge_status    scene_status = datamunge_cad_blend_scene_load(path, &scene);
  CHECK(scene_status == DATAMUNGE_OK && scene != NULL);
  datamunge_cad_blend_scene_free(scene);
  const size_t scene_allocations = SIZE_MAX - budget.remaining;
  CHECK(budget.live == 0);
  CHECK(scene_allocations > container_allocations);
  if (file_status == DATAMUNGE_OK && scene_status == DATAMUNGE_OK) {
    for (size_t i = container_allocations; i < scene_allocations; ++i) {
      budget.remaining              = i;
      scene                         = NULL;
      const datamunge_status status = datamunge_cad_blend_scene_load(path, &scene);
      CHECK(status == DATAMUNGE_NO_MEMORY && scene == NULL);
      datamunge_cad_blend_scene_free(scene);
      CHECK(budget.live == 0);
    }
  }
  datamunge_set_allocator(NULL);
}

int main(void) {
  check_world();
  check_material();
  check_scene_geometry();
  check_scene_allocation_failures();
  return check_finish();
}
