// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file model_gltf.cpp
/// @brief Adapts native glTF mesh buffers and materials to the CPU renderer.
#include "detail/model_gltf.h"

#include <algorithm>
#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <memory>

#include "detail/model_cpu.hpp"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {
/// @brief Helpers that transfer native output into renderer ownership.
namespace {

/// @brief Allocations transferred to a CPU mesh at the end of import.
struct MeshArrays {
  std::unique_ptr<float[]> positions; ///< Three floats per vertex.
  std::unique_ptr<float[]> normals;   ///< Three floats per vertex.
  std::unique_ptr<float[]> uv;        ///< Two floats per vertex.
};

/// @brief Copies a native mesh attribute into C++ renderer ownership.
/// @param source Attribute data.
/// @param count Number of scalar elements.
/// @return Owned copy, transferable to the CPU mesh.
std::unique_ptr<float[]> copy_attribute(const float* source, size_t count) {
  auto copy = std::make_unique_for_overwrite<float[]>(count);
  std::copy_n(source, count, copy.get());
  return copy;
}

/// @brief Transfers a decoded texture to the CPU renderer.
/// @param texture Borrowed native RGBA8 pixels.
/// @return Texture, or its default value if no pixels were available.
Texture2D copy_texture(const datamunge_cad_GltfTexture& texture) {
  if (!texture.pixels)
    return {};
  return LoadTextureFromImage(
      {const_cast<unsigned char*>(texture.pixels), texture.width, texture.height, 1, kPixelFormatR8G8B8A8});
}

} // namespace

/// @brief Loads a glTF model with flattened mesh instances and resolved materials.
/// @param path NUL-terminated native file path.
/// @return CPU-owned model, released by UnloadModel(), or an empty model on import failure.
Model LoadGltfModel(const char* path) {
  datamunge_cad_GltfModel* native = nullptr;
  const auto status = datamunge_cad_gltf_load(path, &native);
  if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR)
    base::check(status);
  if (status != DATAMUNGE_OK) {
    std::fprintf(stderr, "%s\n", datamunge_last_error());
    return {};
  }
  const base::Handle<datamunge_cad_GltfModel, datamunge_cad_gltf_free> input(native);
  const auto mesh_count = datamunge_cad_gltf_mesh_count(native);
  const auto material_count = datamunge_cad_gltf_material_count(native);
  auto meshes = std::make_unique<Mesh[]>(mesh_count);
  auto arrays = std::make_unique<MeshArrays[]>(mesh_count);
  auto mesh_materials = std::make_unique_for_overwrite<int[]>(mesh_count);

  for (size_t i = 0; i < mesh_count; ++i) {
    const auto& mesh = *datamunge_cad_gltf_mesh(native, i);
    arrays[i].positions = copy_attribute(mesh.positions, mesh.vertices * 3);
    arrays[i].normals = copy_attribute(mesh.normals, mesh.vertices * 3);
    arrays[i].uv = copy_attribute(mesh.uv, mesh.vertices * 2);
    meshes[i].vertexCount = static_cast<int>(mesh.vertices);
    meshes[i].triangleCount = static_cast<int>(mesh.vertices / 3);
    mesh_materials[i] = static_cast<int>(mesh.material);
  }

  auto materials = std::make_unique<Material[]>(material_count);
  auto maps = std::make_unique<std::unique_ptr<MaterialMap[]>[]>(material_count);
  for (size_t i = 0; i < material_count; ++i) {
    const auto& material = *datamunge_cad_gltf_material(native, i);
    maps[i] = std::make_unique<MaterialMap[]>(kMaxMaterialMaps);
    auto& albedo = maps[i][kMaterialMapAlbedo];
    albedo.color = {material.color[0], material.color[1], material.color[2], material.color[3]};
    albedo.texture = copy_texture(material.albedo);
    maps[i][kMaterialMapRoughness].value = material.roughness;
    maps[i][kMaterialMapMetalness].value = material.metalness;
    maps[i][kMaterialMapNormal].texture = copy_texture(material.normal);
  }

  for (size_t i = 0; i < mesh_count; ++i) {
    meshes[i].vertices = arrays[i].positions.release();
    meshes[i].normals = arrays[i].normals.release();
    meshes[i].texcoords = arrays[i].uv.release();
  }
  for (size_t i = 0; i < material_count; ++i)
    materials[i].maps = maps[i].release();

  Model model{};
  model.transform = MatrixIdentity();
  model.meshCount = static_cast<int>(mesh_count);
  model.materialCount = static_cast<int>(material_count);
  model.meshes = meshes.release();
  model.materials = materials.release();
  model.meshMaterial = mesh_materials.release();
  return model;
}

} // namespace datamunge::cad::detail::gfx
