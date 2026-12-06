// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file model_obj.cpp
/// @brief Adapts the native OBJ importer to CPU mesh and material ownership.
#include "detail/model_obj.h"

#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <memory>

#include "detail/model_cpu.hpp"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {

/// @brief Loads one flattened mesh and its diffuse material from an OBJ file.
/// @param path NUL-terminated native narrow file path.
/// @return CPU-owned mesh and material, released by UnloadModel(), or an empty model on failure.
Model LoadObjModel(const char* path) {
  datamunge_cad_ObjModel* native = nullptr;
  const auto              status = datamunge_cad_obj_load(path, &native);
  if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR)
    base::check(status);
  if (status != DATAMUNGE_OK) {
    std::fprintf(stderr, "CAD OBJ import: '%s': %s\n", path ? path : "", datamunge_last_error());
    return {};
  }
  const base::Handle<datamunge_cad_ObjModel, datamunge_cad_obj_free> input(native);
  const size_t             count = datamunge_cad_obj_vertices(input.get());
  std::unique_ptr<Mesh[]>  mesh(new Mesh[1]);
  std::unique_ptr<float[]> positions(new float[count * 3]);
  std::unique_ptr<float[]> uv(new float[count * 2]);
  std::unique_ptr<float[]> normals(new float[count * 3]);
  base::check(datamunge_cad_obj_fill(input.get(), positions.get(), uv.get(), normals.get()));

  std::unique_ptr<Material[]> materials(new Material[1]);
  std::unique_ptr<int[]>      mesh_material(new int[1]{0});
  materials[0] = LoadMaterialDefault();
  std::unique_ptr<MaterialMap[]> maps(materials[0].maps);
  const auto                     diffuse = datamunge_cad_obj_material(input.get());
  auto&                          albedo  = maps[kMaterialMapAlbedo];
  albedo.color = {diffuse.color[0], diffuse.color[1], diffuse.color[2], diffuse.color[3]};
  if (diffuse.pixels) {
    albedo.texture = LoadTextureFromImage(
        {const_cast<unsigned char*>(diffuse.pixels),
         diffuse.width,
         diffuse.height,
         1,
         kPixelFormatR8G8B8A8});
  }

  mesh[0].vertexCount   = static_cast<int>(count);
  mesh[0].triangleCount = static_cast<int>(count / 3);
  mesh[0].vertices      = positions.release();
  mesh[0].texcoords     = uv.release();
  mesh[0].normals       = normals.release();
  Model model{};
  model.transform         = MatrixIdentity();
  model.meshCount         = 1;
  model.meshes            = mesh.release();
  model.materialCount     = 1;
  model.materials         = materials.release();
  model.materials[0].maps = maps.release();
  model.meshMaterial      = mesh_material.release();
  return model;
}

} // namespace datamunge::cad::detail::gfx
