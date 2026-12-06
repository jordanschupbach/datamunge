// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file model_vox.cpp
/// @brief Adapts native voxel meshes to the CAD CPU model interface.
#include "detail/model_vox.h"

#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <memory>

#include "detail/model_cpu.hpp"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {

/// @brief Loads the visible faces of a MagicaVoxel file.
/// @param file_name NUL-terminated native narrow file name.
/// @return CPU-owned meshes, released by UnloadModel(), or an empty model if import fails.
Model LoadVoxModel(const char* file_name) {
  datamunge_cad_VoxModel* native = nullptr;
  const auto              status = datamunge_cad_vox_load(file_name, &native);
  if (status == DATAMUNGE_NO_MEMORY)
    base::check(status);
  if (status != DATAMUNGE_OK) {
    std::fprintf(
        stderr, "CAD VOX import: '%s': %s\n", file_name ? file_name : "", datamunge_last_error());
    return {};
  }

  const base::Handle<datamunge_cad_VoxModel, datamunge_cad_vox_free> input(native);
  const size_t count          = datamunge_cad_vox_mesh_count(input.get());
  auto         release_meshes = [count](Mesh* meshes) {
    for (size_t i = 0; i < count; ++i)
      UnloadMesh(meshes[i]);
    delete[] meshes;
  };
  std::unique_ptr<Mesh[], decltype(release_meshes)> meshes(new Mesh[count], release_meshes);
  for (size_t i = 0; i < count; ++i) {
    size_t vertices = 0;
    base::check(datamunge_cad_vox_mesh_vertices(input.get(), i, &vertices));
    Mesh& mesh         = meshes[i];
    mesh.vertexCount   = static_cast<int>(vertices);
    mesh.triangleCount = static_cast<int>(vertices / 3);
    mesh.vertices      = new float[vertices * 3];
    mesh.normals       = new float[vertices * 3];
    mesh.colors        = new unsigned char[vertices * 4];
    base::check(
        datamunge_cad_vox_mesh_fill(input.get(), i, mesh.vertices, mesh.normals, mesh.colors));
  }
  Model model{};
  model.transform = MatrixIdentity();
  model.meshCount = static_cast<int>(count);
  model.meshes    = meshes.release();
  return model;
}

} // namespace datamunge::cad::detail::gfx
