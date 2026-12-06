// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file model_iqm.cpp
/// @brief Adapts native IQM mesh data to the CAD CPU mesh ownership model.
#include "detail/model_iqm.h"

#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <memory>
#include <type_traits>

#include "detail/model_cpu.hpp"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {

/// @brief Loads the static meshes in an IQM v2 file.
/// @param file_name NUL-terminated native narrow file name.
/// @return CPU-owned meshes, released by UnloadModel(), or an empty model on import failure.
Model LoadIqmModel(const char* file_name) {
  datamunge_cad_IqmModel* native = nullptr;
  const auto              status = datamunge_cad_iqm_load(file_name, &native);
  if (status == DATAMUNGE_NO_MEMORY)
    base::check(status);
  if (status != DATAMUNGE_OK) {
    std::fprintf(
        stderr, "CAD IQM import: '%s': %s\n", file_name ? file_name : "", datamunge_last_error());
    return {};
  }

  const base::Handle<datamunge_cad_IqmModel, datamunge_cad_iqm_free> input(native);
  const size_t count          = datamunge_cad_iqm_mesh_count(input.get());
  const auto   release_meshes = [count](Mesh* meshes) {
    for (size_t i = 0; i < count; ++i)
      UnloadMesh(meshes[i]);
    delete[] meshes;
  };
  std::unique_ptr<Mesh[], decltype(release_meshes)> meshes(new Mesh[count], release_meshes);
  for (size_t i = 0; i < count; ++i) {
    datamunge_cad_IqmMeshInfo info{};
    base::check(datamunge_cad_iqm_mesh_info(input.get(), i, &info));
    Mesh& mesh         = meshes[i];
    mesh.vertexCount   = static_cast<int>(info.vertices);
    mesh.triangleCount = static_cast<int>(info.triangles);
    mesh.vertices      = new float[info.vertices * 3];
    if (info.has_uv)
      mesh.texcoords = new float[info.vertices * 2];
    if (info.has_normals)
      mesh.normals = new float[info.vertices * 3];
    static_assert(std::is_same_v<unsigned int, uint32_t>);
    mesh.indices = new unsigned int[info.triangles * 3];
    base::check(datamunge_cad_iqm_mesh_fill(
        input.get(), i, mesh.vertices, mesh.texcoords, mesh.normals, mesh.indices));
  }
  Model model{};
  model.transform = MatrixIdentity();
  model.meshCount = static_cast<int>(count);
  model.meshes    = meshes.release();
  return model;
}

} // namespace datamunge::cad::detail::gfx
