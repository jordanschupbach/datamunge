// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file model_m3d.cpp
/// @brief Adapts the native M3D importer to CAD CPU mesh ownership.
#include "detail/model_m3d.h"

#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <memory>

#include "detail/model_cpu.hpp"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {

/// @brief Loads the static triangle geometry in an M3D file.
/// @param file_name NUL-terminated native narrow file name.
/// @return A CPU-owned mesh, released by UnloadModel(), or an empty model on failure.
Model LoadM3dModel(const char* file_name) {
  datamunge_cad_M3dModel* native = nullptr;
  const auto              status = datamunge_cad_m3d_load(file_name, &native);
  if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR)
    base::check(status);
  if (status != DATAMUNGE_OK) {
    std::fprintf(
        stderr, "CAD M3D import: '%s': %s\n", file_name ? file_name : "", datamunge_last_error());
    return {};
  }
  const base::Handle<datamunge_cad_M3dModel, datamunge_cad_m3d_free> input(native);
  const size_t                     count = datamunge_cad_m3d_vertices(input.get());
  std::unique_ptr<Mesh[]>          mesh(new Mesh[1]);
  std::unique_ptr<float[]>         vertices(new float[count * 3]);
  std::unique_ptr<float[]>         uv(new float[count * 2]);
  std::unique_ptr<float[]>         normals(new float[count * 3]);
  std::unique_ptr<unsigned char[]> colors(new unsigned char[count * 4]);
  base::check(
      datamunge_cad_m3d_fill(input.get(), vertices.get(), uv.get(), normals.get(), colors.get()));

  mesh[0].vertexCount   = static_cast<int>(count);
  mesh[0].triangleCount = static_cast<int>(count / 3);
  mesh[0].vertices      = vertices.release();
  mesh[0].texcoords     = uv.release();
  mesh[0].normals       = normals.release();
  mesh[0].colors        = colors.release();
  Model model{};
  model.transform = MatrixIdentity();
  model.meshCount = 1;
  model.meshes    = mesh.release();
  return model;
}

} // namespace datamunge::cad::detail::gfx
